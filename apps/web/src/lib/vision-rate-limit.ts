import 'server-only';
import { createHmac, randomBytes } from 'node:crypto';
import { importPKCS8, SignJWT } from 'jose';
import { NextResponse } from 'next/server';

const bucket = 'mediar-vision-limits-472661769323';
const perIp = { parse: 10, 'computer-use': 100 } as const;
type Route = keyof typeof perIp;
type Counts = {
  dayCount: number;
  minute: number;
  minuteCount: number;
  salt: string;
  ips: Record<string, number>;
};

let cached: { value: string; expires: number } | undefined;

async function storageToken(signal: AbortSignal) {
  const now = Math.floor(Date.now() / 1000);
  if (cached && now < cached.expires - 60) return cached.value;
  const encoded = process.env.MEDIAR_VISION_LIMITER_CREDENTIALS_BASE64;
  if (!encoded) throw new Error('Missing vision limiter credentials');
  const account = JSON.parse(Buffer.from(encoded, 'base64').toString('utf8'));
  if (account.type !== 'service_account' || account.project_id !== 'fazm-prod' ||
      account.client_email !== 'mediar-vision-limits@fazm-prod.iam.gserviceaccount.com') {
    throw new Error('Invalid vision limiter identity');
  }
  const endpoint = 'https://oauth2.googleapis.com/token';
  const assertion = await new SignJWT({ scope: 'https://www.googleapis.com/auth/devstorage.read_write' })
    .setProtectedHeader({ alg: 'RS256', typ: 'JWT' })
    .setIssuer(account.client_email).setAudience(endpoint)
    .setIssuedAt(now).setExpirationTime(now + 3600)
    .sign(await importPKCS8(account.private_key, 'RS256'));
  const response = await fetch(endpoint, {
    method: 'POST', signal, cache: 'no-store',
    body: new URLSearchParams({
      grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer', assertion,
    }),
  });
  if (!response.ok) throw new Error('Vision limiter token request failed');
  const { access_token, expires_in } = await response.json();
  if (typeof access_token !== 'string' || !access_token || !(expires_in > 0)) {
    throw new Error('Invalid vision limiter token');
  }
  cached = { value: access_token, expires: now + Math.min(expires_in, 3600) };
  return cached.value;
}

function valid(state: Counts, minute: number) {
  return Number.isSafeInteger(state.dayCount) && state.dayCount >= 0 &&
    Number.isSafeInteger(state.minute) && state.minute <= minute &&
    Math.floor(state.minute / 1440) === Math.floor(minute / 1440) &&
    Number.isSafeInteger(state.minuteCount) && state.minuteCount >= 0 &&
    state.minuteCount <= state.dayCount && /^[a-f0-9]{64}$/.test(state.salt) &&
    typeof state.ips === 'object' && state.ips !== null && !Array.isArray(state.ips) &&
    Object.entries(state.ips).every(([id, n]) =>
      /^[a-f0-9]{64}$/.test(id) && Number.isSafeInteger(n) && n > 0) &&
    Object.values(state.ips).reduce((sum, n) => sum + n, 0) === state.minuteCount;
}

function limited(message: string) {
  return NextResponse.json({ error: 'Rate limit exceeded: ' + message }, { status: 429 });
}

export async function checkVisionRateLimit(route: Route, ip: string): Promise<NextResponse | null> {
  const signal = AbortSignal.timeout(5000);
  try {
    const authorization = 'Bearer ' + await storageToken(signal);
    for (let attempt = 0; attempt < 5; attempt++) {
      const now = Date.now();
      const minute = Math.floor(now / 60000);
      const name = encodeURIComponent(route + '/' + new Date(now).toISOString().slice(0, 10) + '.json');
      const path = 'storage/v1/b/' + bucket + '/o';
      const read = await fetch('https://storage.googleapis.com/' + path + '/' + name + '?alt=media', {
        signal, cache: 'no-store', headers: { authorization },
      });

      let state: Counts;
      let generation = '0';
      if (read.status === 404) {
        state = { dayCount: 0, minute, minuteCount: 0, salt: randomBytes(32).toString('hex'), ips: {} };
      } else {
        // Read the generation and its data in the same response. Never guess a generation.
        generation = read.headers.get('x-goog-generation') || '';
        if (!read.ok || !/^[1-9]\d*$/.test(generation)) throw new Error('Cannot read counters');
        state = await read.json();
        if (Math.floor(Date.now() / 60000) !== minute) continue;
        if (!valid(state, minute)) throw new Error('Invalid counters');
        if (state.minute !== minute) {
          state.minute = minute;
          state.minuteCount = 0;
          state.ips = {};
        }
      }

      const id = createHmac('sha256', state.salt).update(ip).digest('hex');
      const count = state.ips[id] || 0;
      if (count >= perIp[route]) return limited(`max ${perIp[route]} requests per minute per IP`);
      if (state.minuteCount >= 100) return limited('service is busy');
      if (state.dayCount >= 1000) return limited('daily limit reached');
      state.ips[id] = count + 1;
      state.minuteCount++;
      state.dayCount++;

      // A generation of zero only creates an absent object. Only retry a known conflict.
      if (Math.floor(Date.now() / 60000) !== minute) continue;
      const write = await fetch(
        `https://storage.googleapis.com/upload/${path}?uploadType=media&name=${name}&ifGenerationMatch=${generation}&fields=generation`,
        { method: 'POST', signal, cache: 'no-store', body: JSON.stringify(state),
          headers: { authorization, 'Content-Type': 'application/json' } },
      );
      if (write.ok) return null;
      if (write.status !== 412) break;
      await new Promise(resolve => setTimeout(resolve, 10 + Math.random() * 20 * (attempt + 1)));
    }
  } catch {
    // A failed or ambiguous write must never dispatch a paid model request.
  }
  return NextResponse.json({ error: 'Vision rate limiter temporarily unavailable' }, { status: 503 });
}
