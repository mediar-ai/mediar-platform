import 'server-only';
import { importPKCS8, SignJWT } from 'jose';

// Preserve existing caller and desktop model names at the API boundary.
// Only Vertex generation uses global. Embeddings still use the regional endpoint.
const flash = 'gemini-3.5-flash';
const pro = 'gemini-3.1-pro-preview';
const lite = 'gemini-3.1-flash-lite';
const models = new Map<string, string>();
for (const [target, aliases] of [
  [flash, [
    'gemini-flash-latest', 'gemini-2.5-flash', 'gemini-2.5-flash-preview-09-2025',
    'gemini-2.5-flash-preview-05-20', 'gemini-2.5-flash-preview-04-17',
    'gemini-2.0-flash', 'gemini-2.0-flash-001', 'gemini-2.0-flash-exp',
    'gemini-1.5-flash', 'gemini-1.5-flash-002',
  ]],
  [pro, [
    'gemini-pro-latest', 'gemini-3-pro', 'gemini-3-pro-preview', 'gemini-2.5-pro',
    'gemini-2.5-pro-preview-06-05', 'gemini-2.5-pro-preview-05-06',
    'gemini-2.5-pro-preview-03-25', 'gemini-1.5-pro', 'gemini-1.5-pro-002',
  ]],
  [lite, [
    'gemini-2.5-flash-lite', 'gemini-2.5-flash-lite-preview-06-17',
    'gemini-2.0-flash-lite', 'gemini-2.0-flash-lite-001',
  ]],
] as const) {
  models.set(target, target);
  for (const alias of aliases) models.set(alias, target);
}

export function vertexGeneration(name: string, allowOtherModels = false) {
  const model = models.get(name);
  if (model) return { model, location: 'global' };
  if (allowOtherModels) return { model: name, location: undefined };
  throw new Error(`Unknown Vertex AI model: ${name}`);
}

// Desktop users receive short-lived tokens for this identity. Never fall back
// to the credentials used for billing, monitoring or other Vertex providers.
export function geminiVertexConfig(location = process.env.VERTEX_AI_LOCATION || 'us-central1') {
  const project = process.env.MEDIAR_GEMINI_VERTEX_PROJECT?.trim();
  const encoded = process.env.MEDIAR_GEMINI_VERTEX_CREDENTIALS_BASE64;
  if (!project || !encoded) throw new Error('Missing Mediar Gemini Vertex configuration');

  let account;
  try {
    account = JSON.parse(Buffer.from(encoded, 'base64').toString('utf8'));
  } catch {
    throw new Error('Invalid Mediar Gemini Vertex credentials');
  }
  if (
    account?.type !== 'service_account' ||
    account.project_id !== project ||
    typeof account.client_email !== 'string' ||
    !account.client_email.endsWith(`@${project}.iam.gserviceaccount.com`) ||
    typeof account.private_key !== 'string' ||
    !account.private_key
  ) {
    throw new Error('Invalid Mediar Gemini Vertex service account for project');
  }

  return {
    project,
    location,
    googleAuthOptions: {
      credentials: { client_email: account.client_email, private_key: account.private_key },
    },
  };
}

export async function geminiVertexToken() {
  const { project, location, googleAuthOptions: { credentials } } = geminiVertexConfig();
  const now = Math.floor(Date.now() / 1000);
  const endpoint = 'https://oauth2.googleapis.com/token';
  const key = await importPKCS8(credentials.private_key, 'RS256');
  const assertion = await new SignJWT({ scope: 'https://www.googleapis.com/auth/cloud-platform' })
    .setProtectedHeader({ alg: 'RS256', typ: 'JWT' })
    .setIssuer(credentials.client_email)
    .setSubject(credentials.client_email)
    .setAudience(endpoint)
    .setIssuedAt(now)
    .setExpirationTime(now + 3600)
    .sign(key);

  const response = await fetch(endpoint, {
    method: 'POST',
    body: new URLSearchParams({
      grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer',
      assertion,
    }),
    cache: 'no-store',
  });
  if (!response.ok) throw new Error('Gemini Vertex token exchange failed');

  const token = await response.json();
  if (!token.access_token || !(token.expires_in > 0)) {
    throw new Error('Invalid Gemini Vertex token response');
  }
  return {
    accessToken: token.access_token as string,
    expiresAt: (now + Math.min(3600, token.expires_in)) * 1000,
    project,
    location,
  };
}
