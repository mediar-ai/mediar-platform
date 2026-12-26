import { geminiVertexToken } from '@/lib/gemini-vertex';
import { NextResponse } from 'next/server';
import { validateDesktopToken } from '@/lib/auth/validateDesktopToken';

export const dynamic = 'force-dynamic';

/**
 * POST /api/auth/desktop-vertex-token
 *
 * Issues a 1-hour Google OAuth access token for Vertex AI
 * Desktop app uses this token to call Vertex AI directly (Gemini).
 *
 * Request:
 * - Header: Authorization: Bearer <desktop_session_token>
 *
 * Response:
 * - accessToken: Google OAuth access token (1hr)
 * - expiresAt: Unix timestamp (ms) when token expires
 * - project: Google Cloud project ID
 * - location: Vertex AI location
 */
export async function POST(request: Request) {
  try {
    // Extract desktop session token from Authorization header
    const authHeader = request.headers.get('authorization');
    if (!authHeader?.startsWith('Bearer ')) {
      return NextResponse.json(
        { error: 'Missing or invalid Authorization header' },
        { status: 401 }
      );
    }

    const desktopToken = authHeader.slice(7); // Remove 'Bearer ' prefix

    // Validate desktop session token
    const validation = await validateDesktopToken(desktopToken);
    if (!validation.valid) {
      return NextResponse.json(
        { error: validation.error || 'Invalid desktop session' },
        { status: 401 }
      );
    }

    console.log(
      `[VertexToken] Generating token for user ${validation.userId} (${validation.email})`
    );

    // Generate 1-hour access token
    const { accessToken, expiresAt, project, location } = await geminiVertexToken();

    // Return token with Vertex AI configuration
    return NextResponse.json({
      accessToken,
      expiresAt,
      project,
      location,
      // Include user info for client-side logging
      userId: validation.userId,
      orgId: validation.orgId,
    }, { headers: { 'Cache-Control': 'private, no-store' } });
  } catch {
    console.error('[VertexToken] Token generation failed');
    return NextResponse.json(
      { error: 'Token generation failed' },
      { status: 500 }
    );
  }
}
