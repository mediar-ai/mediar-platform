import { geminiVertexConfig, vertexGeneration } from '@/lib/gemini-vertex';
import { NextRequest, NextResponse } from 'next/server';
import { GoogleGenAI, type ThinkingLevel } from '@google/genai';
import { trackLLMUsageAsync } from '@/lib/llm-tracking';
import { checkVisionRateLimit } from '@/lib/vision-rate-limit';

// Vercel Pro: 5 minute timeout for vision model
export const maxDuration = 300;

/**
 * Vision element detected by AI vision model
 */
interface VisionElement {
  type: 'text' | 'icon' | 'button' | 'input' | 'checkbox' | 'dropdown' | 'link' | 'image' | 'unknown';
  bbox: [number, number, number, number]; // normalized 0-1 [x1, y1, x2, y2]
  interactivity?: boolean;
  content: string;      // visible text/label
  description: string;  // AI description of what element does
}

/**
 * Response schema for Gemini structured output
 */
const VISION_RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    elements: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          type: {
            type: 'string',
            enum: ['text', 'icon', 'button', 'input', 'checkbox', 'dropdown', 'link', 'image', 'unknown'],
            description: 'Type of UI element'
          },
          bbox: {
            type: 'array',
            items: { type: 'number' },
            minItems: 4,
            maxItems: 4,
            description: 'Bounding box as [x1, y1, x2, y2] normalized 0-1 coordinates'
          },
          interactivity: {
            type: 'boolean',
            description: 'Whether the element is interactive/clickable'
          },
          content: {
            type: 'string',
            description: 'Visible text or label on the element'
          },
          description: {
            type: 'string',
            description: 'Brief description of what this element is or does'
          }
        },
        required: ['type', 'bbox', 'content', 'description']
      }
    }
  },
  required: ['elements']
};

const DEFAULT_VISION_PROMPT = `You are a UI element detector. Analyze this screenshot and identify ALL interactive and important UI elements.

For EACH element, provide:
- type: The element type (button, input, checkbox, dropdown, link, icon, text, image, or unknown)
- bbox: Bounding box as [x1, y1, x2, y2] where values are normalized 0-1 (0,0 is top-left, 1,1 is bottom-right)
- content: Any visible text on/in the element (empty string if none)
- description: Brief description of what this element is or does
- interactivity: true if clickable/interactive, false otherwise (omit if unsure)

Focus on:
1. Buttons, links, and clickable elements
2. Input fields, textareas, dropdowns
3. Checkboxes, radio buttons, toggles
4. Icons that appear clickable
5. Important text labels and headings
6. Navigation elements

Be thorough - detect ALL UI elements visible in the screenshot. Be precise with bounding boxes.`;

/**
 * POST /api/vision/parse
 *
 * Parse a screenshot using Gemini vision model to detect UI elements.
 * Returns detected elements with bounding boxes in the same format as omniparser.
 *
 * Request body:
 *   {
 *     image: string,    - base64 encoded PNG image
 *     model?: string    - "gemini" (default)
 *   }
 *
 * Response:
 *   {
 *     elements: VisionElement[],
 *     duration_ms: number,
 *     model_used: string
 *   }
 */
export async function POST(request: NextRequest) {
  const startTime = Date.now();

  // Get client IP for rate limiting
  const ip = request.headers.get('x-forwarded-for')?.split(',')[0]?.trim()
    || request.headers.get('x-real-ip')
    || 'unknown';

  // Check rate limits
  const rateLimitResponse = await checkVisionRateLimit('parse', ip);
  if (rateLimitResponse) {
    return rateLimitResponse;
  }

  try {
    const body = await request.json();
    const { image, model = 'gemini', prompt } = body;
    const visionPrompt = prompt || DEFAULT_VISION_PROMPT;

    if (!image) {
      return NextResponse.json(
        { error: 'Missing required field: image (base64 encoded)' },
        { status: 400 }
      );
    }

    if (model !== 'gemini') {
      return NextResponse.json(
        { error: `Unsupported model: ${model}. Currently only 'gemini' is supported.` },
        { status: 400 }
      );
    }

    const { model: modelName, location } = vertexGeneration('gemini-3.5-flash');
    const genAI = new GoogleGenAI({ vertexai: true, ...geminiVertexConfig(location) });

    console.log(`[Vision API] Calling ${modelName} for UI element detection...`);

    const result = await genAI.models.generateContent({
      model: modelName,
      contents: [
        {
          role: 'user',
          parts: [
            { text: visionPrompt },
            {
              inlineData: {
                mimeType: 'image/png',
                data: image,
              },
            },
          ],
        },
      ],
      config: {
        temperature: 0.1, // Low temperature for consistent detection
        maxOutputTokens: 32768, // Vertex AI max for Gemini 3 Pro Preview
        responseMimeType: 'application/json',
        responseSchema: VISION_RESPONSE_SCHEMA,
        // Vertex supports MINIMAL ahead of the pinned SDK's enum.
        thinkingConfig: { thinkingLevel: 'MINIMAL' as ThinkingLevel },
      },
    });

    const duration = Date.now() - startTime;

    // Track LLM usage (fire-and-forget, no user context for this public endpoint)
    trackLLMUsageAsync({
      model: modelName,
      inputTokens: result.usageMetadata?.promptTokenCount || 0,
      outputTokens: result.usageMetadata?.candidatesTokenCount || 0,
      source: 'vision_parse',
    });

    // Check finish reason for truncation
    const finishReason = result.candidates?.[0]?.finishReason;
    if (finishReason && finishReason !== 'STOP') {
      console.warn(`[Vision API] Response truncated or blocked: finishReason=${finishReason}`);
      if (finishReason === 'MAX_TOKENS') {
        console.error('[Vision API] Output exceeded token limit - response truncated');
      } else if (finishReason === 'SAFETY') {
        return NextResponse.json(
          { error: 'Response blocked by safety filters', finishReason },
          { status: 400 }
        );
      }
    }

    // Parse response - SDK returns response directly
    const responseText = result.candidates?.[0]?.content?.parts?.[0]?.text || '{}';

    let parsedResponse: { elements?: VisionElement[] };
    try {
      parsedResponse = JSON.parse(responseText);
    } catch (parseError) {
      console.error('[Vision API] Failed to parse Gemini response:', responseText?.slice(0, 500));
      return NextResponse.json(
        {
          error: 'Failed to parse model response',
          finishReason: finishReason || 'unknown',
          hint: finishReason === 'MAX_TOKENS' ? 'Response was truncated due to token limit' : undefined,
        },
        { status: 500 }
      );
    }

    const elements = parsedResponse.elements || [];

    console.log(`[Vision API] Detected ${elements.length} elements in ${duration}ms`);

    return NextResponse.json({
      elements,
      duration_ms: duration,
      model_used: modelName,
      ...(finishReason && finishReason !== 'STOP' && { finishReason, warning: 'Response may be incomplete' }),
    });

  } catch (error) {
    const duration = Date.now() - startTime;
    console.error('[Vision API] Error:', error);

    return NextResponse.json(
      {
        error: error instanceof Error ? error.message : 'Unknown error',
        duration_ms: duration,
      },
      { status: 500 }
    );
  }
}
