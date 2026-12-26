import { geminiVertexConfig, vertexGeneration } from '@/lib/gemini-vertex';
/**
 * Streaming proxy endpoint for Gemini using Vertex AI (not free API)
 *
 * Flow:
 * 1. Client sends message + tool definitions
 * 2. Backend streams Gemini response via Vertex AI
 * 3. On tool_use: client executes locally, sends result back
 * 4. Backend continues conversation with tool results
 */

import { NextRequest, NextResponse } from 'next/server';
import { GoogleGenAI, Content, FunctionDeclaration, Part } from '@google/genai';
import { validateDesktopToken } from '@/lib/auth/validateDesktopToken';
import { convertMcpToolToVertex } from '@/lib/vertex-schema-converter';
import { getCorsHeaders } from '@/lib/cors';
import { trackLLMUsageAsync } from '@/lib/llm-tracking';

const API_PASSWORD = process.env.AI_API_PASSWORD || 'your-secret-password-here';

interface StreamProxyRequest {
  model?: string;
  messages: Array<{
    role: 'user' | 'assistant' | 'system';
    content: string;
    toolResults?: Array<{
      toolCallId: string;
      toolName: string;
      result: any;
    }>;
  }>;
  tools?: Array<{
    name: string;
    description: string;
    parameters: Record<string, any>;
  }>;
  temperature?: number;
  maxTokens?: number;
}

async function authenticate(request: NextRequest): Promise<boolean> {
  const authHeader = request.headers.get('authorization');
  if (!authHeader) return false;

  if (authHeader.startsWith('Bearer ')) {
    const token = authHeader.substring(7);
    
    try {
      const validation = await validateDesktopToken(token);
      if (validation.valid) {
        console.log(`[Stream Proxy] Authenticated with desktop token for user: ${validation.email}`);
        return true;
      }
    } catch (error) {
      console.error('[Stream Proxy] Desktop token validation error:', error);
    }
    return false;
  }

  return false;
}

// Handle CORS preflight
export async function OPTIONS(request: NextRequest) {
  const origin = request.headers.get('origin');
  const headers = getCorsHeaders(origin);
  return new NextResponse(null, {
    status: 200,
    headers,
  });
}

export async function POST(req: NextRequest) {
  const origin = req.headers.get('origin');
  const corsHeaders = getCorsHeaders(origin);
  
  try {
    const body: StreamProxyRequest = await req.json();

    const isAuthenticated = await authenticate(req);
    if (!isAuthenticated) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401, headers: corsHeaders });
    }

    const { model: modelName, location } = vertexGeneration(body.model || 'gemini-2.5-flash', true);
    const genAI = new GoogleGenAI({ vertexai: true, ...geminiVertexConfig(location) });

    // Convert messages to Vertex AI Content format
    const contents: Content[] = convertMessagesToVertex(body.messages);

    // Convert tools to Vertex AI function declarations
    // MCP tools use JSON Schema which needs to be converted to Vertex AI format
    const tools = body.tools ? [{
      functionDeclarations: body.tools.map(tool => {
        const converted = convertMcpToolToVertex({
          name: tool.name,
          description: tool.description,
          inputSchema: tool.parameters,
        });
        console.log(`[STREAM-PROXY] Converted tool "${tool.name}":`, JSON.stringify(converted, null, 2));
        return converted as FunctionDeclaration;
      })
    }] : undefined;

    // Start streaming response using new SDK
    const result = await genAI.models.generateContentStream({
      model: modelName,
      contents,
      config: {
        temperature: body.temperature ?? 0.7,
        maxOutputTokens: body.maxTokens ?? 8192,
        tools,
      },
    });

    // Create SSE stream
    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      async start(controller) {
        // Track emitted function calls to prevent duplicates
        const emittedFunctionCalls = new Set<string>();
        // Track usage metadata for token tracking (populated in final chunk)
        let lastUsageMetadata: { promptTokenCount?: number; candidatesTokenCount?: number } | null = null;

        try {
          for await (const chunk of result) {
            // Capture usageMetadata (available in final chunk)
            if (chunk.usageMetadata) {
              lastUsageMetadata = chunk.usageMetadata;
            }

            // Extract text from new SDK format
            const candidates = chunk.candidates;
            if (!candidates || candidates.length === 0) continue;

            const candidate = candidates[0];
            if (!candidate.content?.parts) continue;

            const textParts = candidate.content.parts.filter((p: Part) => 'text' in p);
            if (textParts.length > 0) {
              for (const part of textParts) {
                if ('text' in part && part.text) {
                  controller.enqueue(
                    encoder.encode(`data: ${JSON.stringify({ type: 'text', content: part.text })}\n\n`)
                  );
                }
              }
            }

            // Check for function calls
            const functionCalls = candidate.content.parts.filter((p: Part) => 'functionCall' in p);
            if (functionCalls.length > 0) {
              let hasNewFunctionCall = false;

              for (const part of functionCalls) {
                if ('functionCall' in part && part.functionCall) {
                  // Create signature for deduplication (name + args)
                  const signature = `${part.functionCall.name}:${JSON.stringify(part.functionCall.args)}`;

                  if (!emittedFunctionCalls.has(signature)) {
                    emittedFunctionCalls.add(signature);
                    hasNewFunctionCall = true;

                    controller.enqueue(
                      encoder.encode(`data: ${JSON.stringify({
                        type: 'tool_call',
                        id: crypto.randomUUID(),
                        name: part.functionCall.name,
                        args: part.functionCall.args,
                      })}\n\n`)
                    );
                    console.log(`[STREAM-PROXY] Emitted tool call: ${part.functionCall.name}`);
                  } else {
                    console.log(`[STREAM-PROXY] Skipping duplicate tool call: ${part.functionCall.name}`);
                  }
                }
              }

              // Only send tool_wait and break if we emitted at least one new function call
              if (hasNewFunctionCall) {
                // Signal waiting for tool results
                controller.enqueue(
                  encoder.encode(`data: ${JSON.stringify({ type: 'tool_wait' })}\n\n`)
                );
                // Track LLM usage before breaking (fire-and-forget)
                if (lastUsageMetadata) {
                  console.log(`[STREAM-PROXY] tracking usage: in=${lastUsageMetadata.promptTokenCount}, out=${lastUsageMetadata.candidatesTokenCount}`);
                  trackLLMUsageAsync({
                    model: modelName,
                    inputTokens: lastUsageMetadata.promptTokenCount || 0,
                    outputTokens: lastUsageMetadata.candidatesTokenCount || 0,
                    source: 'stream_proxy',
                  });
                }
                break; // Stop streaming, wait for tool results
              }
            }
          }

          // Track LLM usage after stream completes (fire-and-forget)
          if (lastUsageMetadata) {
            console.log(`[STREAM-PROXY] tracking usage: in=${lastUsageMetadata.promptTokenCount}, out=${lastUsageMetadata.candidatesTokenCount}`);
            trackLLMUsageAsync({
              model: modelName,
              inputTokens: lastUsageMetadata.promptTokenCount || 0,
              outputTokens: lastUsageMetadata.candidatesTokenCount || 0,
              source: 'stream_proxy',
            });
          }

          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`));
          controller.close();
        } catch (error) {
          console.error('Streaming error:', error);
          controller.enqueue(
            encoder.encode(`data: ${JSON.stringify({
              type: 'error',
              error: error instanceof Error ? error.message : 'Unknown error'
            })}\n\n`)
          );
          controller.close();
        }
      },
    });

    return new NextResponse(stream, {
      headers: {
        ...corsHeaders,
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
      },
    });

  } catch (error) {
    console.error('Proxy error:', error);
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500, headers: corsHeaders }
    );
  }
}

function convertMessagesToVertex(messages: StreamProxyRequest['messages']): Content[] {
  const contents: Content[] = [];

  console.log(`[STREAM-PROXY] Converting ${messages.length} messages to Vertex format`);

  for (const msg of messages) {
    // Handle tool results separately
    if (msg.toolResults && msg.toolResults.length > 0) {
      const parts: Part[] = msg.toolResults.map(tr => {
        // Extract value from MCP content array if needed
        let responseContent = tr.result;
        if (Array.isArray(responseContent) && responseContent.length > 0 && responseContent[0].type === 'text') {
          // MCP format: [{ type: 'text', text: '...' }]
          responseContent = responseContent[0].text;
        }

        // Gemini requires function responses in specific format:
        // response: { name: 'tool_name', content: {...} }
        return {
          functionResponse: {
            name: tr.toolName,
            response: {
              name: tr.toolName,
              content: responseContent,
            },
          }
        };
      });
      contents.push({ role: 'user', parts });
      continue;
    }

    // Handle system messages
    if (msg.role === 'system') {
      contents.push({
        role: 'user',
        parts: [{ text: `[SYSTEM]\n${msg.content}` }]
      });
      continue;
    }

    // Handle assistant messages with function calls
    if (msg.role === 'assistant' && (msg as any).toolCalls) {
      const toolCalls = (msg as any).toolCalls;
      const parts: Part[] = [];

      // Add text if present
      if (msg.content) {
        parts.push({ text: msg.content });
      }

      // Add function calls
      for (const call of toolCalls) {
        parts.push({
          functionCall: {
            name: call.name,
            args: call.args,
          }
        });
      }

      contents.push({
        role: 'model',
        parts,
      });
      continue;
    }

    // Regular messages
    contents.push({
      role: msg.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: msg.content }]
    });
  }

  return contents;
}
