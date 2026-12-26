import { geminiVertexConfig, vertexGeneration } from '@/lib/gemini-vertex';
import { Mastra, Agent } from '@mastra/core';
import { createVertex } from '@ai-sdk/google-vertex';

const workflowModel = vertexGeneration('gemini-2.5-pro');

// Cached instances for lazy initialization
let _vertexProvider: ReturnType<typeof createVertex> | null = null;
let _mastra: Mastra | null = null;

// Initialize Vertex AI provider (lazy - only when first called)
function getVertexAIProvider() {
  if (_vertexProvider) return _vertexProvider;

  _vertexProvider = createVertex(geminiVertexConfig(workflowModel.location));

  return _vertexProvider;
}

// Get or create the Mastra instance (lazy initialization)
function getMastra(): Mastra {
  if (_mastra) return _mastra;

  const vertexProvider = getVertexAIProvider();

  const workflowAgent = new Agent({
    name: 'workflowAgent',
    instructions: 'You are a helpful AI assistant that helps users automate tasks and run workflows. You have access to various tools to help users automate their workflows.',
    model: vertexProvider(workflowModel.model),
  });

  _mastra = new Mastra({
    agents: { workflowAgent },
  });

  return _mastra;
}

// Export a proxy that lazily initializes mastra on first access
export const mastra = new Proxy({} as Mastra, {
  get(_target, prop) {
    const instance = getMastra();
    const value = instance[prop as keyof Mastra];
    return typeof value === 'function' ? value.bind(instance) : value;
  },
});
