/** Shared runtime-agnostic transport contract for Server-Side and Client-Side demos. */

export type ModelCapability = "chat" | "completions";
export type TransportCapability = ModelCapability | "tools";

export interface TransportModel {
  id: string;
  label?: string;
  capabilities: TransportCapability[];
  dtype?: string;
  maxContextTokens?: number;
  maxOutputTokens?: number;
}

export interface ChatTurn {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface StreamParams {
  model: string;
  mode: ModelCapability;
  messages?: ChatTurn[];
  prompt?: string;
  temperature: number;
  topP: number;
  maxTokens: number;
}

export interface StreamEvent {
  type: "delta" | "status" | "progress" | "done";
  text?: string;
  status?: string;
  progress?: number;
}

export interface InferenceTransport {
  readonly kind: "server" | "client";
  listModels(): Promise<TransportModel[]>;
  stream(params: StreamParams, signal?: AbortSignal): AsyncIterable<StreamEvent>;
}

export interface DemoRuntimeConfig {
  defaultMode: "server" | "client";
  server: {
    enabled: boolean;
    baseUrl: string;
  };
  client: {
    enabled: boolean;
    transformersCdn?: string;
    models: TransportModel[];
  };
  presets: Array<{
    label: string;
    mode: ModelCapability;
    prompt: string;
  }>;
}
