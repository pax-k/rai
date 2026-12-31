import { parseSseJsonStream } from "@rai-llm/sdk";
import type {
  InferenceTransport,
  StreamEvent,
  StreamParams,
  TransportModel,
} from "./types.js";

/**
 * Server-side demo transport: calls the demo backend (`/api/models`, `/api/chat`, `/api/completions`).
 * Browser code never handles upstream URLs or API keys.
 */
export class ServerTransport implements InferenceTransport {
  readonly kind = "server" as const;

  constructor(private readonly baseUrl: string) {}

  async listModels(): Promise<TransportModel[]> {
    const res = await fetch(`${this.baseUrl.replace(/\/+$/, "")}/models`);
    if (!res.ok) {
      throw new Error(`Failed to fetch models (HTTP ${res.status})`);
    }
    const json = (await res.json()) as {
      data?: Array<{
        id: string;
        capabilities?: Array<"chat" | "completions" | "tools">;
        max_context_tokens?: number;
        max_output_tokens?: number;
      }>;
    };
    return (json.data ?? []).map((m) => ({
      id: m.id,
      capabilities: m.capabilities ?? ["chat", "completions"],
      maxContextTokens: m.max_context_tokens,
      maxOutputTokens: m.max_output_tokens,
    }));
  }

  async *stream(params: StreamParams, signal?: AbortSignal): AsyncIterable<StreamEvent> {
    const endpoint = params.mode === "chat" ? "/chat" : "/completions";
    const payload =
      params.mode === "chat"
        ? {
            model: params.model,
            messages: params.messages ?? [],
            temperature: params.temperature,
            top_p: params.topP,
            max_tokens: params.maxTokens,
          }
        : {
            model: params.model,
            prompt: params.prompt ?? "",
            temperature: params.temperature,
            top_p: params.topP,
            max_tokens: params.maxTokens,
          };

    const res = await fetch(`${this.baseUrl.replace(/\/+$/, "")}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok || !res.body) {
      const errText = await res.text().catch(() => `HTTP ${res.status}`);
      throw new Error(errText || `HTTP ${res.status}`);
    }

    type ChunkShape = {
      choices?: Array<{ delta?: { content?: string | null }; text?: string }>;
      error?: { message?: string };
    };
    for await (const chunk of parseSseJsonStream<ChunkShape>(res.body, signal)) {
      if (chunk.error?.message) {
        throw new Error(chunk.error.message);
      }
      const choice = chunk.choices?.[0];
      const delta = params.mode === "chat" ? choice?.delta?.content : choice?.text;
      if (delta) {
        yield { type: "delta", text: delta };
      }
    }
    yield { type: "done" };
  }
}
