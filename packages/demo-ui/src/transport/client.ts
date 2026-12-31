import type {
  InferenceTransport,
  StreamEvent,
  StreamParams,
  TransportModel,
} from "./types.js";

/**
 * Client-side transport backed by a dedicated Web Worker (WebGPU with WASM fallback).
 */
export class ClientWorkerTransport implements InferenceTransport {
  readonly kind = "client" as const;
  private worker: Worker | null = null;
  private loadedModel: string | null = null;

  constructor(
    private readonly models: TransportModel[],
    private readonly transformersCdn = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1",
  ) {}

  async listModels(): Promise<TransportModel[]> {
    return this.models;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./client-worker.ts", import.meta.url), { type: "module" });
    }
    return this.worker;
  }

  async *stream(params: StreamParams, signal?: AbortSignal): AsyncIterable<StreamEvent> {
    const worker = this.ensureWorker();
    const modelCfg = this.models.find((m) => m.id === params.model);
    if (!modelCfg) {
      throw new Error(`Browser model '${params.model}' is not configured in config.json.`);
    }

    const queue: StreamEvent[] = [];
    let notify: (() => void) | null = null;
    let finished = false;
    let failure: Error | null = null;

    const push = (evt: StreamEvent) => {
      queue.push(evt);
      notify?.();
      notify = null;
    };

    const reqId = `req-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

    const onMessage = (e: MessageEvent) => {
      const data = e.data as {
        type: string;
        id?: string;
        text?: string;
        status?: string;
        progress?: number;
        message?: string;
        device?: string;
      };
      if (data.type === "status") {
        push({ type: "status", status: data.status });
      } else if (data.type === "progress") {
        push({ type: "progress", progress: data.progress, status: data.status });
      } else if (data.type === "ready") {
        this.loadedModel = params.model;
        push({
          type: "status",
          status: data.device ? `Ready on ${data.device.toUpperCase()}` : "Model ready",
        });
        worker.postMessage({
          type: "generate",
          id: reqId,
          mode: params.mode,
          messages: params.messages,
          prompt: params.prompt,
          temperature: params.temperature,
          topP: params.topP,
          maxTokens: params.maxTokens,
        });
      } else if (data.type === "delta" && data.id === reqId && data.text) {
        push({ type: "delta", text: data.text });
      } else if (data.type === "done" && data.id === reqId) {
        finished = true;
        push({ type: "done" });
      } else if (data.type === "error") {
        failure = new Error(data.message || "Browser inference error");
        finished = true;
        notify?.();
        notify = null;
      }
    };

    const onAbort = () => {
      worker.postMessage({ type: "abort" });
      finished = true;
      notify?.();
      notify = null;
    };

    worker.addEventListener("message", onMessage);
    signal?.addEventListener("abort", onAbort, { once: true });

    try {
      if (this.loadedModel !== params.model) {
        worker.postMessage({
          type: "load",
          modelId: modelCfg.id,
          dtype: modelCfg.dtype ?? "q4",
          transformersCdn: this.transformersCdn,
        });
      } else {
        worker.postMessage({
          type: "generate",
          id: reqId,
          mode: params.mode,
          messages: params.messages,
          prompt: params.prompt,
          temperature: params.temperature,
          topP: params.topP,
          maxTokens: params.maxTokens,
        });
      }

      while (!finished || queue.length > 0) {
        if (queue.length === 0) {
          await new Promise<void>((resolve) => {
            notify = resolve;
          });
        }
        while (queue.length > 0) {
          const item = queue.shift();
          if (item) yield item;
        }
        if (failure) throw failure;
      }
    } finally {
      worker.removeEventListener("message", onMessage);
      signal?.removeEventListener("abort", onAbort);
    }
  }
}
