/**
 * Web Worker for 100% client-side in-browser inference (WebGPU with automatic WASM fallback).
 * Model ID, quantization dtype, and Transformers.js module URL come strictly from runtime messages.
 */

type WorkerInMessage =
  | { type: "load"; modelId: string; dtype?: string; transformersCdn: string }
  | {
      type: "generate";
      id: string;
      mode: "chat" | "completions";
      messages?: Array<{ role: string; content: string }>;
      prompt?: string;
      temperature: number;
      topP: number;
      maxTokens: number;
    }
  | { type: "abort" };

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let loadedModelId: string | null = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let tokenizer: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let model: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let stoppingCriteria: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let tfModule: any = null;

async function detectDevice(): Promise<"webgpu" | "wasm"> {
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const nav = self.navigator as any;
    if (nav?.gpu) {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) return "webgpu";
    }
  } catch {
    // Fall back to WASM.
  }
  return "wasm";
}

self.onmessage = async (event: MessageEvent<WorkerInMessage>) => {
  const msg = event.data;

  if (msg.type === "abort") {
    stoppingCriteria?.interrupt();
    return;
  }

  if (msg.type === "load") {
    if (loadedModelId === msg.modelId && model && tokenizer) {
      self.postMessage({ type: "ready", modelId: msg.modelId });
      return;
    }
    try {
      const device = await detectDevice();
      self.postMessage({ type: "status", status: `Detected ${device.toUpperCase()}; loading ${msg.modelId}...` });
      if (!tfModule) {
        tfModule = await import(/* @vite-ignore */ msg.transformersCdn);
      }
      const { AutoTokenizer, AutoModelForCausalLM, InterruptableStoppingCriteria } = tfModule;
      const fileProgress = new Map<string, number>();

      const progress_callback = (info: { file?: string; progress?: number; status?: string }) => {
        if (info.file && typeof info.progress === "number") {
          fileProgress.set(info.file, info.progress);
          const avg = [...fileProgress.values()].reduce((a, b) => a + b, 0) / fileProgress.size;
          self.postMessage({
            type: "progress",
            progress: Math.min(100, avg),
            status: `Downloading ${info.file} (${info.progress.toFixed(0)}%)`,
          });
        }
      };

      tokenizer = await AutoTokenizer.from_pretrained(msg.modelId, { progress_callback });
      model = await AutoModelForCausalLM.from_pretrained(msg.modelId, {
        dtype: msg.dtype ?? "q4",
        device,
        progress_callback,
      });
      stoppingCriteria = new InterruptableStoppingCriteria();
      loadedModelId = msg.modelId;
      self.postMessage({ type: "ready", modelId: msg.modelId, device });
    } catch (err) {
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "generate") {
    if (!model || !tokenizer || !tfModule) {
      self.postMessage({ type: "error", id: msg.id, message: "No browser model loaded yet." });
      return;
    }
    try {
      stoppingCriteria.reset();
      const { TextStreamer } = tfModule;
      const inputs =
        msg.mode === "chat" && msg.messages
          ? tokenizer.apply_chat_template(msg.messages, {
              add_generation_prompt: true,
              return_dict: true,
            })
          : tokenizer(msg.prompt ?? "", { add_special_tokens: false });

      const streamer = new TextStreamer(tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text: string) => {
          self.postMessage({ type: "delta", id: msg.id, text });
        },
      });

      const doSample = msg.temperature > 0;
      await model.generate({
        ...inputs,
        max_new_tokens: msg.maxTokens,
        do_sample: doSample,
        ...(doSample ? { temperature: msg.temperature, top_p: msg.topP, top_k: 40 } : {}),
        repetition_penalty: 1.1,
        streamer,
        stopping_criteria: stoppingCriteria,
      });

      self.postMessage({ type: "done", id: msg.id });
    } catch (err) {
      self.postMessage({
        type: "error",
        id: msg.id,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
