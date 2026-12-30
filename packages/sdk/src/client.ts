import {
  RaiAbortError,
  RaiError,
  RaiRateLimitError,
  RaiTimeoutError,
  errorFromResponse,
} from "./errors.js";
import { parseSseJsonStream } from "./sse.js";
import type {
  ChatCompletionChunk,
  ChatCompletionRequest,
  ChatCompletionResponse,
  CompletionChunk,
  CompletionRequest,
  CompletionResponse,
  ModelListResponse,
  RequestOptions,
} from "./types.js";

export interface RaiClientOptions {
  /** Base URL of the OpenAI-compatible API (e.g. `https://api.example.com/v1` or `http://127.0.0.1:8787/v1`). */
  baseUrl: string;
  /** Optional Bearer API key. */
  apiKey?: string;
  /** Default request timeout in milliseconds (default: 60000). */
  timeoutMs?: number;
  /** Maximum retries on 408/429/5xx/network errors (default: 2). */
  maxRetries?: number;
  /** Base retry backoff in milliseconds (default: 300). */
  retryBaseDelayMs?: number;
  /** Additional default headers sent on every request. */
  headers?: Record<string, string>;
  /** Optional custom fetch implementation (defaults to `globalThis.fetch`). */
  fetch?: typeof globalThis.fetch;
}

const RETRYABLE_STATUSES = new Set([408, 429, 500, 502, 503, 504]);

function normalizeBaseUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, "");
  if (!trimmed) {
    throw new RaiError("RaiClientOptions.baseUrl must be a non-empty URL");
  }
  return trimmed.endsWith("/v1") ? trimmed : `${trimmed}/v1`;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new RaiAbortError("Request aborted during retry backoff", signal.reason));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new RaiAbortError("Request aborted during retry backoff", signal?.reason));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export class RaiClient {
  readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly retryBaseDelayMs: number;
  private readonly defaultHeaders: Record<string, string>;
  private readonly fetchImpl: typeof globalThis.fetch;

  constructor(options: RaiClientOptions) {
    this.baseUrl = normalizeBaseUrl(options.baseUrl);
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? 60_000;
    this.maxRetries = Math.max(0, options.maxRetries ?? 2);
    this.retryBaseDelayMs = Math.max(0, options.retryBaseDelayMs ?? 300);
    this.defaultHeaders = { ...(options.headers ?? {}) };
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  readonly models = {
    list: async (opts?: RequestOptions): Promise<ModelListResponse> => {
      const res = await this.request("GET", "/models", undefined, opts);
      return (await res.json()) as ModelListResponse;
    },
  };

  readonly completions = {
    create: ((
      req: CompletionRequest,
      opts?: RequestOptions,
    ): Promise<CompletionResponse | AsyncIterable<CompletionChunk>> => {
      return this.requestJsonOrStream<CompletionResponse, CompletionChunk>("/completions", req, opts);
    }) as {
      (req: CompletionRequest & { stream?: false }, opts?: RequestOptions): Promise<CompletionResponse>;
      (req: CompletionRequest & { stream: true }, opts?: RequestOptions): Promise<AsyncIterable<CompletionChunk>>;
    },
  };

  readonly chat = {
    completions: {
      create: ((
        req: ChatCompletionRequest,
        opts?: RequestOptions,
      ): Promise<ChatCompletionResponse | AsyncIterable<ChatCompletionChunk>> => {
        return this.requestJsonOrStream<ChatCompletionResponse, ChatCompletionChunk>("/chat/completions", req, opts);
      }) as {
        (req: ChatCompletionRequest & { stream?: false }, opts?: RequestOptions): Promise<ChatCompletionResponse>;
        (
          req: ChatCompletionRequest & { stream: true },
          opts?: RequestOptions,
        ): Promise<AsyncIterable<ChatCompletionChunk>>;
      },
    },
  };

  private async requestJsonOrStream<TResp, TChunk>(
    path: string,
    body: { stream?: boolean },
    opts?: RequestOptions,
  ): Promise<TResp | AsyncIterable<TChunk>> {
    const res = await this.request("POST", path, body, opts);
    if (body.stream) {
      if (!res.body) {
        throw new RaiError("Streaming response had an empty body", { code: "empty_stream" });
      }
      return parseSseJsonStream<TChunk>(res.body, opts?.signal);
    }
    return (await res.json()) as TResp;
  }

  private async request(
    method: "GET" | "POST",
    path: string,
    body: unknown,
    opts?: RequestOptions,
  ): Promise<Response> {
    const url = `${this.baseUrl}${path}`;
    const timeoutMs = opts?.timeoutMs ?? this.timeoutMs;
    const headers: Record<string, string> = {
      Accept: "application/json, text/event-stream",
      ...this.defaultHeaders,
      ...(opts?.headers ?? {}),
    };
    if (this.apiKey && !headers.Authorization && !headers.authorization) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }

    let lastError: unknown;
    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      if (opts?.signal?.aborted) {
        throw new RaiAbortError("Request aborted", opts.signal.reason);
      }

      const controller = new AbortController();
      let timedOut = false;
      const timer =
        timeoutMs > 0
          ? setTimeout(() => {
              timedOut = true;
              controller.abort(new Error(`Timeout after ${timeoutMs}ms`));
            }, timeoutMs)
          : undefined;

      const onUserAbort = () => controller.abort(opts?.signal?.reason);
      opts?.signal?.addEventListener("abort", onUserAbort, { once: true });

      try {
        const res = await this.fetchImpl(url, {
          method,
          headers,
          body: body !== undefined ? JSON.stringify(body) : undefined,
          signal: controller.signal,
        });

        if (res.ok) {
          return res;
        }

        const err = await errorFromResponse(res);
        lastError = err;
        if (attempt < this.maxRetries && RETRYABLE_STATUSES.has(res.status)) {
          const delay =
            err instanceof RaiRateLimitError && err.retryAfterMs !== undefined
              ? err.retryAfterMs
              : this.retryBaseDelayMs * 2 ** attempt;
          await sleep(delay, opts?.signal);
          continue;
        }
        throw err;
      } catch (err) {
        if (err instanceof RaiError) {
          throw err;
        }
        if (timedOut) {
          lastError = new RaiTimeoutError(`Request to ${path} timed out after ${timeoutMs}ms`, err);
        } else if (opts?.signal?.aborted) {
          throw new RaiAbortError("Request aborted", opts.signal.reason);
        } else {
          lastError = new RaiError(`Network error calling ${path}: ${err instanceof Error ? err.message : String(err)}`, {
            code: "network_error",
            cause: err,
          });
        }
        if (attempt < this.maxRetries) {
          await sleep(this.retryBaseDelayMs * 2 ** attempt, opts?.signal);
          continue;
        }
        throw lastError;
      } finally {
        if (timer) clearTimeout(timer);
        opts?.signal?.removeEventListener("abort", onUserAbort);
      }
    }

    throw lastError instanceof Error ? lastError : new RaiError("Request failed");
  }
}

export function createRaiClient(options: RaiClientOptions): RaiClient {
  return new RaiClient(options);
}
