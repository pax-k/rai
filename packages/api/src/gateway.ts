import type { ServeConfig, ServeModelConfig } from "./config.js";
import { GatewayMetrics } from "./metrics.js";
import { MemoryRateLimitStore, type RateLimitStore } from "./rate-limit.js";

export interface GatewayTraceEvent {
  model: string;
  path: string;
  stream: boolean;
  status: number;
  ttftMs: number;
  timestampMs: number;
}

export interface GatewayDeps {
  /** Custom fetch for upstream engine requests (injectable for in-process tests or edge runtimes). */
  fetch?: typeof globalThis.fetch;
  /** Environment lookup (defaults to `process.env` when available). */
  env?: Record<string, string | undefined>;
  /** Pluggable rate-limit store (defaults to in-memory sliding window). */
  rateLimitStore?: RateLimitStore;
  /** Shared Prometheus metrics registry (defaults to a per-handler instance). */
  metrics?: GatewayMetrics;
  /** Structured request logger (defaults to JSON stdout). */
  log?: (entry: Record<string, unknown>) => void;
  /** Optional non-blocking trace hook (e.g. Langfuse or custom telemetry). */
  onTrace?: (event: GatewayTraceEvent) => void | Promise<void>;
  /** Clock for created timestamps and latency measurements. */
  now?: () => number;
}

function jsonResponse(body: unknown, status: number, extraHeaders?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...(extraHeaders ?? {}),
    },
  });
}

function openAIError(
  status: number,
  message: string,
  type: string,
  code: string | null = null,
  param: string | null = null,
  extraHeaders?: Record<string, string>,
): Response {
  return jsonResponse({ error: { message, type, param, code } }, status, extraHeaders);
}

function resolveCorsOrigins(config: ServeConfig, env: Record<string, string | undefined>): string[] {
  if (config.server.cors_origins_env) {
    const raw = env[config.server.cors_origins_env];
    if (raw) {
      const parsed = raw
        .split(",")
        .map((o) => o.trim())
        .filter(Boolean);
      if (parsed.length > 0) return parsed;
    }
  }
  return config.server.cors_origins;
}

function corsHeaders(req: Request, allowedOrigins: string[]): Record<string, string> {
  const origin = req.headers.get("origin");
  if (!origin || allowedOrigins.length === 0) return {};
  if (allowedOrigins.includes("*") || allowedOrigins.includes(origin)) {
    return {
      "Access-Control-Allow-Origin": allowedOrigins.includes("*") ? "*" : origin,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Authorization, Content-Type",
      "Access-Control-Expose-Headers": "X-RateLimit-Limit, X-RateLimit-Remaining, Retry-After",
      Vary: "Origin",
    };
  }
  return {};
}

interface AllowedKeys {
  plain: Set<string>;
  sha256: Set<string>;
}

function resolveAllowedKeys(config: ServeConfig, env: Record<string, string | undefined>): AllowedKeys | null {
  if (!config.auth.enabled) return null;
  const raw = config.auth.api_keys_env ? env[config.auth.api_keys_env] : undefined;
  const keys = (raw ?? "")
    .split(",")
    .map((k) => k.trim())
    .filter(Boolean);
  if (keys.length === 0 && config.auth.allow_anonymous_when_unset) {
    return null;
  }
  const plain = new Set<string>();
  const sha256 = new Set<string>();
  for (const key of keys) {
    if (key.toLowerCase().startsWith("sha256:")) {
      sha256.add(key.slice(7).toLowerCase());
    } else {
      plain.add(key);
    }
  }
  return { plain, sha256 };
}

async function sha256Hex(value: string): Promise<string> {
  const data = new TextEncoder().encode(value);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function isAuthorizedToken(token: string | null, allowed: AllowedKeys): Promise<boolean> {
  if (!token) return false;
  if (allowed.plain.has(token)) return true;
  if (allowed.sha256.size > 0) {
    const hashed = await sha256Hex(token);
    return allowed.sha256.has(hashed);
  }
  return false;
}

function extractBearer(req: Request): string | null {
  const auth = req.headers.get("authorization") ?? "";
  if (!auth.toLowerCase().startsWith("bearer ")) return null;
  return auth.slice(7).trim() || null;
}

function upstreamEndpoint(model: ServeModelConfig, path: "/chat/completions" | "/completions"): string {
  const base = model.upstream_url.replace(/\/+$/, "");
  return base.endsWith("/v1") ? `${base}${path}` : `${base}/v1${path}`;
}

function combineSignals(clientSignal: AbortSignal | undefined, timeoutMs: number): {
  signal: AbortSignal;
  isTimedOut: () => boolean;
  cleanup: () => void;
} {
  const controller = new AbortController();
  let timedOut = false;

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new DOMException(`Upstream timeout after ${timeoutMs}ms`, "TimeoutError"));
  }, timeoutMs);

  const onClientAbort = () => {
    controller.abort(clientSignal?.reason);
  };

  if (clientSignal) {
    if (clientSignal.aborted) {
      controller.abort(clientSignal.reason);
    } else {
      clientSignal.addEventListener("abort", onClientAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    isTimedOut: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      clientSignal?.removeEventListener("abort", onClientAbort);
    },
  };
}

function createSseModelRewriterStream(
  upstreamBody: ReadableStream<Uint8Array>,
  publicModelId: string,
  onFinished: () => void,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const reader = upstreamBody.getReader();
  let buffer = "";
  let finished = false;

  const finishOnce = () => {
    if (finished) return;
    finished = true;
    onFinished();
  };

  const rewriteLine = (line: string): string => {
    if (!line.startsWith("data:")) return line;
    const rawData = line.slice(5).trim();
    if (!rawData || rawData === "[DONE]") return line;
    try {
      const parsed = JSON.parse(rawData) as Record<string, unknown>;
      if (parsed && typeof parsed === "object" && "model" in parsed) {
        parsed.model = publicModelId;
        return `data: ${JSON.stringify(parsed)}`;
      }
    } catch {
      // Pass through non-JSON SSE payloads unchanged.
    }
    return line;
  };

  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (done) {
          buffer += decoder.decode();
          if (buffer.length > 0) {
            controller.enqueue(encoder.encode(rewriteLine(buffer)));
            buffer = "";
          }
          finishOnce();
          controller.close();
          return;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        if (lines.length > 0) {
          const rewritten = `${lines.map(rewriteLine).join("\n")}\n`;
          controller.enqueue(encoder.encode(rewritten));
        }
      } catch (err) {
        finishOnce();
        controller.error(err);
      }
    },
    async cancel(reason) {
      finishOnce();
      try {
        await reader.cancel(reason);
      } catch {
        // Ignore downstream cancel errors.
      }
    },
  });
}

function buildLangfuseTraceEmitter(
  config: ServeConfig,
  env: Record<string, string | undefined>,
  fetchImpl: typeof globalThis.fetch,
): ((event: GatewayTraceEvent) => void) | null {
  const t = config.telemetry;
  const url = t.langfuse_url_env ? env[t.langfuse_url_env]?.replace(/\/+$/, "") : undefined;
  const pk = t.langfuse_public_key_env ? env[t.langfuse_public_key_env] : undefined;
  const sk = t.langfuse_secret_key_env ? env[t.langfuse_secret_key_env] : undefined;
  if (!url || !pk || !sk) return null;

  const authHeader = `Basic ${btoa(`${pk}:${sk}`)}`;
  return (event) => {
    const id = `rai-${event.timestampMs}-${Math.random().toString(36).slice(2, 10)}`;
    const payload = {
      batch: [
        {
          id,
          type: "trace-create",
          timestamp: new Date(event.timestampMs).toISOString(),
          body: {
            id,
            name: `${event.path}:${event.model}`,
            metadata: {
              model: event.model,
              path: event.path,
              stream: event.stream,
              status: event.status,
              ttft_ms: event.ttftMs,
            },
          },
        },
      ],
    };
    void fetchImpl(`${url}/api/public/ingestion`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: authHeader,
      },
      body: JSON.stringify(payload),
    }).catch(() => {
      // Telemetry is strictly best-effort and must never affect inference.
    });
  };
}

/**
 * Create a portable Web Standard `Request -> Promise<Response>` OpenAI-compatible gateway handler.
 * Runs identically in Node, Bun, Deno, containers, or edge runtimes with zero vendor lock-in.
 */
export function createGatewayHandler(
  config: ServeConfig,
  deps: GatewayDeps = {},
): (req: Request) => Promise<Response> {
  const fetchImpl = deps.fetch ?? globalThis.fetch.bind(globalThis);
  const env = deps.env ?? (typeof process !== "undefined" ? process.env : {});
  const now = deps.now ?? (() => Date.now());
  const metrics = deps.metrics ?? new GatewayMetrics();
  const rateLimiter =
    deps.rateLimitStore ?? new MemoryRateLimitStore(config.rate_limit.requests_per_minute, config.rate_limit.window_ms, now);
  const log =
    deps.log ??
    ((entry) => {
      console.log(JSON.stringify(entry));
    });
  const emitTrace = deps.onTrace ?? buildLangfuseTraceEmitter(config, env, fetchImpl);

  const modelMap = new Map<string, ServeModelConfig>(config.models.map((m) => [m.id, m]));
  const createdSec = Math.floor(now() / 1000);

  return async (req: Request): Promise<Response> => {
    const startMs = now();
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";
    const cors = corsHeaders(req, resolveCorsOrigins(config, env));

    if (req.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: cors });
    }

    if (req.method === "GET" && path === "/healthz") {
      return jsonResponse(
        {
          status: "ok",
          models: config.models.map((m) => ({ id: m.id, capabilities: m.capabilities })),
        },
        200,
        cors,
      );
    }

    if (req.method === "GET" && path === "/metrics" && config.server.metrics_enabled) {
      const expectedToken = config.server.metrics_token_env ? env[config.server.metrics_token_env] : undefined;
      if (expectedToken && extractBearer(req) !== expectedToken) {
        return openAIError(401, "Invalid or missing metrics token.", "authentication_error", "invalid_api_key", null, cors);
      }
      return new Response(metrics.formatPrometheus(), {
        status: 200,
        headers: {
          "Content-Type": "text/plain; version=0.0.4; charset=utf-8",
          "Cache-Control": "no-store",
        },
      });
    }

    // Auth check for all /v1/* endpoints.
    const allowedKeys = resolveAllowedKeys(config, env);
    const token = extractBearer(req);
    if (allowedKeys !== null) {
      const ok = await isAuthorizedToken(token, allowedKeys);
      if (!ok) {
        return openAIError(401, "Invalid or missing API key.", "authentication_error", "invalid_api_key", null, cors);
      }
    }

    // Rate limit per API key (or client IP when anonymous).
    const clientIp = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() || "local";
    const rlScope: "key" | "ip" = token ? "key" : "ip";
    const rlKey = token ? `key:${(await sha256Hex(token)).slice(0, 16)}` : `ip:${clientIp}`;
    const rl = await rateLimiter.consume(rlKey);
    const rlHeaders: Record<string, string> = {
      ...cors,
      "X-RateLimit-Limit": String(rl.limit),
      "X-RateLimit-Remaining": String(rl.remaining),
    };
    if (!rl.allowed) {
      metrics.recordRateLimited(rlScope);
      const retrySec = String(Math.ceil(rl.resetMs / 1000));
      return openAIError(
        429,
        "Rate limit exceeded. Please retry later.",
        "rate_limit_error",
        "rate_limit_exceeded",
        null,
        { ...rlHeaders, "Retry-After": retrySec },
      );
    }

    if (req.method === "GET" && path === "/v1/models") {
      return jsonResponse(
        {
          object: "list",
          data: config.models.map((m) => ({
            id: m.id,
            object: "model",
            created: createdSec,
            owned_by: m.owned_by,
            capabilities: m.capabilities,
            max_context_tokens: m.max_context_tokens,
            max_output_tokens: m.max_output_tokens,
          })),
        },
        200,
        rlHeaders,
      );
    }

    if (req.method === "POST" && (path === "/v1/chat/completions" || path === "/v1/completions")) {
      let body: Record<string, unknown>;
      try {
        const parsed = await req.json();
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          return openAIError(400, "Request body must be a JSON object.", "invalid_request_error", "invalid_json", null, rlHeaders);
        }
        body = parsed as Record<string, unknown>;
      } catch {
        return openAIError(400, "Malformed JSON request body.", "invalid_request_error", "invalid_json", null, rlHeaders);
      }

      const requestedModel = typeof body.model === "string" ? body.model.trim() : "";
      const modelCfg = modelMap.get(requestedModel);
      if (!modelCfg) {
        return openAIError(
          404,
          `Model '${requestedModel}' not found. Check GET /v1/models for available models.`,
          "invalid_request_error",
          "model_not_found",
          "model",
          rlHeaders,
        );
      }

      const requiredCap = path === "/v1/chat/completions" ? "chat" : "completions";
      if (!modelCfg.capabilities.includes(requiredCap)) {
        return openAIError(
          400,
          `Model '${modelCfg.id}' does not support '${requiredCap}' (supported: ${modelCfg.capabilities.join(", ")}).`,
          "invalid_request_error",
          "unsupported_capability",
          "model",
          rlHeaders,
        );
      }

      if (requiredCap === "chat") {
        if (!Array.isArray(body.messages) || body.messages.length === 0) {
          return openAIError(400, "`messages` must be a non-empty array.", "invalid_request_error", "invalid_messages", "messages", rlHeaders);
        }
      } else if (typeof body.prompt !== "string" && !Array.isArray(body.prompt)) {
        return openAIError(400, "`prompt` must be a string or array of strings.", "invalid_request_error", "invalid_prompt", "prompt", rlHeaders);
      }

      // Enforce per-model max_output_tokens cap.
      const requestedMax = body.max_tokens !== undefined ? Number(body.max_tokens) : modelCfg.max_output_tokens;
      if (!Number.isFinite(requestedMax) || requestedMax < 1) {
        return openAIError(400, "`max_tokens` must be a positive integer.", "invalid_request_error", "invalid_max_tokens", "max_tokens", rlHeaders);
      }
      const cappedMax = Math.min(Math.floor(requestedMax), modelCfg.max_output_tokens);

      const isStream = Boolean(body.stream);
      if (isStream && metrics.getTotalActiveStreams() >= config.server.max_concurrent_streams) {
        metrics.recordRequest(modelCfg.id, path, 503);
        return openAIError(
          503,
          "Server at maximum concurrent streaming capacity. Please retry shortly.",
          "server_error",
          "server_overloaded",
          null,
          { ...rlHeaders, "Retry-After": "2" },
        );
      }

      const upstreamPayload: Record<string, unknown> = {
        ...body,
        model: modelCfg.upstream_model,
        max_tokens: cappedMax,
      };
      if (!modelCfg.capabilities.includes("tools")) {
        delete upstreamPayload.tools;
        delete upstreamPayload.tool_choice;
        delete upstreamPayload.parallel_tool_calls;
      }
      const upstreamHeaders: Record<string, string> = {
        "Content-Type": "application/json",
        Accept: isStream ? "text/event-stream" : "application/json",
      };
      if (modelCfg.upstream_api_key_env) {
        const upKey = env[modelCfg.upstream_api_key_env];
        if (upKey) upstreamHeaders.Authorization = `Bearer ${upKey}`;
      }

      const targetUrl = upstreamEndpoint(modelCfg, path === "/v1/chat/completions" ? "/chat/completions" : "/completions");
      const { signal, isTimedOut, cleanup } = combineSignals(req.signal, config.server.upstream_timeout_ms);
      let upstreamRes: Response;
      try {
        upstreamRes = await fetchImpl(targetUrl, {
          method: "POST",
          headers: upstreamHeaders,
          body: JSON.stringify(upstreamPayload),
          signal,
        });
      } catch (err) {
        cleanup();
        const timedOut = isTimedOut();
        const status = timedOut ? 504 : 502;
        const code = timedOut ? "upstream_timeout" : "upstream_unreachable";
        metrics.recordRequest(modelCfg.id, path, status);
        metrics.recordUpstreamError(modelCfg.id, code);
        log({ event: "upstream_error", path, model: modelCfg.id, code, latency_ms: now() - startMs });
        return openAIError(
          status,
          timedOut
            ? `Upstream inference engine timed out after ${config.server.upstream_timeout_ms}ms.`
            : `Upstream inference engine unreachable: ${err instanceof Error ? err.message : String(err)}`,
          "server_error",
          code,
          null,
          rlHeaders,
        );
      } finally {
        cleanup();
      }

      const ttftMs = now() - startMs;
      metrics.recordRequest(modelCfg.id, path, upstreamRes.status);
      metrics.observeTtft(modelCfg.id, ttftMs);
      log({
        event: "request",
        method: req.method,
        path,
        model: modelCfg.id,
        stream: isStream,
        status: upstreamRes.status,
        ttft_ms: ttftMs,
      });

      if (emitTrace) {
        void Promise.resolve(
          emitTrace({
            model: modelCfg.id,
            path,
            stream: isStream,
            status: upstreamRes.status,
            ttftMs,
            timestampMs: startMs,
          }),
        ).catch(() => {});
      }

      if (!upstreamRes.ok) {
        if (upstreamRes.status >= 500) {
          metrics.recordUpstreamError(modelCfg.id, `http_${upstreamRes.status}`);
        }
        const errText = await upstreamRes.text().catch(() => "");
        try {
          const parsedErr = JSON.parse(errText);
          if (parsedErr?.error?.message) {
            return jsonResponse(parsedErr, upstreamRes.status, rlHeaders);
          }
        } catch {
          // Wrap raw upstream error in OpenAI envelope.
        }
        return openAIError(
          upstreamRes.status >= 500 ? 502 : upstreamRes.status,
          errText.slice(0, 300) || `Upstream returned HTTP ${upstreamRes.status}`,
          "server_error",
          "upstream_error",
          null,
          rlHeaders,
        );
      }

      if (isStream) {
        if (!upstreamRes.body) {
          return new Response(null, {
            status: 200,
            headers: {
              ...rlHeaders,
              "Content-Type": "text/event-stream; charset=utf-8",
              "Cache-Control": "no-cache, no-transform",
              Connection: "keep-alive",
            },
          });
        }
        metrics.incActiveStreams(modelCfg.id);
        const rewrittenStream = createSseModelRewriterStream(upstreamRes.body, modelCfg.id, () => {
          metrics.decActiveStreams(modelCfg.id);
        });
        return new Response(rewrittenStream, {
          status: 200,
          headers: {
            ...rlHeaders,
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive",
          },
        });
      }

      // Rewrite upstream model name back to public alias in JSON responses.
      const resJson = (await upstreamRes.json()) as Record<string, unknown>;
      resJson.model = modelCfg.id;
      return jsonResponse(resJson, 200, rlHeaders);
    }

    return openAIError(404, `Unknown endpoint: ${req.method} ${path}`, "invalid_request_error", "not_found", null, rlHeaders);
  };
}
