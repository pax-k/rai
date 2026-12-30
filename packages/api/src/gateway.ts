import type { ServeConfig, ServeModelConfig } from "./config.js";
import { MemoryRateLimitStore, type RateLimitStore } from "./rate-limit.js";

export interface GatewayDeps {
  /** Custom fetch for upstream engine requests (injectable for in-process tests or edge runtimes). */
  fetch?: typeof globalThis.fetch;
  /** Environment lookup (defaults to `process.env` when available). */
  env?: Record<string, string | undefined>;
  /** Pluggable rate-limit store (defaults to in-memory sliding window). */
  rateLimitStore?: RateLimitStore;
  /** Structured request logger (defaults to JSON stdout). */
  log?: (entry: Record<string, unknown>) => void;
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

function resolveAllowedKeys(config: ServeConfig, env: Record<string, string | undefined>): Set<string> | null {
  if (!config.auth.enabled) return null;
  const raw = config.auth.api_keys_env ? env[config.auth.api_keys_env] : undefined;
  const keys = (raw ?? "")
    .split(",")
    .map((k) => k.trim())
    .filter(Boolean);
  if (keys.length === 0 && config.auth.allow_anonymous_when_unset) {
    return null;
  }
  return new Set(keys);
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
  const rateLimiter =
    deps.rateLimitStore ?? new MemoryRateLimitStore(config.rate_limit.requests_per_minute, config.rate_limit.window_ms, now);
  const log =
    deps.log ??
    ((entry) => {
      console.log(JSON.stringify(entry));
    });

  const modelMap = new Map<string, ServeModelConfig>(config.models.map((m) => [m.id, m]));
  const createdSec = Math.floor(now() / 1000);

  return async (req: Request): Promise<Response> => {
    const startMs = now();
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";
    const cors = corsHeaders(req, config.server.cors_origins);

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

    // Auth check for all /v1/* endpoints.
    const allowedKeys = resolveAllowedKeys(config, env);
    const token = extractBearer(req);
    if (allowedKeys !== null) {
      if (!token || !allowedKeys.has(token)) {
        return openAIError(401, "Invalid or missing API key.", "authentication_error", "invalid_api_key", null, cors);
      }
    }

    // Rate limit per API key (or client IP when anonymous).
    const clientIp = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() || "local";
    const rlKey = token ? `key:${token.slice(0, 12)}` : `ip:${clientIp}`;
    const rl = await rateLimiter.consume(rlKey);
    const rlHeaders: Record<string, string> = {
      ...cors,
      "X-RateLimit-Limit": String(rl.limit),
      "X-RateLimit-Remaining": String(rl.remaining),
    };
    if (!rl.allowed) {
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

      const upstreamPayload = {
        ...body,
        model: modelCfg.upstream_model,
        max_tokens: cappedMax,
      };
      const upstreamHeaders: Record<string, string> = {
        "Content-Type": "application/json",
        Accept: body.stream ? "text/event-stream" : "application/json",
      };
      if (modelCfg.upstream_api_key_env) {
        const upKey = env[modelCfg.upstream_api_key_env];
        if (upKey) upstreamHeaders.Authorization = `Bearer ${upKey}`;
      }

      const targetUrl = upstreamEndpoint(modelCfg, path === "/v1/chat/completions" ? "/chat/completions" : "/completions");
      let upstreamRes: Response;
      try {
        upstreamRes = await fetchImpl(targetUrl, {
          method: "POST",
          headers: upstreamHeaders,
          body: JSON.stringify(upstreamPayload),
          signal: req.signal,
        });
      } catch (err) {
        log({ event: "upstream_error", path, model: modelCfg.id, latency_ms: now() - startMs });
        return openAIError(
          502,
          `Upstream inference engine unreachable: ${err instanceof Error ? err.message : String(err)}`,
          "server_error",
          "upstream_unreachable",
          null,
          rlHeaders,
        );
      }

      const ttftMs = now() - startMs;
      log({
        event: "request",
        method: req.method,
        path,
        model: modelCfg.id,
        stream: Boolean(body.stream),
        status: upstreamRes.status,
        ttft_ms: ttftMs,
      });

      if (!upstreamRes.ok) {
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

      if (body.stream) {
        return new Response(upstreamRes.body, {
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
