import { readFileSync } from "node:fs";
import { parse as parseYaml } from "yaml";

export type ModelCapability = "chat" | "completions" | "tools";
export type RateLimitStoreKind = "memory" | "valkey";

export interface ServeModelConfig {
  id: string;
  upstream_url: string;
  upstream_model: string;
  upstream_api_key_env?: string | null;
  capabilities: ModelCapability[];
  max_context_tokens: number;
  max_output_tokens: number;
  owned_by: string;
}

export interface ServeTelemetryConfig {
  langfuse_url_env?: string | null;
  langfuse_public_key_env?: string | null;
  langfuse_secret_key_env?: string | null;
}

export interface ServeConfig {
  server: {
    host: string;
    port: number;
    cors_origins: string[];
    cors_origins_env?: string | null;
    upstream_timeout_ms: number;
    max_concurrent_streams: number;
    metrics_enabled: boolean;
    metrics_token_env?: string | null;
  };
  auth: {
    enabled: boolean;
    api_keys_env?: string | null;
    allow_anonymous_when_unset: boolean;
  };
  rate_limit: {
    store: RateLimitStoreKind;
    valkey_url_env?: string | null;
    fail_open: boolean;
    requests_per_minute: number;
    window_ms: number;
  };
  telemetry: ServeTelemetryConfig;
  models: ServeModelConfig[];
}

export function validateServeConfig(raw: unknown): ServeConfig {
  if (!raw || typeof raw !== "object") {
    throw new Error("Serve config must be a YAML/JSON object");
  }
  const obj = raw as Record<string, unknown>;
  const srv = (obj.server ?? {}) as Record<string, unknown>;
  const auth = (obj.auth ?? {}) as Record<string, unknown>;
  const rl = (obj.rate_limit ?? {}) as Record<string, unknown>;
  const telemetry = (obj.telemetry ?? {}) as Record<string, unknown>;
  const modelsRaw = obj.models;

  if (!Array.isArray(modelsRaw) || modelsRaw.length === 0) {
    throw new Error("Serve config must declare at least one model under `models:`");
  }

  const storeRaw = String(rl.store ?? "memory").trim();
  if (storeRaw !== "memory" && storeRaw !== "valkey") {
    throw new Error(`rate_limit.store must be 'memory' or 'valkey', got: ${storeRaw}`);
  }

  const seenIds = new Set<string>();
  const models: ServeModelConfig[] = modelsRaw.map((m, idx) => {
    if (!m || typeof m !== "object") {
      throw new Error(`models[${idx}] must be an object`);
    }
    const item = m as Record<string, unknown>;
    const id = String(item.id ?? "").trim();
    const upstream_url = String(item.upstream_url ?? "").trim().replace(/\/+$/, "");
    const upstream_model = String(item.upstream_model ?? "").trim();
    if (!id || !upstream_url || !upstream_model) {
      throw new Error(`models[${idx}] requires non-empty id, upstream_url, and upstream_model`);
    }
    if (seenIds.has(id)) {
      throw new Error(`Duplicate public model id in serve config: ${id}`);
    }
    seenIds.add(id);

    const capsRaw = Array.isArray(item.capabilities) ? item.capabilities : ["chat", "completions"];
    const capabilities = capsRaw.map((c) => {
      if (c !== "chat" && c !== "completions" && c !== "tools") {
        throw new Error(`models[${idx}] invalid capability: ${String(c)}`);
      }
      return c;
    });

    return {
      id,
      upstream_url,
      upstream_model,
      upstream_api_key_env: item.upstream_api_key_env ? String(item.upstream_api_key_env) : null,
      capabilities,
      max_context_tokens: Math.max(64, Number(item.max_context_tokens ?? 4096)),
      max_output_tokens: Math.max(1, Number(item.max_output_tokens ?? 1024)),
      owned_by: String(item.owned_by ?? "rai-llm"),
    };
  });

  return {
    server: {
      host: String(srv.host ?? "127.0.0.1"),
      port: Number(srv.port ?? 8787),
      cors_origins: Array.isArray(srv.cors_origins) ? srv.cors_origins.map(String) : [],
      cors_origins_env: srv.cors_origins_env ? String(srv.cors_origins_env) : null,
      upstream_timeout_ms: Math.max(100, Number(srv.upstream_timeout_ms ?? 30_000)),
      max_concurrent_streams: Math.max(1, Number(srv.max_concurrent_streams ?? 64)),
      metrics_enabled: srv.metrics_enabled === undefined ? true : Boolean(srv.metrics_enabled),
      metrics_token_env: srv.metrics_token_env ? String(srv.metrics_token_env) : null,
    },
    auth: {
      enabled: Boolean(auth.enabled ?? true),
      api_keys_env: auth.api_keys_env ? String(auth.api_keys_env) : null,
      allow_anonymous_when_unset: Boolean(auth.allow_anonymous_when_unset ?? false),
    },
    rate_limit: {
      store: storeRaw,
      valkey_url_env: rl.valkey_url_env ? String(rl.valkey_url_env) : "VALKEY_URL",
      fail_open: rl.fail_open === undefined ? true : Boolean(rl.fail_open),
      requests_per_minute: Math.max(1, Number(rl.requests_per_minute ?? 60)),
      window_ms: Math.max(1000, Number(rl.window_ms ?? 60_000)),
    },
    telemetry: {
      langfuse_url_env: telemetry.langfuse_url_env ? String(telemetry.langfuse_url_env) : null,
      langfuse_public_key_env: telemetry.langfuse_public_key_env ? String(telemetry.langfuse_public_key_env) : null,
      langfuse_secret_key_env: telemetry.langfuse_secret_key_env ? String(telemetry.langfuse_secret_key_env) : null,
    },
    models,
  };
}

export function loadServeConfigFile(path: string): ServeConfig {
  const text = readFileSync(path, "utf-8");
  return validateServeConfig(parseYaml(text));
}
