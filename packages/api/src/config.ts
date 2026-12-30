import { readFileSync } from "node:fs";
import { parse as parseYaml } from "yaml";

export type ModelCapability = "chat" | "completions";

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

export interface ServeConfig {
  server: {
    host: string;
    port: number;
    cors_origins: string[];
  };
  auth: {
    enabled: boolean;
    api_keys_env?: string | null;
    allow_anonymous_when_unset: boolean;
  };
  rate_limit: {
    requests_per_minute: number;
    window_ms: number;
  };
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
  const modelsRaw = obj.models;

  if (!Array.isArray(modelsRaw) || modelsRaw.length === 0) {
    throw new Error("Serve config must declare at least one model under `models:`");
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
      if (c !== "chat" && c !== "completions") {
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
    },
    auth: {
      enabled: Boolean(auth.enabled ?? true),
      api_keys_env: auth.api_keys_env ? String(auth.api_keys_env) : null,
      allow_anonymous_when_unset: Boolean(auth.allow_anonymous_when_unset ?? false),
    },
    rate_limit: {
      requests_per_minute: Math.max(1, Number(rl.requests_per_minute ?? 60)),
      window_ms: Math.max(1000, Number(rl.window_ms ?? 60_000)),
    },
    models,
  };
}

export function loadServeConfigFile(path: string): ServeConfig {
  const text = readFileSync(path, "utf-8");
  return validateServeConfig(parseYaml(text));
}
