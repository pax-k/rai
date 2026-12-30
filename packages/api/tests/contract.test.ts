import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { RaiAuthError, RaiBadRequestError, RaiClient, RaiRateLimitError } from "@rai-llm/sdk";
import {
  createGatewayHandler,
  createMockUpstreamHandler,
  GatewayMetrics,
  validateServeConfig,
  ValkeyRateLimitStore,
  type GatewayTraceEvent,
  type ServeConfig,
  type ValkeyCommandExecutor,
} from "../src/index.js";

function makeTestConfig(overrides?: Partial<ServeConfig>): ServeConfig {
  return validateServeConfig({
    server: {
      host: "127.0.0.1",
      port: 8787,
      cors_origins: ["http://localhost:5173"],
      upstream_timeout_ms: 5000,
      max_concurrent_streams: 4,
      metrics_enabled: true,
    },
    auth: { enabled: true, api_keys_env: "TEST_RAI_KEYS", allow_anonymous_when_unset: false },
    rate_limit: { store: "memory", requests_per_minute: 5, window_ms: 60_000, fail_open: true },
    models: [
      {
        id: "demo-chat",
        upstream_url: "http://mock-upstream/v1",
        upstream_model: "upstream-chat-v1",
        capabilities: ["chat", "completions"],
        max_context_tokens: 4096,
        max_output_tokens: 128,
        owned_by: "rai-llm",
      },
      {
        id: "demo-base",
        upstream_url: "http://mock-upstream/v1",
        upstream_model: "upstream-base-v1",
        capabilities: ["completions"],
        max_context_tokens: 4096,
        max_output_tokens: 64,
        owned_by: "rai-llm",
      },
    ],
    ...overrides,
  });
}

function makeInProcessClient(config: ServeConfig, apiKey?: string, extraEnv?: Record<string, string>) {
  const mockUpstream = createMockUpstreamHandler();
  let lastUpstreamBody: Record<string, unknown> | null = null;
  const traces: GatewayTraceEvent[] = [];

  const gateway = createGatewayHandler(config, {
    env: { TEST_RAI_KEYS: "rai_valid_1,rai_valid_2", ...extraEnv },
    log: () => {},
    onTrace: (ev) => {
      traces.push(ev);
    },
    fetch: async (input, init) => {
      const req = new Request(String(input), init);
      lastUpstreamBody = (await req.clone().json()) as Record<string, unknown>;
      return mockUpstream(req);
    },
  });

  const client = new RaiClient({
    baseUrl: "http://gateway.local/v1",
    apiKey,
    maxRetries: 0,
    fetch: async (input, init) => gateway(new Request(String(input), init)),
  });

  return { gateway, client, traces, getLastUpstreamBody: () => lastUpstreamBody };
}

describe("OpenAI-compatible API gateway contract", () => {
  it("exposes /healthz without auth and /v1/models with valid Bearer key", async () => {
    const { gateway, client } = makeInProcessClient(makeTestConfig(), "rai_valid_1");

    const health = await gateway(new Request("http://gateway.local/healthz"));
    expect(health.status).toBe(200);
    const healthJson = (await health.json()) as { status: string; models: unknown[] };
    expect(healthJson.status).toBe("ok");
    expect(healthJson.models).toHaveLength(2);

    const models = await client.models.list();
    expect(models.object).toBe("list");
    expect(models.data.map((m) => m.id)).toEqual(["demo-chat", "demo-base"]);
  });

  it("rejects missing or invalid API keys with 401 OpenAI envelope and supports sha256: hashed keys", async () => {
    const { client } = makeInProcessClient(makeTestConfig(), "wrong_key");
    await expect(client.models.list()).rejects.toBeInstanceOf(RaiAuthError);

    const rawSecret = "rai_hashed_secret_key";
    const digest = createHash("sha256").update(rawSecret).digest("hex");
    const hashed = makeInProcessClient(makeTestConfig(), rawSecret, {
      TEST_RAI_KEYS: `sha256:${digest}`,
    });
    const models = await hashed.client.models.list();
    expect(models.data).toHaveLength(2);
  });

  it("enforces model aliases, capability checks, and max_output_tokens cap", async () => {
    const { client, traces, getLastUpstreamBody } = makeInProcessClient(makeTestConfig(), "rai_valid_1");

    // Calling /v1/chat/completions on a completions-only base model -> 400
    await expect(
      client.chat.completions.create({
        model: "demo-base",
        messages: [{ role: "user", content: "Salut" }],
      }),
    ).rejects.toBeInstanceOf(RaiBadRequestError);

    // Calling with max_tokens > model.max_output_tokens gets capped before hitting upstream
    const res = await client.chat.completions.create({
      model: "demo-chat",
      messages: [{ role: "user", content: "Bună ziua!" }],
      max_tokens: 9999,
      stream: false,
      ...({ tools: [{ type: "function", function: { name: "noop" } }] } as Record<string, unknown>),
    });
    expect(res.model).toBe("demo-chat"); // public alias restored
    expect(getLastUpstreamBody()?.model).toBe("upstream-chat-v1");
    expect(getLastUpstreamBody()?.max_tokens).toBe(128);
    expect(getLastUpstreamBody()?.tools).toBeUndefined();
    expect(traces).toHaveLength(1);
    expect(traces[0]?.model).toBe("demo-chat");
  });

  it("streams chat and text completions via SSE cleanly and rewrites upstream model aliases", async () => {
    const { client } = makeInProcessClient(makeTestConfig(), "rai_valid_2");

    const chatStream = await client.chat.completions.create({
      model: "demo-chat",
      messages: [{ role: "user", content: "Testează diacriticele" }],
      stream: true,
    });
    let chatText = "";
    const seenChatModels = new Set<string>();
    for await (const chunk of chatStream) {
      if (chunk.model) seenChatModels.add(chunk.model);
      chatText += chunk.choices[0]?.delta.content ?? "";
    }
    expect(chatText).toContain("ă, â, î, ș, ț");
    expect([...seenChatModels]).toEqual(["demo-chat"]);

    const cmplStream = await client.completions.create({
      model: "demo-base",
      prompt: "România",
      stream: true,
    });
    let cmplText = "";
    const seenCmplModels = new Set<string>();
    for await (const chunk of cmplStream) {
      if (chunk.model) seenCmplModels.add(chunk.model);
      cmplText += chunk.choices[0]?.text ?? "";
    }
    expect(cmplText).toContain("diacritice corecte");
    expect([...seenCmplModels]).toEqual(["demo-base"]);
  });

  it("enforces rate limits with 429 and Retry-After headers, plus CORS preflight", async () => {
    const { gateway, client } = makeInProcessClient(
      makeTestConfig({ rate_limit: { store: "memory", requests_per_minute: 2, window_ms: 60_000, fail_open: true } }),
      "rai_valid_1",
    );

    // CORS preflight
    const preflight = await gateway(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "OPTIONS",
        headers: { Origin: "http://localhost:5173" },
      }),
    );
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get("access-control-allow-origin")).toBe("http://localhost:5173");

    // 2 allowed requests, 3rd returns 429
    await client.models.list();
    await client.models.list();
    await expect(client.models.list()).rejects.toBeInstanceOf(RaiRateLimitError);
  });

  it("exposes Prometheus /metrics and tracks requests, TTFT, and active streams", async () => {
    const { gateway, client } = makeInProcessClient(makeTestConfig(), "rai_valid_1");
    await client.completions.create({ model: "demo-base", prompt: "Salut" });

    const metricsRes = await gateway(new Request("http://gateway.local/metrics"));
    expect(metricsRes.status).toBe(200);
    expect(metricsRes.headers.get("content-type")).toContain("text/plain");
    const text = await metricsRes.text();
    expect(text).toContain('rai_gateway_requests_total{model="demo-base",path="/v1/completions",status="200"} 1');
    expect(text).toContain('rai_gateway_ttft_seconds_count{model="demo-base"} 1');
  });

  it("returns 504 on upstream timeout and 503 when max_concurrent_streams is reached", async () => {
    // 1. Upstream timeout -> 504
    const timeoutCfg = makeTestConfig({
      server: {
        host: "127.0.0.1",
        port: 8787,
        cors_origins: [],
        upstream_timeout_ms: 100,
        max_concurrent_streams: 2,
        metrics_enabled: true,
      },
    });
    const slowGateway = createGatewayHandler(timeoutCfg, {
      env: { TEST_RAI_KEYS: "k1" },
      log: () => {},
      fetch: async (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(init.signal?.reason ?? new Error("aborted")));
        }),
    });
    const res504 = await slowGateway(
      new Request("http://gateway.local/v1/completions", {
        method: "POST",
        headers: { Authorization: "Bearer k1", "Content-Type": "application/json" },
        body: JSON.stringify({ model: "demo-base", prompt: "test" }),
      }),
    );
    expect(res504.status).toBe(504);

    // 2. Concurrent stream backpressure -> 503
    const metrics = new GatewayMetrics();
    metrics.incActiveStreams("demo-chat");
    const capCfg = makeTestConfig({
      server: {
        host: "127.0.0.1",
        port: 8787,
        cors_origins: [],
        upstream_timeout_ms: 5000,
        max_concurrent_streams: 1,
        metrics_enabled: true,
      },
    });
    const capGateway = createGatewayHandler(capCfg, {
      env: { TEST_RAI_KEYS: "k1" },
      metrics,
      log: () => {},
    });
    const res503 = await capGateway(
      new Request("http://gateway.local/v1/completions", {
        method: "POST",
        headers: { Authorization: "Bearer k1", "Content-Type": "application/json" },
        body: JSON.stringify({ model: "demo-base", prompt: "test", stream: true }),
      }),
    );
    expect(res503.status).toBe(503);
  });

  it("supports ValkeyRateLimitStore sliding window and fail-open fallback", async () => {
    const entries = new Map<string, number[]>();
    const fakeExecutor: ValkeyCommandExecutor = {
      async evalSlidingWindow(key, nowMs, windowMs, maxRequests) {
        const list = (entries.get(key) ?? []).filter((ts) => ts > nowMs - windowMs);
        if (list.length >= maxRequests) {
          entries.set(key, list);
          return { allowed: false, count: list.length, oldestMs: list[0] ?? nowMs };
        }
        list.push(nowMs);
        entries.set(key, list);
        return { allowed: true, count: list.length, oldestMs: list[0] ?? nowMs };
      },
    };
    const store = new ValkeyRateLimitStore(fakeExecutor, 2, 60_000, { now: () => 1_000_000 });
    expect((await store.consume("k1")).allowed).toBe(true);
    expect((await store.consume("k1")).allowed).toBe(true);
    const blocked = await store.consume("k1");
    expect(blocked.allowed).toBe(false);
    expect(blocked.remaining).toBe(0);

    // Fail-open when Valkey throws
    const brokenStore = new ValkeyRateLimitStore(
      {
        async evalSlidingWindow() {
          throw new Error("ECONNREFUSED");
        },
      },
      2,
      60_000,
      { failOpen: true },
    );
    expect((await brokenStore.consume("k1")).allowed).toBe(true);
  });
});
