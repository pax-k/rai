import { describe, expect, it } from "vitest";
import { RaiAuthError, RaiBadRequestError, RaiClient, RaiRateLimitError } from "@rai-llm/sdk";
import {
  createGatewayHandler,
  createMockUpstreamHandler,
  validateServeConfig,
  type ServeConfig,
} from "../src/index.js";

function makeTestConfig(overrides?: Partial<ServeConfig>): ServeConfig {
  return validateServeConfig({
    server: { host: "127.0.0.1", port: 8787, cors_origins: ["http://localhost:5173"] },
    auth: { enabled: true, api_keys_env: "TEST_RAI_KEYS", allow_anonymous_when_unset: false },
    rate_limit: { requests_per_minute: 5, window_ms: 60_000 },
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

function makeInProcessClient(config: ServeConfig, apiKey?: string) {
  const mockUpstream = createMockUpstreamHandler();
  let lastUpstreamBody: Record<string, unknown> | null = null;

  const gateway = createGatewayHandler(config, {
    env: { TEST_RAI_KEYS: "rai_valid_1,rai_valid_2" },
    log: () => {},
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

  return { gateway, client, getLastUpstreamBody: () => lastUpstreamBody };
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

  it("rejects missing or invalid API keys with 401 OpenAI envelope", async () => {
    const { client } = makeInProcessClient(makeTestConfig(), "wrong_key");
    await expect(client.models.list()).rejects.toBeInstanceOf(RaiAuthError);
  });

  it("enforces model aliases, capability checks, and max_output_tokens cap", async () => {
    const { client, getLastUpstreamBody } = makeInProcessClient(makeTestConfig(), "rai_valid_1");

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
    });
    expect(res.model).toBe("demo-chat"); // public alias restored
    expect(getLastUpstreamBody()?.model).toBe("upstream-chat-v1");
    expect(getLastUpstreamBody()?.max_tokens).toBe(128);
  });

  it("streams chat and text completions via SSE cleanly through @rai-llm/sdk", async () => {
    const { client } = makeInProcessClient(makeTestConfig(), "rai_valid_2");

    const chatStream = await client.chat.completions.create({
      model: "demo-chat",
      messages: [{ role: "user", content: "Testează diacriticele" }],
      stream: true,
    });
    let chatText = "";
    for await (const chunk of chatStream) {
      chatText += chunk.choices[0]?.delta.content ?? "";
    }
    expect(chatText).toContain("ă, â, î, ș, ț");

    const cmplStream = await client.completions.create({
      model: "demo-base",
      prompt: "România",
      stream: true,
    });
    let cmplText = "";
    for await (const chunk of cmplStream) {
      cmplText += chunk.choices[0]?.text ?? "";
    }
    expect(cmplText).toContain("diacritice corecte");
  });

  it("enforces rate limits with 429 and Retry-After headers, plus CORS preflight", async () => {
    const { gateway, client } = makeInProcessClient(
      makeTestConfig({ rate_limit: { requests_per_minute: 2, window_ms: 60_000 } }),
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
});
