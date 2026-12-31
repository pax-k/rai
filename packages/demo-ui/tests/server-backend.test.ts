import { afterEach, describe, expect, it, vi } from "vitest";
import { createDemoBackendHandler } from "../server/index.js";
import { ServerTransport } from "../src/transport/server.js";

describe("@rai-llm/demo-ui server backend", () => {
  it("proxies /api/models and streams /api/chat without exposing API keys", async () => {
    let seenAuth: string | null = null;
    const handler = createDemoBackendHandler({
      apiBaseUrl: "http://gateway.local/v1",
      apiKey: "server_secret_key",
      fetch: async (input, init) => {
        seenAuth = new Headers(init?.headers).get("authorization");
        const url = String(input);
        if (url.endsWith("/models")) {
          return new Response(
            JSON.stringify({
              object: "list",
              data: [{ id: "local-chat", object: "model", created: 1, owned_by: "rai-llm", capabilities: ["chat"] }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        const enc = new TextEncoder();
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(
              enc.encode(
                `data: ${JSON.stringify({
                  id: "c1",
                  object: "chat.completion.chunk",
                  created: 1,
                  model: "local-chat",
                  choices: [{ index: 0, delta: { content: "Bună!" }, finish_reason: "stop" }],
                })}\n\ndata: [DONE]\n\n`,
              ),
            );
            c.close();
          },
        });
        return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      },
    });

    const modelsRes = await handler(new Request("http://demo.local/api/models"));
    expect(modelsRes.status).toBe(200);
    expect(seenAuth).toBe("Bearer server_secret_key");

    const chatRes = await handler(
      new Request("http://demo.local/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "local-chat", messages: [{ role: "user", content: "Salut" }] }),
      }),
    );
    expect(chatRes.status).toBe(200);
    const sse = await chatRes.text();
    expect(sse).toContain("Bună!");
    expect(sse).toContain("[DONE]");
  });

  it("returns 400 on malformed JSON body instead of throwing unhandled error", async () => {
    const handler = createDemoBackendHandler({
      apiBaseUrl: "http://gateway.local/v1",
      fetch: async () => new Response("unexpected", { status: 500 }),
    });

    const badRes = await handler(
      new Request("http://demo.local/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{not valid json",
      }),
    );
    expect(badRes.status).toBe(400);
    const json = (await badRes.json()) as { error?: { message?: string } };
    expect(json.error?.message).toContain("Malformed JSON");
  });

  describe("ServerTransport", () => {
    afterEach(() => {
      vi.unstubAllGlobals();
    });

    it("throws on SSE chunk error payloads and preserves tools capability", async () => {
      const enc = new TextEncoder();
      vi.stubGlobal("fetch", async (input: string) => {
        if (input.endsWith("/models")) {
          return new Response(
            JSON.stringify({
              data: [{ id: "rai-1b-instruct", capabilities: ["chat", "completions", "tools"] }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(enc.encode(`data: ${JSON.stringify({ error: { message: "upstream stream failed" } })}\n\n`));
            c.close();
          },
        });
        return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      });

      const transport = new ServerTransport("/api");
      const models = await transport.listModels();
      expect(models[0]?.capabilities).toEqual(["chat", "completions", "tools"]);

      await expect(async () => {
        for await (const _evt of transport.stream({
          model: "rai-1b-instruct",
          mode: "chat",
          messages: [{ role: "user", content: "Salut" }],
          temperature: 0.5,
          topP: 0.9,
          maxTokens: 64,
        })) {
          // consume
        }
      }).rejects.toThrow("upstream stream failed");
    });
  });
});
