import { describe, expect, it } from "vitest";
import { createDemoBackendHandler } from "../server/index.js";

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
});
