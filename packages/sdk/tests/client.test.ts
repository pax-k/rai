import { describe, expect, it } from "vitest";
import {
  RaiAbortError,
  RaiAuthError,
  RaiClient,
  RaiRateLimitError,
  RaiServerError,
} from "../src/index.js";

function streamFromChunks(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      for (const c of chunks) controller.enqueue(c);
      controller.close();
    },
  });
}

describe("@rai-llm/sdk RaiClient", () => {
  it("lists models and sends Bearer token", async () => {
    let capturedAuth: string | null = null;
    let capturedUrl = "";

    const client = new RaiClient({
      baseUrl: "http://mock.local",
      apiKey: "rai_test_key",
      fetch: async (input, init) => {
        capturedUrl = String(input);
        capturedAuth = new Headers(init?.headers).get("authorization");
        return new Response(
          JSON.stringify({
            object: "list",
            data: [{ id: "local-chat", object: "model", created: 1, owned_by: "rai-llm" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });

    const list = await client.models.list();
    expect(capturedUrl).toBe("http://mock.local/v1/models");
    expect(capturedAuth).toBe("Bearer rai_test_key");
    expect(list.data[0]?.id).toBe("local-chat");
  });

  it("streams chat completions across split UTF-8 Romanian diacritic boundaries", async () => {
    const enc = new TextEncoder();
    const frame1 = enc.encode(
      `data: ${JSON.stringify({
        id: "c1",
        object: "chat.completion.chunk",
        created: 1,
        model: "local-chat",
        choices: [{ index: 0, delta: { role: "assistant", content: "Școala " }, finish_reason: null }],
      })}\n\n`,
    );
    const frame2 = enc.encode(
      `: keep-alive\n\ndata: ${JSON.stringify({
        id: "c1",
        object: "chat.completion.chunk",
        created: 1,
        model: "local-chat",
        choices: [{ index: 0, delta: { content: "românească" }, finish_reason: "stop" }],
      })}\n\ndata: [DONE]\n\n`,
    );

    // Split right in the middle of a multi-byte UTF-8 sequence.
    const combined = new Uint8Array(frame1.length + frame2.length);
    combined.set(frame1, 0);
    combined.set(frame2, frame1.length);
    const splitAt = frame1.indexOf(0xc8) + 1; // middle of 'Ș' (0xC8 0x98)

    const client = new RaiClient({
      baseUrl: "http://mock.local/v1",
      fetch: async () =>
        new Response(streamFromChunks([combined.slice(0, splitAt), combined.slice(splitAt)]), {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
    });

    const stream = await client.chat.completions.create({
      model: "local-chat",
      messages: [{ role: "user", content: "Salut" }],
      stream: true,
    });

    let text = "";
    for await (const chunk of stream) {
      text += chunk.choices[0]?.delta.content ?? "";
    }
    expect(text).toBe("Școala românească");
  });

  it("retries 429 and 503 with backoff and succeeds", async () => {
    let attempts = 0;
    const client = new RaiClient({
      baseUrl: "http://mock.local/v1",
      maxRetries: 2,
      retryBaseDelayMs: 1,
      fetch: async () => {
        attempts += 1;
        if (attempts === 1) {
          return new Response(JSON.stringify({ error: { message: "rate limited" } }), {
            status: 429,
            headers: { "Retry-After": "0" },
          });
        }
        if (attempts === 2) {
          return new Response(JSON.stringify({ error: { message: "temporary outage" } }), { status: 503 });
        }
        return new Response(
          JSON.stringify({
            id: "cmpl-1",
            object: "text_completion",
            created: 1,
            model: "local-base",
            choices: [{ index: 0, text: " continuat", finish_reason: "stop" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });

    const res = await client.completions.create({ model: "local-base", prompt: "Text" });
    expect(attempts).toBe(3);
    expect(res.choices[0]?.text).toBe(" continuat");
  });

  it("maps HTTP errors to typed error subclasses and honors AbortSignal", async () => {
    const authClient = new RaiClient({
      baseUrl: "http://mock.local/v1",
      maxRetries: 0,
      fetch: async () => new Response(JSON.stringify({ error: { message: "Invalid key" } }), { status: 401 }),
    });
    await expect(authClient.models.list()).rejects.toBeInstanceOf(RaiAuthError);

    const rlClient = new RaiClient({
      baseUrl: "http://mock.local/v1",
      maxRetries: 0,
      fetch: async () =>
        new Response(JSON.stringify({ error: { message: "Too many" } }), {
          status: 429,
          headers: { "Retry-After": "5" },
        }),
    });
    try {
      await rlClient.models.list();
      expect.unreachable("should throw");
    } catch (e) {
      expect(e).toBeInstanceOf(RaiRateLimitError);
      expect((e as RaiRateLimitError).retryAfterMs).toBe(5000);
    }

    const srvClient = new RaiClient({
      baseUrl: "http://mock.local/v1",
      maxRetries: 0,
      fetch: async () => new Response(JSON.stringify({ error: { message: "Boom" } }), { status: 500 }),
    });
    await expect(srvClient.models.list()).rejects.toBeInstanceOf(RaiServerError);

    const ac = new AbortController();
    ac.abort("user cancelled");
    await expect(authClient.models.list({ signal: ac.signal })).rejects.toBeInstanceOf(RaiAbortError);
  });
});
