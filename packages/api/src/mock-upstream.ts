/**
 * Deterministic OpenAI-compatible mock upstream for offline local development and contract tests.
 * Supports both sync JSON and token-by-token SSE streaming for `/v1/chat/completions` and `/v1/completions`.
 */

function tokenizeForStream(text: string): string[] {
  return text.match(/\S+\s*/g) ?? [text];
}

function makeSseStream(events: unknown[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const evt of events) {
        controller.enqueue(enc.encode(`data: ${JSON.stringify(evt)}\n\n`));
      }
      controller.enqueue(enc.encode("data: [DONE]\n\n"));
      controller.close();
    },
  });
}

export function createMockUpstreamHandler(): (req: Request) => Promise<Response> {
  return async (req: Request): Promise<Response> => {
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, "");
    const created = Math.floor(Date.now() / 1000);

    if (req.method === "POST" && path.endsWith("/chat/completions")) {
      const body = (await req.json()) as {
        model?: string;
        messages?: Array<{ role: string; content?: string }>;
        stream?: boolean;
        max_tokens?: number;
      };
      const model = body.model ?? "mock-chat";
      const lastUser = [...(body.messages ?? [])].reverse().find((m) => m.role === "user")?.content ?? "";
      const reply = `Răspuns demonstrativ (mock) pentru: „${lastUser.slice(0, 80)}”. Diacriticele românești (ă, â, î, ș, ț) funcționează corect.`;
      const id = `chatcmpl-mock-${created}`;

      if (body.stream) {
        const pieces = tokenizeForStream(reply);
        const chunks = [
          {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [{ index: 0, delta: { role: "assistant", content: "" }, finish_reason: null }],
          },
          ...pieces.map((p) => ({
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [{ index: 0, delta: { content: p }, finish_reason: null }],
          })),
          {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
            usage: { prompt_tokens: 12, completion_tokens: pieces.length, total_tokens: 12 + pieces.length },
          },
        ];
        return new Response(makeSseStream(chunks), {
          status: 200,
          headers: { "Content-Type": "text/event-stream; charset=utf-8" },
        });
      }

      return new Response(
        JSON.stringify({
          id,
          object: "chat.completion",
          created,
          model,
          choices: [{ index: 0, message: { role: "assistant", content: reply }, finish_reason: "stop" }],
          usage: { prompt_tokens: 12, completion_tokens: 20, total_tokens: 32 },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    if (req.method === "POST" && path.endsWith("/completions")) {
      const body = (await req.json()) as { model?: string; prompt?: string | string[]; stream?: boolean };
      const model = body.model ?? "mock-base";
      const text = " continuă natural în limba română cu diacritice corecte (ă, â, î, ș, ț).";
      const id = `cmpl-mock-${created}`;

      if (body.stream) {
        const pieces = tokenizeForStream(text);
        const chunks = [
          ...pieces.map((p) => ({
            id,
            object: "text_completion",
            created,
            model,
            choices: [{ index: 0, text: p, finish_reason: null }],
          })),
          {
            id,
            object: "text_completion",
            created,
            model,
            choices: [{ index: 0, text: "", finish_reason: "stop" }],
          },
        ];
        return new Response(makeSseStream(chunks), {
          status: 200,
          headers: { "Content-Type": "text/event-stream; charset=utf-8" },
        });
      }

      return new Response(
        JSON.stringify({
          id,
          object: "text_completion",
          created,
          model,
          choices: [{ index: 0, text, finish_reason: "stop" }],
          usage: { prompt_tokens: 8, completion_tokens: 12, total_tokens: 20 },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    return new Response(JSON.stringify({ error: { message: `Not found: ${path}` } }), {
      status: 404,
      headers: { "Content-Type": "application/json" },
    });
  };
}
