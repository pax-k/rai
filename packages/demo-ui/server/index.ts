import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { RaiClient } from "@rai-llm/sdk";

export interface DemoBackendOptions {
  apiBaseUrl: string;
  apiKey?: string;
  fetch?: typeof globalThis.fetch;
}

/**
 * Minimal server-side demo backend: holds RAI_API_URL + RAI_API_KEY strictly server-side,
 * calls `@rai-llm/sdk`, and streams SSE events back to the browser playground.
 */
export function createDemoBackendHandler(opts: DemoBackendOptions): (req: Request) => Promise<Response> {
  const client = new RaiClient({
    baseUrl: opts.apiBaseUrl,
    apiKey: opts.apiKey,
    fetch: opts.fetch,
  });

  return async (req: Request): Promise<Response> => {
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, "");

    if (req.method === "GET" && path === "/api/models") {
      try {
        const list = await client.models.list({ signal: req.signal });
        return new Response(JSON.stringify(list), {
          status: 200,
          headers: { "Content-Type": "application/json; charset=utf-8" },
        });
      } catch (err) {
        return new Response(
          JSON.stringify({ error: { message: err instanceof Error ? err.message : String(err) } }),
          { status: 502, headers: { "Content-Type": "application/json; charset=utf-8" } },
        );
      }
    }

    if (req.method === "POST" && (path === "/api/chat" || path === "/api/completions")) {
      const body = (await req.json()) as Record<string, unknown>;
      const enc = new TextEncoder();

      try {
        const stream =
          path === "/api/chat"
            ? await client.chat.completions.create(
                {
                  model: String(body.model ?? ""),
                  messages: (body.messages ?? []) as Array<{ role: "system" | "user" | "assistant"; content: string }>,
                  temperature: body.temperature !== undefined ? Number(body.temperature) : undefined,
                  top_p: body.top_p !== undefined ? Number(body.top_p) : undefined,
                  max_tokens: body.max_tokens !== undefined ? Number(body.max_tokens) : undefined,
                  stream: true,
                },
                { signal: req.signal },
              )
            : await client.completions.create(
                {
                  model: String(body.model ?? ""),
                  prompt: String(body.prompt ?? ""),
                  temperature: body.temperature !== undefined ? Number(body.temperature) : undefined,
                  top_p: body.top_p !== undefined ? Number(body.top_p) : undefined,
                  max_tokens: body.max_tokens !== undefined ? Number(body.max_tokens) : undefined,
                  stream: true,
                },
                { signal: req.signal },
              );

        const bodyStream = new ReadableStream<Uint8Array>({
          async start(controller) {
            try {
              for await (const chunk of stream) {
                controller.enqueue(enc.encode(`data: ${JSON.stringify(chunk)}\n\n`));
              }
              controller.enqueue(enc.encode("data: [DONE]\n\n"));
            } catch (err) {
              const msg = err instanceof Error ? err.message : String(err);
              controller.enqueue(enc.encode(`data: ${JSON.stringify({ error: { message: msg } })}\n\n`));
            } finally {
              controller.close();
            }
          },
        });

        return new Response(bodyStream, {
          status: 200,
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
          },
        });
      } catch (err) {
        return new Response(
          JSON.stringify({ error: { message: err instanceof Error ? err.message : String(err) } }),
          { status: 502, headers: { "Content-Type": "application/json; charset=utf-8" } },
        );
      }
    }

    return new Response(JSON.stringify({ error: { message: `Not found: ${path}` } }), {
      status: 404,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  };
}

async function toWebRequest(req: IncomingMessage, port: number): Promise<Request> {
  const url = new URL(req.url ?? "/", `http://${req.headers.host ?? `127.0.0.1:${port}`}`);
  const headers = new Headers();
  for (const [k, v] of Object.entries(req.headers)) {
    if (typeof v === "string") headers.set(k, v);
  }
  const hasBody = req.method !== "GET" && req.method !== "HEAD";
  let body: Uint8Array<ArrayBuffer> | undefined;
  if (hasBody) {
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
    const merged = Buffer.concat(chunks);
    body = new Uint8Array(merged.buffer.slice(merged.byteOffset, merged.byteOffset + merged.byteLength));
  }
  return new Request(url, { method: req.method, headers, body });
}

async function sendWebResponse(webRes: Response, res: ServerResponse): Promise<void> {
  res.statusCode = webRes.status;
  webRes.headers.forEach((v, k) => res.setHeader(k, v));
  if (!webRes.body) {
    res.end();
    return;
  }
  const reader = webRes.body.getReader();
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      res.write(Buffer.from(value));
    }
  } finally {
    reader.releaseLock();
    res.end();
  }
}

const isMain = process.argv[1]?.endsWith("server/index.ts") || process.argv[1]?.endsWith("server/index.js");
if (isMain) {
  const port = Number(process.env.DEMO_SERVER_PORT ?? 8790);
  const apiBaseUrl = process.env.RAI_API_URL ?? "http://127.0.0.1:8787/v1";
  const apiKey = process.env.RAI_API_KEY;
  const handler = createDemoBackendHandler({ apiBaseUrl, apiKey });

  createServer(async (req, res) => {
    const webRes = await handler(await toWebRequest(req, port));
    await sendWebResponse(webRes, res);
  }).listen(port, "127.0.0.1", () => {
    console.log(`Rai demo server listening on http://127.0.0.1:${port} -> ${apiBaseUrl}`);
  });
}
