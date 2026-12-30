import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { resolve } from "node:path";
import { loadServeConfigFile } from "./config.js";
import { createGatewayHandler } from "./gateway.js";
import { createMockUpstreamHandler } from "./mock-upstream.js";

async function nodeReqToWebRequest(req: IncomingMessage, host: string, port: number): Promise<Request> {
  const url = new URL(req.url ?? "/", `http://${req.headers.host ?? `${host}:${port}`}`);
  const headers = new Headers();
  for (const [k, v] of Object.entries(req.headers)) {
    if (Array.isArray(v)) {
      for (const item of v) headers.append(k, item);
    } else if (v !== undefined) {
      headers.set(k, v);
    }
  }
  const hasBody = req.method !== "GET" && req.method !== "HEAD" && req.method !== "OPTIONS";
  let body: Uint8Array<ArrayBuffer> | undefined;
  if (hasBody) {
    const chunks: Buffer[] = [];
    for await (const chunk of req) {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
    }
    const merged = Buffer.concat(chunks);
    body = new Uint8Array(merged.buffer.slice(merged.byteOffset, merged.byteOffset + merged.byteLength));
  }
  return new Request(url, { method: req.method, headers, body });
}

async function writeWebResponse(webRes: Response, res: ServerResponse): Promise<void> {
  res.statusCode = webRes.status;
  webRes.headers.forEach((value, key) => {
    res.setHeader(key, value);
  });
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

export function startNodeServer(
  handler: (req: Request) => Promise<Response>,
  host: string,
  port: number,
) {
  const server = createServer(async (req, res) => {
    try {
      const webReq = await nodeReqToWebRequest(req, host, port);
      const webRes = await handler(webReq);
      await writeWebResponse(webRes, res);
    } catch (err) {
      res.statusCode = 500;
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ error: { message: err instanceof Error ? err.message : "Internal server error" } }));
    }
  });
  server.listen(port, host);
  return server;
}

const isMain = process.argv[1]?.endsWith("server.ts") || process.argv[1]?.endsWith("server.js");
if (isMain) {
  const configPath = resolve(process.env.SERVE_CONFIG ?? "../../configs/serve/local.yaml");
  const config = loadServeConfigFile(configPath);
  const withMock = process.argv.includes("--with-mock");

  if (withMock) {
    startNodeServer(createMockUpstreamHandler(), "127.0.0.1", 8788);
    console.log("Mock OpenAI upstream listening on http://127.0.0.1:8788/v1");
  }

  const handler = createGatewayHandler(config);
  startNodeServer(handler, config.server.host, config.server.port);
  console.log(`Rai OpenAI-compatible gateway listening on http://${config.server.host}:${config.server.port}/v1`);
}
