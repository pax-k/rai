import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { resolve } from "node:path";
import { loadServeConfigFile } from "./config.js";
import { createGatewayHandler } from "./gateway.js";
import { createMockUpstreamHandler } from "./mock-upstream.js";
import { TcpValkeyExecutor, ValkeyRateLimitStore } from "./valkey-rate-limit.js";

export const MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024;

export class PayloadTooLargeError extends Error {
  readonly status = 413;
  constructor(maxBytes: number) {
    super(`Request body exceeds maximum allowed size of ${maxBytes} bytes.`);
    this.name = "PayloadTooLargeError";
  }
}

export async function nodeReqToWebRequest(
  req: IncomingMessage,
  host: string,
  port: number,
  signal: AbortSignal,
  maxBodyBytes = MAX_REQUEST_BODY_BYTES,
): Promise<Request> {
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
    const contentLength = Number(req.headers["content-length"]);
    if (Number.isFinite(contentLength) && contentLength > maxBodyBytes) {
      throw new PayloadTooLargeError(maxBodyBytes);
    }
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    for await (const chunk of req) {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      totalBytes += buf.byteLength;
      if (totalBytes > maxBodyBytes) {
        throw new PayloadTooLargeError(maxBodyBytes);
      }
      chunks.push(buf);
    }
    const merged = Buffer.concat(chunks, totalBytes);
    body = new Uint8Array(merged.buffer.slice(merged.byteOffset, merged.byteOffset + merged.byteLength));
  }
  return new Request(url, { method: req.method, headers, body, signal });
}

async function writeWebResponse(webRes: Response, res: ServerResponse, signal: AbortSignal): Promise<void> {
  res.statusCode = webRes.status;
  webRes.headers.forEach((value, key) => {
    res.setHeader(key, value);
  });
  if (!webRes.body) {
    res.end();
    return;
  }
  const reader = webRes.body.getReader();
  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  signal.addEventListener("abort", onAbort, { once: true });
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done || res.writableEnded || res.destroyed) break;
      res.write(Buffer.from(value));
    }
  } catch {
    // Client closed stream mid-response.
  } finally {
    signal.removeEventListener("abort", onAbort);
    reader.releaseLock();
    if (!res.writableEnded) res.end();
  }
}

export function createNodeRequestListener(
  handler: (req: Request) => Promise<Response>,
  host: string,
  port: number,
): (req: IncomingMessage, res: ServerResponse) => Promise<void> {
  return async (req: IncomingMessage, res: ServerResponse) => {
    const abortController = new AbortController();
    const abortOnDisconnect = () => {
      if (!res.writableEnded) abortController.abort();
    };
    req.on("aborted", abortOnDisconnect);
    res.on("close", abortOnDisconnect);

    try {
      const webReq = await nodeReqToWebRequest(req, host, port, abortController.signal);
      const webRes = await handler(webReq);
      await writeWebResponse(webRes, res, abortController.signal);
    } catch (err) {
      if (!res.writableEnded && !res.destroyed) {
        if (err instanceof PayloadTooLargeError) {
          res.statusCode = 413;
          res.setHeader("Content-Type", "application/json");
          res.setHeader("Connection", "close");
          res.end(
            JSON.stringify({
              error: {
                message: err.message,
                type: "invalid_request_error",
                param: null,
                code: "payload_too_large",
              },
            }),
          );
          req.resume();
        } else {
          res.statusCode = 500;
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify({ error: { message: err instanceof Error ? err.message : "Internal server error" } }));
        }
      }
    } finally {
      req.off("aborted", abortOnDisconnect);
      res.off("close", abortOnDisconnect);
    }
  };
}

export function startNodeServer(
  handler: (req: Request) => Promise<Response>,
  host: string,
  port: number,
) {
  const server = createServer(createNodeRequestListener(handler, host, port));
  server.listen(port, host);
  return server;
}

const isMain = process.argv[1]?.endsWith("server.ts") || process.argv[1]?.endsWith("server.js");
if (isMain) {
  const configPath = resolve(process.env.SERVE_CONFIG ?? "../../configs/serve/local.yaml");
  const config = loadServeConfigFile(configPath);
  const withMock = process.argv.includes("--with-mock");
  const servers: ReturnType<typeof startNodeServer>[] = [];

  if (withMock) {
    servers.push(startNodeServer(createMockUpstreamHandler(), "127.0.0.1", 8788));
    console.log("Mock OpenAI upstream listening on http://127.0.0.1:8788/v1");
  }

  let rateLimitStore: ValkeyRateLimitStore | undefined;
  if (config.rate_limit.store === "valkey") {
    const valkeyEnv = config.rate_limit.valkey_url_env ?? "VALKEY_URL";
    const valkeyUrl = process.env[valkeyEnv];
    if (valkeyUrl) {
      rateLimitStore = new ValkeyRateLimitStore(
        new TcpValkeyExecutor(valkeyUrl),
        config.rate_limit.requests_per_minute,
        config.rate_limit.window_ms,
        {
          failOpen: config.rate_limit.fail_open,
          onError: (err) => console.error(JSON.stringify({ event: "valkey_error", error: String(err) })),
        },
      );
      console.log(`Using Valkey rate-limit store from ${valkeyEnv}`);
    } else {
      console.warn(`rate_limit.store=valkey configured, but ${valkeyEnv} is unset; falling back to in-memory store`);
    }
  }

  const handler = createGatewayHandler(config, { rateLimitStore });
  servers.push(startNodeServer(handler, config.server.host, config.server.port));
  console.log(`Rai OpenAI-compatible gateway listening on http://${config.server.host}:${config.server.port}/v1`);

  const shutdown = (signal: string) => {
    console.log(JSON.stringify({ event: "shutdown", signal }));
    for (const s of servers) {
      s.close();
    }
    setTimeout(() => process.exit(0), 5000).unref();
  };
  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT", () => shutdown("SIGINT"));
}
