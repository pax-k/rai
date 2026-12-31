/** Zero-dependency Valkey/Redis sliding-window RateLimitStore over RESP2 TCP. */

import { randomBytes } from "node:crypto";
import { createConnection } from "node:net";
import type { RateLimitResult, RateLimitStore } from "./rate-limit.js";

export interface ValkeySlidingWindowResult {
  allowed: boolean;
  count: number;
  oldestMs: number;
}

export interface ValkeyCommandExecutor {
  evalSlidingWindow(
    key: string,
    nowMs: number,
    windowMs: number,
    maxRequests: number,
    member: string,
  ): Promise<ValkeySlidingWindowResult>;
}

const SLIDING_WINDOW_LUA = `
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
local cutoff = now - window
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local count = redis.call('ZCARD', key)
if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local oldest_ts = tonumber(oldest[2]) or now
  return {0, count, oldest_ts}
end
redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window)
return {1, count + 1, now}
`.trim();

function encodeRespCommand(args: string[]): string {
  let out = `*${args.length}\r\n`;
  for (const arg of args) {
    out += `$${Buffer.byteLength(arg, "utf-8")}\r\n${arg}\r\n`;
  }
  return out;
}

function parseRespValue(buf: Buffer, offset = 0): { value: unknown; nextOffset: number } | null {
  if (offset >= buf.length) return null;
  const crlf = buf.indexOf("\r\n", offset);
  if (crlf === -1) return null;
  const byte = buf[offset];
  if (byte === undefined) return null;
  const prefix = String.fromCharCode(byte);
  const line = buf.subarray(offset + 1, crlf).toString("utf-8");

  if (prefix === "+") return { value: line, nextOffset: crlf + 2 };
  if (prefix === "-") throw new Error(`Valkey error: ${line}`);
  if (prefix === ":") return { value: Number(line), nextOffset: crlf + 2 };
  if (prefix === "$") {
    const len = Number(line);
    if (len === -1) return { value: null, nextOffset: crlf + 2 };
    const start = crlf + 2;
    const end = start + len;
    if (buf.length < end + 2) return null;
    return { value: buf.subarray(start, end).toString("utf-8"), nextOffset: end + 2 };
  }
  if (prefix === "*") {
    const count = Number(line);
    if (count === -1) return { value: null, nextOffset: crlf + 2 };
    const arr: unknown[] = [];
    let cur = crlf + 2;
    for (let i = 0; i < count; i++) {
      const parsed = parseRespValue(buf, cur);
      if (!parsed) return null;
      arr.push(parsed.value);
      cur = parsed.nextOffset;
    }
    return { value: arr, nextOffset: cur };
  }
  throw new Error(`Unexpected RESP prefix: ${prefix}`);
}

/** Minimal zero-dependency RESP2 TCP client for Valkey/Redis `redis://[user:pass@]host[:port]`. */
export class TcpValkeyExecutor implements ValkeyCommandExecutor {
  private readonly host: string;
  private readonly port: number;
  private readonly username: string | null;
  private readonly password: string | null;

  constructor(
    valkeyUrl: string,
    private readonly timeoutMs = 1500,
  ) {
    const parsed = new URL(valkeyUrl);
    this.host = parsed.hostname || "127.0.0.1";
    this.port = parsed.port ? Number(parsed.port) : 6379;
    this.username = parsed.username ? decodeURIComponent(parsed.username) : null;
    this.password = parsed.password ? decodeURIComponent(parsed.password) : null;
  }

  private sendCommands(commands: string[][]): Promise<unknown[]> {
    return new Promise((resolve, reject) => {
      const socket = createConnection({ host: this.host, port: this.port });
      let buffer = Buffer.alloc(0);
      const results: unknown[] = [];
      let settled = false;

      const finish = (err?: Error) => {
        if (settled) return;
        settled = true;
        socket.destroy();
        if (err) reject(err);
        else resolve(results);
      };

      socket.setTimeout(this.timeoutMs);
      socket.on("timeout", () => finish(new Error(`Valkey TCP timeout after ${this.timeoutMs}ms`)));
      socket.on("error", (err) => finish(err));

      socket.on("connect", () => {
        const payload = commands.map(encodeRespCommand).join("");
        socket.write(payload);
      });

      socket.on("data", (chunk) => {
        buffer = Buffer.concat([buffer, chunk]);
        try {
          let offset = 0;
          while (results.length < commands.length) {
            const parsed = parseRespValue(buffer, offset);
            if (!parsed) break;
            results.push(parsed.value);
            offset = parsed.nextOffset;
          }
          buffer = buffer.subarray(offset);
          if (results.length === commands.length) finish();
        } catch (err) {
          finish(err instanceof Error ? err : new Error(String(err)));
        }
      });
    });
  }

  async evalSlidingWindow(
    key: string,
    nowMs: number,
    windowMs: number,
    maxRequests: number,
    member: string,
  ): Promise<ValkeySlidingWindowResult> {
    const cmds: string[][] = [];
    if (this.username && this.password) {
      cmds.push(["AUTH", this.username, this.password]);
    } else if (this.password) {
      cmds.push(["AUTH", this.password]);
    }
    cmds.push([
      "EVAL",
      SLIDING_WINDOW_LUA,
      "1",
      key,
      String(nowMs),
      String(windowMs),
      String(maxRequests),
      member,
    ]);
    const replies = await this.sendCommands(cmds);
    const evalReply = replies[replies.length - 1];
    if (!Array.isArray(evalReply) || evalReply.length < 3) {
      throw new Error(`Unexpected Valkey EVAL reply: ${JSON.stringify(evalReply)}`);
    }
    return {
      allowed: Number(evalReply[0]) === 1,
      count: Number(evalReply[1]),
      oldestMs: Number(evalReply[2]),
    };
  }
}

export interface ValkeyRateLimitOptions {
  keyPrefix?: string;
  failOpen?: boolean;
  now?: () => number;
  onError?: (err: unknown) => void;
}

export class ValkeyRateLimitStore implements RateLimitStore {
  private readonly keyPrefix: string;
  private readonly failOpen: boolean;
  private readonly now: () => number;
  private readonly onError: (err: unknown) => void;
  private readonly instanceId = randomBytes(4).toString("hex");
  private seq = 0;

  constructor(
    private readonly executor: ValkeyCommandExecutor,
    private readonly maxRequests: number,
    private readonly windowMs: number,
    opts: ValkeyRateLimitOptions = {},
  ) {
    this.keyPrefix = opts.keyPrefix ?? "rai:rl:";
    this.failOpen = opts.failOpen ?? true;
    this.now = opts.now ?? (() => Date.now());
    this.onError = opts.onError ?? (() => {});
  }

  async consume(key: string): Promise<RateLimitResult> {
    const t = this.now();
    this.seq = (this.seq + 1) % 1_000_000;
    const member = `${t}:${this.instanceId}:${this.seq}`;
    try {
      const res = await this.executor.evalSlidingWindow(
        `${this.keyPrefix}${key}`,
        t,
        this.windowMs,
        this.maxRequests,
        member,
      );
      if (!res.allowed) {
        return {
          allowed: false,
          limit: this.maxRequests,
          remaining: 0,
          resetMs: Math.max(1, res.oldestMs + this.windowMs - t),
        };
      }
      return {
        allowed: true,
        limit: this.maxRequests,
        remaining: Math.max(0, this.maxRequests - res.count),
        resetMs: this.windowMs,
      };
    } catch (err) {
      this.onError(err);
      if (this.failOpen) {
        return {
          allowed: true,
          limit: this.maxRequests,
          remaining: this.maxRequests,
          resetMs: this.windowMs,
        };
      }
      throw err;
    }
  }
}
