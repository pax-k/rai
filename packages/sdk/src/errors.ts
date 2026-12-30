import type { OpenAIErrorEnvelope } from "./types.js";

export class RaiError extends Error {
  readonly status?: number;
  readonly code?: string | null;
  readonly type?: string;
  readonly param?: string | null;

  constructor(
    message: string,
    opts?: { status?: number; code?: string | null; type?: string; param?: string | null; cause?: unknown },
  ) {
    super(message, { cause: opts?.cause });
    this.name = "RaiError";
    this.status = opts?.status;
    this.code = opts?.code;
    this.type = opts?.type;
    this.param = opts?.param;
  }
}

export class RaiAuthError extends RaiError {
  constructor(message: string, opts?: { status?: number; code?: string | null; type?: string }) {
    super(message, opts);
    this.name = "RaiAuthError";
  }
}

export class RaiBadRequestError extends RaiError {
  constructor(message: string, opts?: { status?: number; code?: string | null; type?: string; param?: string | null }) {
    super(message, opts);
    this.name = "RaiBadRequestError";
  }
}

export class RaiRateLimitError extends RaiError {
  readonly retryAfterMs?: number;

  constructor(
    message: string,
    opts?: { status?: number; code?: string | null; type?: string; retryAfterMs?: number },
  ) {
    super(message, opts);
    this.name = "RaiRateLimitError";
    this.retryAfterMs = opts?.retryAfterMs;
  }
}

export class RaiServerError extends RaiError {
  constructor(message: string, opts?: { status?: number; code?: string | null; type?: string }) {
    super(message, opts);
    this.name = "RaiServerError";
  }
}

export class RaiTimeoutError extends RaiError {
  constructor(message: string, cause?: unknown) {
    super(message, { code: "timeout", type: "timeout_error", cause });
    this.name = "RaiTimeoutError";
  }
}

export class RaiAbortError extends RaiError {
  constructor(message = "Request aborted", cause?: unknown) {
    super(message, { code: "aborted", type: "abort_error", cause });
    this.name = "RaiAbortError";
  }
}

export function parseRetryAfterMs(header: string | null): number | undefined {
  if (!header) return undefined;
  const seconds = Number(header);
  if (Number.isFinite(seconds) && seconds >= 0) {
    return Math.round(seconds * 1000);
  }
  const dateMs = Date.parse(header);
  if (Number.isFinite(dateMs)) {
    return Math.max(0, dateMs - Date.now());
  }
  return undefined;
}

export async function errorFromResponse(res: Response): Promise<RaiError> {
  const status = res.status;
  let message = `HTTP ${status} ${res.statusText || ""}`.trim();
  let code: string | null | undefined;
  let type: string | undefined;
  let param: string | null | undefined;

  try {
    const text = await res.text();
    if (text) {
      try {
        const parsed = JSON.parse(text) as Partial<OpenAIErrorEnvelope>;
        if (parsed.error && typeof parsed.error.message === "string") {
          message = parsed.error.message;
          code = parsed.error.code;
          type = parsed.error.type;
          param = parsed.error.param;
        } else {
          message = text.slice(0, 400);
        }
      } catch {
        message = text.slice(0, 400);
      }
    }
  } catch {
    // Keep default HTTP status message.
  }

  if (status === 401 || status === 403) {
    return new RaiAuthError(message, { status, code, type });
  }
  if (status === 429) {
    return new RaiRateLimitError(message, {
      status,
      code,
      type,
      retryAfterMs: parseRetryAfterMs(res.headers.get("retry-after")),
    });
  }
  if (status >= 400 && status < 500) {
    return new RaiBadRequestError(message, { status, code, type, param });
  }
  if (status >= 500) {
    return new RaiServerError(message, { status, code, type });
  }
  return new RaiError(message, { status, code, type, param });
}
