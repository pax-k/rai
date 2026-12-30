import { RaiAbortError, RaiError } from "./errors.js";

/**
 * Parse a Server-Sent Events (SSE) byte stream into JSON payloads until `[DONE]` or EOF.
 * Preserves multi-byte UTF-8 sequences across chunk boundaries and cleans up on abort/return.
 */
export async function* parseSseJsonStream<T>(
  body: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
): AsyncGenerator<T, void, void> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let dataLines: string[] = [];

  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  signal?.addEventListener("abort", onAbort, { once: true });

  const flushEvent = (): { done: boolean; value?: T } | null => {
    if (dataLines.length === 0) return null;
    const payload = dataLines.join("\n").trim();
    dataLines = [];
    if (!payload) return null;
    if (payload === "[DONE]") return { done: true };
    try {
      return { done: false, value: JSON.parse(payload) as T };
    } catch (err) {
      throw new RaiError(`Failed to parse SSE JSON chunk: ${payload.slice(0, 200)}`, {
        code: "invalid_sse_json",
        cause: err,
      });
    }
  };

  try {
    while (true) {
      if (signal?.aborted) {
        throw new RaiAbortError("Stream aborted", signal.reason);
      }
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      let newlineIdx: number;
      while ((newlineIdx = buffer.indexOf("\n")) !== -1) {
        const rawLine = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;

        if (line === "") {
          const evt = flushEvent();
          if (evt?.done) return;
          if (evt && evt.value !== undefined) yield evt.value;
          continue;
        }
        if (line.startsWith(":")) {
          continue; // SSE comment / keep-alive
        }
        if (line.startsWith("data:")) {
          const data = line.slice(5);
          dataLines.push(data.startsWith(" ") ? data.slice(1) : data);
        }
      }
    }

    buffer += decoder.decode();
    if (buffer.trim().startsWith("data:")) {
      const data = buffer.trim().slice(5);
      dataLines.push(data.startsWith(" ") ? data.slice(1) : data);
    }
    const tail = flushEvent();
    if (tail && !tail.done && tail.value !== undefined) {
      yield tail.value;
    }
  } catch (err) {
    if (signal?.aborted) {
      throw new RaiAbortError("Stream aborted", signal.reason);
    }
    throw err;
  } finally {
    signal?.removeEventListener("abort", onAbort);
    try {
      await reader.cancel();
    } catch {
      // Ignore cancel errors on already-closed streams.
    }
    reader.releaseLock();
  }
}
