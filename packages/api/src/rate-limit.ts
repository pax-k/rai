/** Pluggable rate-limiter interface + default in-memory sliding-window store. */

export interface RateLimitResult {
  allowed: boolean;
  limit: number;
  remaining: number;
  resetMs: number;
}

export interface RateLimitStore {
  consume(key: string): Promise<RateLimitResult> | RateLimitResult;
}

export class MemoryRateLimitStore implements RateLimitStore {
  private readonly hits = new Map<string, number[]>();

  constructor(
    private readonly maxRequests: number,
    private readonly windowMs: number,
    private readonly now: () => number = () => Date.now(),
  ) {}

  consume(key: string): RateLimitResult {
    const t = this.now();
    const cutoff = t - this.windowMs;
    const prev = this.hits.get(key) ?? [];
    const active = prev.filter((ts) => ts > cutoff);

    if (active.length >= this.maxRequests) {
      const oldest = active[0] ?? t;
      const resetMs = Math.max(1, oldest + this.windowMs - t);
      this.hits.set(key, active);
      return {
        allowed: false,
        limit: this.maxRequests,
        remaining: 0,
        resetMs,
      };
    }

    active.push(t);
    this.hits.set(key, active);
    return {
      allowed: true,
      limit: this.maxRequests,
      remaining: Math.max(0, this.maxRequests - active.length),
      resetMs: this.windowMs,
    };
  }
}
