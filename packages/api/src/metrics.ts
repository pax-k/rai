/** Zero-dependency Prometheus text-format metrics collector for the Rai API gateway. */

const TTFT_BUCKETS_SEC = [0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10] as const;

function escapeLabel(value: string): string {
  return value.replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\n/g, "\\n");
}

function formatLabels(labels: Record<string, string>): string {
  const parts = Object.entries(labels).map(([k, v]) => `${k}="${escapeLabel(v)}"`);
  return parts.length > 0 ? `{${parts.join(",")}}` : "";
}

interface HistogramData {
  buckets: number[];
  sum: number;
  count: number;
}

export class GatewayMetrics {
  private readonly requestsTotal = new Map<string, number>();
  private readonly rateLimitedTotal = new Map<string, number>();
  private readonly upstreamErrorsTotal = new Map<string, number>();
  private readonly activeStreams = new Map<string, number>();
  private readonly ttftHistograms = new Map<string, HistogramData>();

  recordRequest(model: string, path: string, status: number): void {
    const key = formatLabels({ model, path, status: String(status) });
    this.requestsTotal.set(key, (this.requestsTotal.get(key) ?? 0) + 1);
  }

  recordRateLimited(scope: "key" | "ip"): void {
    const key = formatLabels({ scope });
    this.rateLimitedTotal.set(key, (this.rateLimitedTotal.get(key) ?? 0) + 1);
  }

  recordUpstreamError(model: string, code: string): void {
    const key = formatLabels({ model, code });
    this.upstreamErrorsTotal.set(key, (this.upstreamErrorsTotal.get(key) ?? 0) + 1);
  }

  incActiveStreams(model: string): void {
    const key = formatLabels({ model });
    this.activeStreams.set(key, (this.activeStreams.get(key) ?? 0) + 1);
  }

  decActiveStreams(model: string): void {
    const key = formatLabels({ model });
    const next = Math.max(0, (this.activeStreams.get(key) ?? 0) - 1);
    this.activeStreams.set(key, next);
  }

  getTotalActiveStreams(): number {
    let total = 0;
    for (const v of this.activeStreams.values()) total += v;
    return total;
  }

  observeTtft(model: string, ttftMs: number): void {
    const sec = Math.max(0, ttftMs / 1000);
    let hist = this.ttftHistograms.get(model);
    if (!hist) {
      hist = { buckets: new Array(TTFT_BUCKETS_SEC.length).fill(0), sum: 0, count: 0 };
      this.ttftHistograms.set(model, hist);
    }
    for (let i = 0; i < TTFT_BUCKETS_SEC.length; i++) {
      const bound = TTFT_BUCKETS_SEC[i];
      if (bound !== undefined && sec <= bound) {
        hist.buckets[i] = (hist.buckets[i] ?? 0) + 1;
      }
    }
    hist.sum += sec;
    hist.count += 1;
  }

  formatPrometheus(): string {
    const lines: string[] = [];

    lines.push("# HELP rai_gateway_requests_total Total inference requests handled by the gateway.");
    lines.push("# TYPE rai_gateway_requests_total counter");
    for (const [labels, val] of this.requestsTotal) {
      lines.push(`rai_gateway_requests_total${labels} ${val}`);
    }

    lines.push("# HELP rai_gateway_rate_limited_total Total requests rejected with HTTP 429.");
    lines.push("# TYPE rai_gateway_rate_limited_total counter");
    for (const [labels, val] of this.rateLimitedTotal) {
      lines.push(`rai_gateway_rate_limited_total${labels} ${val}`);
    }

    lines.push("# HELP rai_gateway_upstream_errors_total Total upstream connection, timeout, or 5xx errors.");
    lines.push("# TYPE rai_gateway_upstream_errors_total counter");
    for (const [labels, val] of this.upstreamErrorsTotal) {
      lines.push(`rai_gateway_upstream_errors_total${labels} ${val}`);
    }

    lines.push("# HELP rai_gateway_active_streams Current number of active SSE streaming responses.");
    lines.push("# TYPE rai_gateway_active_streams gauge");
    for (const [labels, val] of this.activeStreams) {
      lines.push(`rai_gateway_active_streams${labels} ${val}`);
    }

    lines.push("# HELP rai_gateway_ttft_seconds Time to first upstream response byte in seconds.");
    lines.push("# TYPE rai_gateway_ttft_seconds histogram");
    for (const [model, hist] of this.ttftHistograms) {
      const m = escapeLabel(model);
      for (let i = 0; i < TTFT_BUCKETS_SEC.length; i++) {
        lines.push(`rai_gateway_ttft_seconds_bucket{model="${m}",le="${TTFT_BUCKETS_SEC[i]}"} ${hist.buckets[i]}`);
      }
      lines.push(`rai_gateway_ttft_seconds_bucket{model="${m}",le="+Inf"} ${hist.count}`);
      lines.push(`rai_gateway_ttft_seconds_sum{model="${m}"} ${hist.sum.toFixed(6)}`);
      lines.push(`rai_gateway_ttft_seconds_count{model="${m}"} ${hist.count}`);
    }

    return `${lines.join("\n")}\n`;
  }
}
