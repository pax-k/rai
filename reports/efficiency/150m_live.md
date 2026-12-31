# Serving Efficiency & KV-Cache Benchmark (E10)

- **Tokenizer fertility:** `1.34` tok/word (vs baseline `2.25` → `-40.44%` tokens & KV, `-64.53%` $O(N^2)$ prefill, `+67.91%` words/window)

| Model | Mode | Batch | Seq len | Ro words | Weights (Q4 / bf16 MB) | KV (MB) | Total Q4+KV (MB) | TTFT (ms) | TPOT (ms) | tok/s | Ro words/s | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `artifacts/models/exp3/150m-ro50-bpe-96k-ro70-s0` | `live_cuda_bfloat16` | 1 | 512 | 382 | 114.4 / 457.6 | 12.75 | 127.1 | 9.48 | 8.347 | 119.8 | 89.4 | 708.0 |
| `artifacts/models/exp3/150m-ro50-bpe-96k-ro70-s0` | `live_cuda_bfloat16` | 1 | 4,096 | 3,057 | 114.4 / 457.6 | 96.75 | 211.1 | 11.64 | 8.220 | 121.7 | 90.8 | 2,207.0 |
| `artifacts/models/exp3/150m-ro50-bpe-96k-ro70-s0` | `live_cuda_bfloat16` | 16 | 512 | 382 | 114.4 / 457.6 | 204.00 | 318.4 | 17.57 | 8.239 | 1,942.0 | 1,449.2 | 3,991.1 |
| `artifacts/models/exp3/150m-ro50-bpe-96k-ro70-s0` | `live_cuda_bfloat16` | 16 | 4,096 | 3,057 | 114.4 / 457.6 | 1,548.00 | 1,662.4 | 142.75 | 8.236 | 1,942.8 | 1,449.8 | 27,902.0 |
