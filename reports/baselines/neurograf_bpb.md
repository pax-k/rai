# Baseline `ro_bpb`: Neurograf 560M vs 1.5B

Strided sliding-window BPB (`window=2048, stride=1024`, no `[EOS]` prefix, `bfloat16` on Apple M3 Pro MPS) matching Neurograf's `max_position_embeddings: 2048`. Paired-document bootstrap uses `10,000` resamples (`seed=0`).

## Per-domain BPB

| Domain | Role in Exp 2 | Docs | Bytes | Kish $N_{\text{eff}}$ | `neurograf-560m` | `neurograf-1.5b` | Δ (`1.5b − 560m`) | 95% Paired-Doc CI | Rel Δ |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `web` | decision | 1,526 | 5,226,924 | 490.7 | 0.7592 | 0.6843 | -0.0749 | `[-0.0783, -0.0717]` | -9.9% |
| `wiki` | decision | 2,759 | 5,254,853 | 359.4 | 0.9484 | 0.9246 | -0.0239 | `[-0.0288, -0.0184]` | -2.5% |
| `legal_ws_collapsed` | decision | 132 | 3,661,030 | 15.5 | 0.5606 | 0.5073 | -0.0533 | `[-0.0687, -0.0377]` | -9.5% |
| `legal` | diagnostic | 132 | 4,252,553 | 19.3 | 2.5938 | 1.9708 | -0.6230 | `[-1.0219, -0.3826]` | -24.0% |
| `books` | reported | 235 | 2,163,009 | 14.6 | 1.1247 | 1.0403 | -0.0844 | `[-0.1107, -0.0668]` | -7.5% |
| `en` | reported | 230 | 1,006,754 | 100.6 | 1.0978 | 0.9867 | -0.1110 | `[-0.1143, -0.1077]` | -10.1% |
| `code` | guardrail | 299 | 1,007,518 | 54.7 | 1.5033 | 1.3951 | -0.1082 | `[-0.1848, -0.0521]` | -7.2% |
| `maths` | guardrail | 195 | 1,042,744 | 59.0 | 1.2613 | 1.1926 | -0.0686 | `[-0.0957, -0.0480]` | -5.4% |

## Findings

- **Monotonic scaling across all 8 domains:** Every 95% paired-doc CI lies strictly below 0 (`web` -9.9%, `legal_ws_collapsed` -9.5%, `wiki` -2.5%, `books` -7.5%, `en` -10.1%, `code` -7.2%, `maths` -5.4%).
- **Why `legal_ws_collapsed` decides for legal in Experiment 2:** Raw `eval/tokenizer/legal.jsonl` contains Wikisource Annex tables with up to 61% layout spaces (13.9% overall), inflating `neurograf-560m` BPB 4.6× (`0.5606` → `2.5938`) and widening the paired-doc 95% CI 20× (`0.031` → `0.639` bpb). Using `legal_ws_collapsed` as the decision domain keeps `eval/tokenizer/legal.jsonl` hashes untouched while eliminating space-run artifacts.

## Provenance

- `neurograf-560m`: `scores.json` sha256 `8743375e82abdfb4…`, `manifest.json` sha256 `a91312768d9dfdde…`
- `neurograf-1.5b`: `scores.json` sha256 `44209d6c3005ba47…`, `manifest.json` sha256 `1b5dcfef7b666d70…`
