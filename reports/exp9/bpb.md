# Experiment 2: Vocabulary choice (BPB comparison)

## Decision

- **Choice:** `baseline-96k-s0` (vocab `96,000`)
- **Rule branch:** `all_three` (`split=false`, `needs_team_ratification=false`)
- **Reason:** lowest pooled decision BPB among arms within noise/practical equivalence on web, wiki, and legal_ws_collapsed (equal vocabularies)

## Seed-averaged BPB

| candidate | vocab | seeds | web | wiki | legal_ws_collapsed | legal (rep) | books (rep) | en (rep) | code (rep) | maths (rep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline-96k-s0 | 96,000 | 1 | 0.9673 | 1.0950 | 0.7332 | 0.6458 | 1.3272 | 0.9740 | 0.9533 | 0.8646 |
| exp9-combined-96k-s0 | 96,000 | 1 | 0.9678 | 1.0980 | 0.7354 | 0.6493 | 1.3279 | 0.9746 | 0.9538 | 0.8653 |

## Per-seed BPB

| candidate | seed | web | wiki | legal_ws_collapsed | legal | books | en | code | maths |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline-96k-s0 | s0 | 0.9673 | 1.0950 | 0.7332 | 0.6458 | 1.3272 | 0.9740 | 0.9533 | 0.8646 |
| exp9-combined-96k-s0 | s0 | 0.9678 | 1.0980 | 0.7354 | 0.6493 | 1.3279 | 0.9746 | 0.9538 | 0.8653 |

## Domains and effective sample size

| domain | role | docs | bytes | Kish N_eff | best arm | best BPB | margin |
|---|---|---:|---:|---:|---|---:|---:|
| web | decision | 1,526 | 5,226,924 | 490.7 | baseline-96k-s0 | 0.9673 | 0.0050 |
| wiki | decision | 2,759 | 5,254,853 | 359.4 | baseline-96k-s0 | 1.0950 | 0.0055 |
| legal_ws_collapsed | decision | 132 | 3,661,030 | 15.5 | baseline-96k-s0 | 0.7332 | 0.0050 |
| legal | reported | 132 | 4,252,553 | 19.3 | baseline-96k-s0 | 0.6458 | 0.0050 |
| books | reported | 235 | 2,163,009 | 14.6 | baseline-96k-s0 | 1.3272 | 0.0066 |
| en | reported | 230 | 1,006,754 | 100.6 | baseline-96k-s0 | 0.9740 | 0.0050 |
| code | reported | 299 | 1,007,518 | 54.7 | baseline-96k-s0 | 0.9533 | 0.0050 |
| maths | reported | 195 | 1,042,744 | 59.0 | baseline-96k-s0 | 0.8646 | 0.0050 |

## Pairwise decision checks (vs domain best, Holm-corrected across 3 decision domains)

| domain | candidate | vs | diff | 95% CI | Holm CI | p | p_holm | margin | within_margin | within_noise |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| web | baseline-96k-s0 | baseline-96k-s0 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0050 | true | true |
| web | exp9-combined-96k-s0 | baseline-96k-s0 | +0.0006 | [+0.0001, +0.0011] | [+0.0001, +0.0011] | 0.0130 | 0.0130 | 0.0050 | true | true |
| wiki | baseline-96k-s0 | baseline-96k-s0 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0055 | true | true |
| wiki | exp9-combined-96k-s0 | baseline-96k-s0 | +0.0031 | [+0.0021, +0.0045] | [+0.0019, +0.0049] | 0.0002 | 0.0006 | 0.0055 | true | true |
| legal_ws_collapsed | baseline-96k-s0 | baseline-96k-s0 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0050 | true | true |
| legal_ws_collapsed | exp9-combined-96k-s0 | baseline-96k-s0 | +0.0022 | [+0.0006, +0.0042] | [+0.0004, +0.0045] | 0.0040 | 0.0080 | 0.0050 | true | true |
