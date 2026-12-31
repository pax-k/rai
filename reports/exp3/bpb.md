# Experiment 3: Romanian share ablation (BPB comparison)

## Decision

- **Choice:** `ro50-bpe-96k-ro70` (vocab `96,000`)
- **Rule branch:** `all_three` (`split=false`, `needs_team_ratification=false`)
- **Reason:** lowest pooled decision BPB among arms within noise/practical equivalence on web, wiki, and legal_ws_collapsed (equal vocabularies)

## Seed-averaged BPB

| candidate | vocab | seeds | web | wiki | legal_ws_collapsed | legal (rep) | books (rep) | en (rep) | code (rep) | maths (rep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ro30-bpe-96k-ro70 | 96,000 | 1 | 0.9846 | 1.1081 | 0.7471 | 0.6585 | 1.3459 | 0.9643 | 0.9369 | 0.8533 |
| ro40-bpe-96k-ro70 | 96,000 | 1 | 0.9673 | 1.0950 | 0.7332 | 0.6458 | 1.3272 | 0.9740 | 0.9533 | 0.8646 |
| ro50-bpe-96k-ro70 | 96,000 | 1 | 0.9552 | 1.0895 | 0.7254 | 0.6424 | 1.3170 | 0.9854 | 0.9708 | 0.8837 |

## Per-seed BPB

| candidate | seed | web | wiki | legal_ws_collapsed | legal | books | en | code | maths |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ro30-bpe-96k-ro70 | s0 | 0.9846 | 1.1081 | 0.7471 | 0.6585 | 1.3459 | 0.9643 | 0.9369 | 0.8533 |
| ro40-bpe-96k-ro70 | s0 | 0.9673 | 1.0950 | 0.7332 | 0.6458 | 1.3272 | 0.9740 | 0.9533 | 0.8646 |
| ro50-bpe-96k-ro70 | s0 | 0.9552 | 1.0895 | 0.7254 | 0.6424 | 1.3170 | 0.9854 | 0.9708 | 0.8837 |

## Domains and effective sample size

| domain | role | docs | bytes | Kish N_eff | best arm | best BPB | margin |
|---|---|---:|---:|---:|---|---:|---:|
| web | decision | 1,526 | 5,226,924 | 490.7 | ro50-bpe-96k-ro70 | 0.9552 | 0.0050 |
| wiki | decision | 2,759 | 5,254,853 | 359.4 | ro50-bpe-96k-ro70 | 1.0895 | 0.0054 |
| legal_ws_collapsed | decision | 132 | 3,661,030 | 15.5 | ro50-bpe-96k-ro70 | 0.7254 | 0.0050 |
| legal | reported | 132 | 4,252,553 | 19.3 | ro50-bpe-96k-ro70 | 0.6424 | 0.0050 |
| books | reported | 235 | 2,163,009 | 14.6 | ro50-bpe-96k-ro70 | 1.3170 | 0.0066 |
| en | reported | 230 | 1,006,754 | 100.6 | ro30-bpe-96k-ro70 | 0.9643 | 0.0050 |
| code | reported | 299 | 1,007,518 | 54.7 | ro30-bpe-96k-ro70 | 0.9369 | 0.0050 |
| maths | reported | 195 | 1,042,744 | 59.0 | ro30-bpe-96k-ro70 | 0.8533 | 0.0050 |

## Pairwise decision checks (vs domain best, Holm-corrected across 3 decision domains)

| domain | candidate | vs | diff | 95% CI | Holm CI | p | p_holm | margin | within_margin | within_noise |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| web | ro30-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0293 | [+0.0285, +0.0302] | [+0.0283, +0.0303] | 0.0002 | 0.0006 | 0.0050 | false | false |
| web | ro40-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0120 | [+0.0114, +0.0126] | [+0.0113, +0.0127] | 0.0002 | 0.0006 | 0.0050 | false | false |
| web | ro50-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0050 | true | true |
| wiki | ro30-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0187 | [+0.0165, +0.0218] | [+0.0165, +0.0218] | 0.0002 | 0.0006 | 0.0054 | false | false |
| wiki | ro40-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0055 | [+0.0041, +0.0067] | [+0.0041, +0.0067] | 0.0002 | 0.0006 | 0.0054 | false | false |
| wiki | ro50-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0054 | true | true |
| legal_ws_collapsed | ro30-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0217 | [+0.0173, +0.0288] | [+0.0165, +0.0303] | 0.0002 | 0.0006 | 0.0050 | false | false |
| legal_ws_collapsed | ro40-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0078 | [+0.0053, +0.0119] | [+0.0048, +0.0129] | 0.0002 | 0.0006 | 0.0050 | false | false |
| legal_ws_collapsed | ro50-bpe-96k-ro70 | ro50-bpe-96k-ro70 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0050 | true | true |
