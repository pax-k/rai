# Experiment 2: Vocabulary choice (BPB comparison)

## Decision

- **Choice:** `bpe-96k-ro70` (vocab `96,000`)
- **Rule branch:** `all_three` (`split=false`, `needs_team_ratification=false`)
- **Reason:** smallest vocabulary within noise/practical equivalence on web, wiki, and legal_ws_collapsed

## Seed-averaged BPB

| candidate | vocab | seeds | web | wiki | legal_ws_collapsed | legal (rep) | books (rep) | en (rep) | code (rep) | maths (rep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bpe-64k-ro70 | 64,000 | 2 | 0.9748 | 1.1006 | 0.7372 | 0.6522 | 1.3327 | 0.9821 | 0.9575 | 0.8708 |
| bpe-96k-ro70 | 96,000 | 2 | 0.9689 | 1.0996 | 0.7376 | 0.6480 | 1.3311 | 0.9760 | 0.9561 | 0.8679 |
| bpe-128k-ro70 | 128,000 | 1 | 0.9653 | 1.0957 | 0.7354 | 0.6466 | 1.3260 | 0.9712 | 0.9555 | 0.8646 |

## Per-seed BPB

| candidate | seed | web | wiki | legal_ws_collapsed | legal | books | en | code | maths |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bpe-64k-ro70 | s0 | 0.9739 | 1.0989 | 0.7352 | 0.6513 | 1.3323 | 0.9806 | 0.9557 | 0.8692 |
| bpe-64k-ro70 | s1 | 0.9756 | 1.1023 | 0.7393 | 0.6531 | 1.3331 | 0.9835 | 0.9593 | 0.8725 |
| bpe-96k-ro70 | s0 | 0.9673 | 1.0950 | 0.7332 | 0.6458 | 1.3272 | 0.9740 | 0.9533 | 0.8646 |
| bpe-96k-ro70 | s1 | 0.9706 | 1.1042 | 0.7420 | 0.6503 | 1.3349 | 0.9780 | 0.9590 | 0.8711 |
| bpe-128k-ro70 | s0 | 0.9653 | 1.0957 | 0.7354 | 0.6466 | 1.3260 | 0.9712 | 0.9555 | 0.8646 |

## Domains and effective sample size

| domain | role | docs | bytes | Kish N_eff | best arm | best BPB | margin |
|---|---|---:|---:|---:|---|---:|---:|
| web | decision | 1,526 | 5,226,924 | 490.7 | bpe-128k-ro70 | 0.9653 | 0.0050 |
| wiki | decision | 2,759 | 5,254,853 | 359.4 | bpe-128k-ro70 | 1.0957 | 0.0055 |
| legal_ws_collapsed | decision | 132 | 3,661,030 | 15.5 | bpe-128k-ro70 | 0.7354 | 0.0050 |
| legal | reported | 132 | 4,252,553 | 19.3 | bpe-128k-ro70 | 0.6466 | 0.0050 |
| books | reported | 235 | 2,163,009 | 14.6 | bpe-128k-ro70 | 1.3260 | 0.0066 |
| en | reported | 230 | 1,006,754 | 100.6 | bpe-128k-ro70 | 0.9712 | 0.0050 |
| code | reported | 299 | 1,007,518 | 54.7 | bpe-128k-ro70 | 0.9555 | 0.0050 |
| maths | reported | 195 | 1,042,744 | 59.0 | bpe-128k-ro70 | 0.8646 | 0.0050 |

## Pairwise decision checks (vs domain best, Holm-corrected across 3 decision domains)

| domain | candidate | vs | diff | 95% CI | Holm CI | p | p_holm | margin | within_margin | within_noise |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| web | bpe-64k-ro70 | bpe-128k-ro70 | +0.0095 | [+0.0089, +0.0100] | [+0.0088, +0.0101] | 0.0002 | 0.0006 | 0.0050 | false | false |
| web | bpe-96k-ro70 | bpe-128k-ro70 | +0.0036 | [+0.0032, +0.0040] | [+0.0031, +0.0041] | 0.0002 | 0.0006 | 0.0050 | true | true |
| web | bpe-128k-ro70 | bpe-128k-ro70 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0050 | true | true |
| wiki | bpe-64k-ro70 | bpe-128k-ro70 | +0.0049 | [-0.0039, +0.0096] | [-0.0068, +0.0097] | 0.1854 | 0.3708 | 0.0055 | true | true |
| wiki | bpe-96k-ro70 | bpe-128k-ro70 | +0.0038 | [-0.0021, +0.0071] | [-0.0039, +0.0072] | 0.1686 | 0.3372 | 0.0055 | true | true |
| wiki | bpe-128k-ro70 | bpe-128k-ro70 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0055 | true | true |
| legal_ws_collapsed | bpe-64k-ro70 | bpe-128k-ro70 | +0.0018 | [-0.0071, +0.0062] | [-0.0088, +0.0065] | 0.5921 | 0.5921 | 0.0050 | true | true |
| legal_ws_collapsed | bpe-96k-ro70 | bpe-128k-ro70 | +0.0022 | [-0.0029, +0.0051] | [-0.0039, +0.0053] | 0.3144 | 0.3372 | 0.0050 | true | true |
| legal_ws_collapsed | bpe-128k-ro70 | bpe-128k-ro70 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 1.0000 | 1.0000 | 0.0050 | true | true |
