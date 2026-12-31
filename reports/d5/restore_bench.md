# Diacritic Restoration Benchmark (D5)

- **Docs:** 200 | **Noise:** `all` (`drop_prob=1.0`, `seed=42`)

| Restorer | DER | WDER | Sent Acc | CER | Non-diac edit rate | chars/sec |
|---|---:|---:|---:|---:|---:|---:|
| `identity` | 14.3038% | 29.0276% | 38.34% | 4.0789% | 0.0000% | 3,894,087,156.2 |
| `char:outputs/restore_models/char-d5` | 0.8160% | 1.8795% | 89.51% | 0.2327% | 0.0000% | 56,644.1 |
