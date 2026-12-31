# ADR 0006: Prototype mix and the April gate

Status: proposed (for 20 January 2027)

## Decision
Train the 1B prototype on a **20B-token mix, about 40% Romanian**, the rest English educational text,
code and maths, so the model is multilingual from the start. The mix is `configs/mix/prototype.yaml`
(check it with `uv run python data/mix.py configs/mix/prototype.yaml`), with each source's licence:

| Stage | Share of tokens | Romanian (web + institutional) | English edu | Code | Maths |
|---|---|---|---|---|---|
| `main` | 90% | 40% (34 + 6) | 32% | 18% | 10% |
| `anneal` | 10% | 50% (40 + 10) | 15% | 20% | 15% |

- `anneal` runs at a falling learning rate (WSD, ADR 0004) and uses only the top quality tier of
  Romanian web text. Over both stages Romanian is about 41%, about 8B tokens.
- Sources: our pipeline's Romanian output after the per-domain cap (`capped/`, ADR 0001), FineWeb-Edu, Stack-Edu and FineMath. `verified:
  false` in the config means a licence is still to check before release.
- **Experiment 3** (completed 31 December 2026, [reports/exp3/bpb.md](../../reports/exp3/bpb.md)) tested 30%, 40%, and 50% Romanian at 150M with frozen `bpe-96k-ro70` (3B ref tokens): `30%` regressed Romanian by +0.013–0.019 BPB, while **`50%` Romanian beat `40%` across all three decision domains** (`web` −0.0121, `wiki` −0.0055, `legal_ws_collapsed` −0.0078; all `p_holm = 0.0006`) while still outperforming Neurograf-1.5B on `en`, `code`, and `maths`. This favours 50% Romanian (or 45–50% main / 55–60% anneal) for the Romanian-first April Gate; confirmed at 500M in Experiment 5.
- **Data order:** training logs the per-source composition of the stream, and no source may run out
  within a stage.
- The tokenizer sample is separate: 45–50% Romanian by characters (`tokenizer_sample`, ADR 0002).

**The April gate** decides what follows the prototype. Scale from scratch (**direction A**) only if
all four hold:

1. The 1B is **non-inferior** to the reference on the native Romanian suite (ADR 0003): the lower
   bound of the 95% paired-bootstrap interval of (our 1B minus the reference) is above −3 points. The
   reference is Neurograf 560M and 1.5B, both scored in our harness and interpolated log-linearly in
   total parameter count to our model's size (Neurograf's 586M and 1,516M from its Table 8, ours with
   its tied embeddings); the interpolation is applied to per-item scores inside each
   bootstrap resample. All scores are taken after the final learning-rate decay.
2. Our tokenizer needs at least 20% fewer tokens than **each** of Llama 3, Gemma 3 and the open
   multilingual baseline's tokenizer (EuroLLM-9B's, whichever open multilingual model experiment 7
   scores) on the curated set (held-out Wikipedia, legal text
   and books), measured with `tokenizer/chars_per_token.py`. Web text is reported separately and not
   gated. Neurograf's 80k tokenizer is reported as a reference, not a target. How the bar is read
   (point estimate, round-trip and diacritics) and what stands in for legal text are in ADR 0002's gate.
3. At least 30B Romanian tokens pass the quality bar.
4. Compute is allocated for the next runs.

Otherwise adapt a larger open model by continued pretraining (**direction B**), or do both (**direction
C**). The schedule and what comes after are in the [prototype plan](../plan/prototype-2027.md).

## Why
- The prototype needs only about 8B Romanian tokens, so it can draw on the cleanest tier.
- Code and maths are kept in from the start, and given more weight late, as comparable models do.
- Fixing the gate's thresholds now means April's result is not a matter of opinion.
- On 1,000 questions a model's 95% interval is about ±3 points, as wide as the margin, so a point
  estimate cannot decide condition 1; a paired interval can. The bar is demanding by design:
  Neurograf trained on 131B Romanian tokens, our 1B on about 8B. Interpolation is reasonable because
  Neurograf's WWTBM accuracy is close to log-linear in parameters: 19.55 points per decade under
  per-token scoring ([Neurograf, Section 5.4](https://arxiv.org/abs/2610.13134)), and about 21 under the
  byte-normalised scoring the gate uses (fitted on Table 13).
- Condition 2 is per baseline because Neurograf's own tokenizer needs only about 18% fewer tokens
  than the original Gemma tokenizer on lightly curated text (4.33 against 3.56 characters per token) and about 28% fewer
  on heavily curated text (4.42 against 3.17) ([Neurograf, Table 1](https://arxiv.org/abs/2610.13134));
  Gemma 3's tokenizer has to be measured with our script. An English vocabulary loses most on legal
  text and books (61.8% and 58.8% of native efficiency, against 71.8% on web text), so those make up the curated set
  ([Neurograf, Section 3.7](https://arxiv.org/abs/2610.13134)).
- Knowledge benchmarks cannot separate 150M runs: Neurograf's 160M stays at about 36% on WWTBM, where
  chance is 25% ([Neurograf, Section 5.3](https://arxiv.org/abs/2610.13134)).
- Neurograf's loss curves rise and fall at the same token positions at every size, which the authors
  suggest, as a qualitative observation, is tied to the shared shard order and to source streams
  running out ([Neurograf, Sections 2.4 and 4.4](https://arxiv.org/abs/2610.13134)); hence the data-order
  rule, as a precaution.
- Condition 3 depends on where the quality bar sits. [FineWeb2-Edu-Ro](https://doi.org/10.18653/v1/2026.loreslm-1.13) keeps 31.60B tokens at score 2.0 and above,
  22.55B at 2.5, 15.23B at 3.0, 9.15B at 3.5 and 2.66B at 4.0, on FineWeb-2 only and in an unstated
  tokenizer. The prototype's 8B Romanian tokens fit at 3.5; 30B needs a threshold near 2.0, or the same
  classifier applied to FuLG and HPLT as well.
- Until experiment 1 measures overlap, plan at the cautious end, about 69B unique tokens rather than
  242B. Within [FuLG](https://doi.org/10.48550/arXiv.2407.13657) alone, exact deduplication removed 37% and fuzzy deduplication half of the rest,
  so only about a third survived deduplication; corpora drawn from the same Common Crawl dumps are
  likely to overlap near the top of the 30–80% range. Quality filtering then cuts further, toward
  condition 3's 30B, so 69B is a deduplication figure, not the quality-filtered supply.
- The 30B threshold is enough for 3B, not for 8B. A 3B on 300B tokens at 40% Romanian needs 120B
  Romanian tokens, four passes over 30B. About 8B needs **about 40B–100B unique** quality Romanian tokens
  (375B and 1T training tokens) at **no more than four passes**; repetition is benign up to about four
  passes and harmful past sixteen. Token and hour figures: [cost-estimates.csv](../inventory/cost-estimates.csv).
- Evidence, options weighed and sources: [decision log](../decisions/log.md) and [strategy](../strategy.md).

## Reopen if
- Experiment 3 at 150M favours another Romanian share.
- The team changes the gate's thresholds.
- Unique Romanian tokens after deduplication (experiment 1) fall far outside 69B–242B.

## Open items
- `available_tokens` for the Romanian sources, from experiment 1 (`overlap.md`).
- The quality bar behind condition 3: the classifier and its threshold, chosen by volume (ADR 0001
  open items).
- Topic rebalancing of the Romanian share once topic labels exist; English science text and code are
  already in the mix.
- An adapted open model of about 8B is optional for April but required before the 8B decision. It is
  scored as a base model and after instruction tuning; the 8B decision compares base models (our
  8B's predicted bits per byte and native-suite score against the adapted model's), and the
  instruct scores are reported alongside.
