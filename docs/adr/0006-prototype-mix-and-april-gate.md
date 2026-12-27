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
- Sources: our pipeline's Romanian output (ADR 0001), FineWeb-Edu, Stack-Edu and FineMath. `verified:
  false` in the config means a licence is still to check before release.
- **Experiment 3** tests Romanian at 30%, 40% and 50% at 150M; the shares above are proposals it settles.
- The tokenizer sample is separate: 45–50% Romanian by characters (`tokenizer_sample`, ADR 0002).

**The April gate** decides what follows the prototype. Scale from scratch (**direction A**) only if
all four hold:

1. The 1B is within 3 points of a same-size from-scratch baseline on the native Romanian suite (ADR 0003).
2. Our tokenizer needs at least 20% fewer tokens than the baselines' on curated Romanian.
3. At least 30B Romanian tokens pass the quality bar.
4. Compute is allocated for the next runs.

Otherwise adapt a larger open model by continued pretraining (**direction B**), or do both (**direction
C**). The schedule and what comes after are in the [prototype plan](../plan/prototype-2027.md).

## Why
- The prototype needs only about 8B Romanian tokens, so it can draw on the cleanest tier.
- Code and maths are kept in from the start, and given more weight late, as comparable models do.
- Fixing the gate's thresholds now means April's result is not a matter of opinion.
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
- The quality bar behind condition 3 (quality classifier, ADR 0001 open items).
- Which same-size from-scratch baseline condition 1 uses, scored in the same harness.
- An adapted open model of about 8B is optional for April but required before the 8B decision.
