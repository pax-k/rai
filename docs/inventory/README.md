# Resource inventory

*Ported from [Resource inventory](https://claude.ai/artifact/LqWueY79mwGqnAZSC6QUQF) on 27 December 2026.
This file is the source of truth; the artifact is a view of it.*

Data, compute, money and partners for the project, one CSV per sheet. Edit the CSVs here; the sheet follows.
Headers are lower_snake_case, links are plain URLs, numbers are unformatted and empty cells stay empty.
`owner` holds an organisation, never a person.

| File | What |
|---|---|
| [data-sources.csv](data-sources.csv) | Pretraining corpora, curated Romanian text and benchmarks: size, unit, licence, status |
| [compute.csv](compute.csv) | Routes to GPU time (EuroHPC calls, partner GPUs, cloud credits, Colab) and the next step for each |
| [funding.csv](funding.csv) | Possible funding sources and what each could pay for |
| [partners.csv](partners.csv) | Romanian groups with relevant work, their possible role and contact status |
| [cost-estimates.csv](cost-estimates.csv) | H100-hours and cost per training run; generated, do not edit by hand |
| [licences.yaml](licences.yaml) | Structured licence and provenance register checked by `data/mix.py --release` and `src/rai/cards.py` |

## Status vocabularies

| File | Column | Values |
|---|---|---|
| data-sources.csv | `status` | Verified, To check, Not usable |
| compute.csv | `status` | Confirmed, To check, Applied, Not for us |
| funding.csv | `status` | To check, Applying, Secured, Not eligible |
| partners.csv | `contact_status` | Not contacted, Contacted, In discussion, Joined |

`size` in data-sources.csv is in the row's `unit`. FineWeb-2 counts words, not tokens: at 1.417 tokens per
word its Romanian split is about 49.6B tokens. FuLG is Hub id `faur-ai/fulg`, ODC-BY, about 150B tokens.

## Cost estimates

`cost-estimates.csv` is the canonical source for every H100-hour and cost figure in the docs. It is written by
[tools/costs.py](../../tools/costs.py):

```bash
uv run python tools/costs.py
uv run pytest tests/test_costs.py
```

- H100-hours = 6 × parameters × tokens / (MFU × 989e12 FLOP/s) / 3600: training FLOP at a share (MFU) of
  an H100's dense BF16 peak. MFU is 40% for every run except 150M, which is overhead-bound and set at 12%
  (Neurograf measured 12.4% at 160M and 42–52% from 560M to 6B,
  [Table 10](https://arxiv.org/abs/2610.13134)), so a 150M run is ~6 H100-hours. Add 20–50% for restarts
  and evaluation. These count the body only (non-embedding parameters): the output layer, still computed with tied
  embeddings, adds roughly 50–100% at 150M, 25–45% at 500M and 15–30% at 1B for 64k–128k vocabularies
  (exact model shapes in `src/rai/model_shapes.py`; total hours with the 96k output layer are recorded in
  the `h100_hours_with_lm_head_96k` column of `cost-estimates.csv`), so a 150M run is about 9–12 H100-hours with it.
- Rounded hours: whole hours below 10, otherwise two significant figures, three when the leading digit is 1
  (so 12,639 → 12,600 and 33,704 → 34,000). Costs use the rounded hours.
- Prices per H100-hour, checked on 23 December 2026: **$2.50** cheap (marketplace and reserved; lowest
  listing $1.71, Hackceleration), **$4** typical (median on-demand $3.83, GetDeploying), **$8** big cluster
  (CoreWeave 8-GPU node at $8.07 per GPU). Sources are cited in the script; change the constants there.
- The two "whole prototype phase" rows are fixed budgets (500 and 1,000 H100-hours) for all runs, baselines
  and reruns, not computed from a model size.

`tests/test_costs.py` fails if the rounded hours drift from the sheet's values or if the committed CSV is
out of date with the script.

## Not in git

The sheet's Team tab (names, affiliations, hours, GitHub handles) stays out of the repository on purpose:
it is personal data. Contributors describe themselves with
[the contributor profile](../team/contributor-profile.md) and keep it wherever the team shares it.

---

*Produced by pax@paxdynamics.com, independent researcher.*
