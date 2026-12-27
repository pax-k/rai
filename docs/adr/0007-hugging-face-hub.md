# ADR 0007: Releases on the Hugging Face Hub

Status: proposed (for 20 January 2027)

## Decision
Publish the project's tokenizer, models, data and evaluation results on the **Hugging Face Hub**, under
**one organisation** owned by the project, not by a person. Release only what the licences allow, and keep
anything that could leak into training data, or that holds personal data, off public repositories.

| What | Hub repo | Visibility | When | Licence |
|---|---|---|---|---|
| Tokenizer, with a short technical note | model repo | Public | When frozen (March 2027) | Apache 2.0 |
| Models, base then instruct, per size | one model repo per size and kind | Public from the 1B; 150M and 500M optional | April 2027 onwards | Apache 2.0 |
| Intermediate checkpoints | branches of the model's repo (`step-<n>`) | As the model | With the model | Apache 2.0 |
| Cleaned Romanian corpus | dataset repo | Public, only sources that allow redistribution | After the licence register is complete | Each source's own (FineWeb-2 and FuLG: ODC-BY) |
| Romanian evaluation tasks we build | dataset repo | Public | As each is added to `eval/tasks/` | Each set's own |
| The fresh question set | dataset repo | **Private** until the set is retired | — | — |
| Evaluation results (lm-eval JSON per model) | dataset repo | Public | With each model | Apache 2.0 |
| Working outputs (Colab and cluster runs, unreleased checkpoints) | any | Private | Any time | — |

- **Every public repo's card names its commit, config, seed and data version**, the run manifest in
  ADR 0004, so the release can be rebuilt from this repository.
- **A source is released only once its licence is verified.** `verified: false` in `configs/mix/prototype.yaml`
  or "To check" in [data-sources.csv](../inventory/data-sources.csv) means not yet. Sources that cannot be
  redistributed ship as the recipe (`data/pipeline.py` and its config), not as data.
- **Personal data stays off the Hub.** Court and administrative text goes out only after CNP masking
  (ADR 0001) and only if its reuse terms allow it. The team list never goes on the Hub.
- **The fresh question set stays private**: once public it is crawled into future training data and stops
  being fresh (ADR 0003). Publish it only when it is retired and replaced.
- **Tokens:** read tokens for contributors (Colab secret `HF_TOKEN`); write access to the organisation only
  for the maintainers who publish releases.

## Why
- Romanian language work already lives on the Hub: FuLG, OpenLLM-Ro and Neurograf publish there, and
  CulturaX and FineWeb-2 are read from it. Releasing there puts our work beside the baselines it is compared with.
- The tools in this repository read the Hub directly: datatrove, `tokenizers`, `transformers` and
  lm-evaluation-harness. A released model is scored, fine-tuned or served without conversion.
- Checkpoints as branches of one repo keep the training run inspectable without a repo per step.
- A permissive Romanian model is new (OpenLLM-Ro's chat models are CC-BY-NC-4.0), so licence hygiene at
  release is part of what we offer. Strategy and decision log: [strategy](../strategy.md) ("Governance and
  legal"), [decision log](../decisions/log.md).

## Reopen if
- A sponsor or an allocation requires releases on another host.
- Legal counsel advises gating the models or the corpus (decision log, open items: legal).
- A source's licence forbids redistributing data derived from it.

## Open items
- The organisation's name and which organisation owns it (UTCN proposed as coordinator).
- Who holds write access.
- Whether to publish the 150M and 500M models, or only the 1B and later sizes.
- Licence checks for CulturaX and HPLT before any corpus release.
- A publish script under `tools/` that writes the card from the run manifest, so no release is uploaded by hand.
