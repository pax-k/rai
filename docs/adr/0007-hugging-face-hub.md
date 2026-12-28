# ADR 0007: Releases on the Hugging Face Hub

Status: proposed (for 20 January 2027)

## Decision
Publish the project's tokenizer, models, data, evaluation results and demos on the **Hugging Face Hub**,
under **one organisation** (`rai-llm`, `https://huggingface.co/rai-llm`) owned by the project, not by a
person. Source code stays on GitHub; only Space app code and release cards live on the Hub. Release only
what the licences allow, and keep anything that could leak into training data, or that holds personal
data, off public repositories.

| What | Hub resource | Repo / Bucket ID | Visibility | When | Licence |
|---|---|---|---|---|---|
| Tokenizer, with a short technical note | model repo | `rai-llm/rai-tokenizer` | Public | When frozen (March 2027) | Apache 2.0 |
| Models, base then instruct, per size | model repo per size and kind | `rai-llm/rai-1b-base`, `rai-llm/rai-1b-instruct` (150M/500M optional) | Public from the 1B | April 2027 onwards | Apache 2.0 |
| Intermediate checkpoints | branches of the model's repo (`step-<n>`) | on the model repo | As the model | With the model | Apache 2.0 |
| Cleaned Romanian corpus | dataset repo | `rai-llm/rai-corpus-ro` | Public, only sources that allow redistribution | After the licence register is complete | Each source's own (FineWeb-2 and FuLG: ODC-BY) |
| Romanian evaluation tasks we build | dataset repo | `rai-llm/rai-eval-ro` | Public | As each is added to `eval/tasks/` | Each set's own |
| The fresh question set | dataset repo | `rai-llm/rai-eval-fresh` | **Private** until the set is retired | Provisioned early (before E5) | — |
| Evaluation results (lm-eval JSON per model) | dataset repo | `rai-llm/rai-eval-results` | Public | With baselines (X7) and each model | Apache 2.0 |
| Tokenizer comparison demo | Space (Static, free) | `rai-llm/rai-tokenizer-demo` | Private until freeze, then Public | Prototype team preview, public with tokenizer | Apache 2.0 |
| Romanian evaluation leaderboard | Space (Static, free) | `rai-llm/ro-leaderboard` | Public | With baseline results (X7) | Apache 2.0 |
| Interactive model playground / chat | Space (Gradio, ZeroGPU / Endpoint) | `rai-llm/rai-chat` | Public | With 1B / instruct | Apache 2.0 |
| Curated release grouping | Collection | under `rai-llm` | Public | At first public release | — |
| Working outputs (shards, nanotron checkpoints, Colab/cluster runs) | **Bucket** (mutable, no git history) | `hf://buckets/rai-llm/rai-runs` | **Private** | Provisioned immediately | — |

- **Repository layout is declared in `configs/release/hub.yaml`** (no tokens or secrets). Release and sync
  tools read it as the single source of truth.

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
- Which institution formally owns the `rai-llm` organisation (UTCN proposed as coordinator).
- Who holds write access beyond the initial admins.
- Whether to publish the 150M and 500M models, or only the 1B and later sizes.
- Licence checks for CulturaX and HPLT before any corpus release.
