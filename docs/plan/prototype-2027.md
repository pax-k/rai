# Prototype plan, February to April 2027

*Ported from [Romanian LLM: prototype plan, February to April 2027](https://claude.ai/artifact/PE4kyRCmiFxL71gRoLoeZU)
on 27 December 2026. This file is the source of truth; the artifact is a view of it.*

Status: proposed (for 20 January 2027)

## Goal

By the end of April the team trains a 1B Romanian model from scratch on its own pipeline and tokenizer,
evaluates it against existing models, and decides how to scale. This plan covers phases 4 and 5 of the
initiative ([strategy](../strategy.md)) and assumes the strategy is adopted on 20 January.

Six workstreams run in parallel and converge on one decision: the April gate. The timeline is drawn in
[diagrams.md](../diagrams.md#prototype-timeline).

## Workstreams and deliverables

Each workstream has one owner, to be named on 20 January, and ends April with a deliverable.

| Workstream | February | March | April deliverable |
|---|---|---|---|
| Data | Download sources, institutional PDFs first (docling with the diacritic check); extraction and language ID; cross-source deduplication with overlap measured | Line filter, quality filtering, decontamination once the evaluation sets exist, per-domain cap, personal-data scrubbing; frozen prototype mix | Documented pipeline that rebuilds the mix from public sources |
| Tokenizer | Train 64k, 96k and 128k candidates with special tokens reserved for chat, tools and reasoning; measure characters per token | Choose one on 150M results, confirmed at 500M; freeze it | Released tokenizer with a short technical note |
| Training | Set up the repository, configs and tracking; 150M runs (tied embeddings) on the bridge compute | 500M runs; launch the 1B run | 1B model trained to its token budget, with checkpoints and logs |
| Evaluation | Add Romanian tasks and a standard English suite to the harness; start writing fresh questions | Score the baselines; run evaluations on each checkpoint | Results table for our models and the baselines |
| Infrastructure | Confirm bridge GPUs; prepare the EuroHPC application with UTCN | Submit at the February or March cut-off, sized for 3B and 8B; run scaling tests | Compute plan for the 3B and 8B runs |
| Governance | Licence register; copyright policy draft | Data documentation for the frozen mix | Model card and training-data summary |

The data, tokenizer and evaluation work follows [ADR 0001](../adr/0001-data-pipeline.md),
[ADR 0002](../adr/0002-tokenizer.md) and [ADR 0003](../adr/0003-evaluation.md). Training runs on nanotron
([ADR 0004](../adr/0004-training-framework.md)), at the sizes in
[ADR 0005](../adr/0005-architecture-and-size-ladder.md).

## Experiments in order

Nine experiments, cheapest first, each answering one decision. H100-hours are rough estimates at 40%
utilisation, before reruns, except 150M runs: they are overhead-bound at about 12%, so each costs ~6 H100-hours
([Neurograf, Table 10](https://arxiv.org/abs/2610.13134) measured 12.4% at 160M and 42–52% from 560M to 6B).
The canonical figures are in
[cost-estimates.csv](../inventory/cost-estimates.csv) (`tools/costs.py`).

| # | Experiment | Approx. cost | Decision it informs | Runs with |
|---|---|---|---|---|
| 1 | Cross-source overlap: MinHash across FineWeb-2, FuLG, CulturaX, HPLT and institutional text | CPU only | How much unique Romanian text exists; how much the prototype can use | `data/pipeline.py`, then `data/overlap.py` (writes `overlap.md`) |
| 2 | Tokenizer sweep: 64k, 96k, 128k, each scored on characters per token, then on a 150M model with tied embeddings and the same non-embedding parameters, judged by bits per byte; the smallest vocabulary within noise of the best wins (ADR 0002) and is confirmed at 500M (experiment 5) — **done (30 Dec 2026: `bpe-96k-ro70` provisionally chosen, [bpb.md](../../reports/exp2/bpb.md))** | ~18 H100-hours (actual: ~30h across 5 runs / 2 seeds) | Vocabulary size for the 1B–8B models | `tokenizer/train.py`, `tokenizer/chars_per_token.py`, `train/run_exp2_arm.sh` |
| 3 | Data mix at 150M: Romanian share of 30%, 40% and 50%, judged on bits per byte per domain and the grammar probe — **done (31 Dec 2026: `50%` Ro wins all 3 Ro domains, `p_holm=0.0006`, [bpb.md](../../reports/exp3/bpb.md))** | ~18 H100-hours | Romanian share in the 1B mix | `configs/mix/prototype.yaml`, `data/mix.py`, `train/run_exp3_arm.sh` |
| 4 | Diacritics, arms at 150M: keep stripped text, drop it, restore 100%, or restore 85–90% (keeping 10–15% natural stripped web text) | ~18 H100-hours, plus restoration time | How to treat the nearly diacritic-free fifth of the corpus | `nearly_diacritic_free` flag from `DiacriticAnnotator` (`src/rai/steps.py`); `src/rai/restore.py` & `data/restore.py` (code & tests done; real-corpus benchmark & 150M arms pending — restore with a fast tagger since large LLMs like [Nadăș and Dioșan](https://doi.org/10.48550/arXiv.2511.13182) cost too much at tens of billions of tokens) |
| 5 | 500M confirmation of the best settings from 2–4 and 9 | 40–85 H100-hours | Final 1B configuration | `train/launch.py`, `src/rai/train_config.py` |
| 6 | 1B prototype run, 20B tokens | ~84 H100-hours, plus margin for restarts | The April result | `train/launch.py`, mix from `configs/mix/prototype.yaml` |
| 7 | Baselines scored in our harness: LLMic-3B, Neurograf models (at least 560M and 1.5B), one open multilingual model | ~150–300 H100-hours | Where the prototype stands | `eval/run.py` |
| 8 | Optional: Muon vs AdamW at 150M and 500M | ~35 H100-hours | Optimizer for the next stage | `train/launch.py` |
| 9 | Pre-500M recipe ablations at 150M: WSD decay floor (`0.0` vs `0.05×`), decay shape (`1-sqrt` vs `linear`), and excluding token embeddings from weight decay (`--exclude-embed-wd`), judged by `ro_bpb` with paired bootstrap ([architecture-benchmark.md](../architecture-benchmark.md)) | ~12–18 H100-hours | Final WSD + weight-decay recipe for 500M (`X5`) and 1B (`X6`), keeping Exp 2–4 defaults comparable | `train/launch.py --lr-decay-style 1-sqrt --min-decay-lr-ratio 0.0 --exclude-embed-wd` |

Experiment 2 compares vocabularies at an equal model body because at 150M the embeddings dominate the
model: Neurograf's untied 80k embeddings are about 77% of its 160M model
([Neurograf, Section 3.8](https://arxiv.org/abs/2610.13134)). The vocabulary is chosen for the target sizes,
not for 150M.

Experiment 4 has priority, and restoration tooling starts in February. Neurograf did no diacritic restoration
([Neurograf, Section 2.2](https://arxiv.org/abs/2610.13134)) and calls inconsistent diacritisation one of the
largest avoidable defects in Romanian web data ([Section 2.5.2](https://arxiv.org/abs/2610.13134)).

Every checkpoint from experiments 2–6 is scored with `eval/run.py`. Experiment 7 needs no cluster: each
baseline fits on one GPU, so scoring can start in February on rented GPUs or Colab
([notebooks/eval_baseline.ipynb](../../notebooks/eval_baseline.ipynb)). New contributors start with
[notebooks/smoke.ipynb](../../notebooks/smoke.ipynb), which runs the pipeline, tokenizer and tests without a local setup.

Neurograf's base models are published only as nanochat checkpoints (`model_<step>.pt`, `tokenizer.pkl`),
which the harness cannot load. `tools/convert_neurograf_model.py` turns one into a local Transformers
`NanoChatForCausalLM` directory: it loads with `torch.load(weights_only=True)` after checking the
pickle's globals, refuses any weight the Transformers class has no place for, uses Neurograf's
80k tokenizer with `<|bos|>` prepended as in nanochat training, and checks the logits against an
independent nanochat forward pass. The base cards' logit softcap of 15 is kept: without it, the 560M's
bits per byte on 100 held-out Wikipedia documents rise from 0.964 to 1.170, so the `null` in the
6B-Instruct `config.json` does not describe how the models were trained.
Converted, the 560M and 1.5B reach 0.774 and 0.704 bits per byte on 60 held-out web documents, close
to the 0.743 and 0.666 their cards report on Neurograf's own validation set. On held-out Wikipedia they
barely differ (0.964 and 0.959 on 100 documents), so Wikipedia bits per byte says little about Neurograf's
scaling; the gate's comparison rests on the native suite, not on it.

**Total: roughly 375–580 H100-hours of planned runs** (experiments 2–9: low 375, high 576, including Experiment 9's ~12–18h), inside the strategy's 500–1,000 estimate once
reruns are added. Hours count the body only (non-embedding parameters). With tied embeddings the output layer is
still computed, adding roughly 50–100% at 150M, 25–45% at 500M and 15–30% at 1B for 64k–128k
vocabularies (exact shapes in `src/rai/model_shapes.py` and total hours with the 96k LM head in the
`h100_hours_with_lm_head_96k` column of [cost-estimates.csv](../inventory/cost-estimates.csv)); with it, each 150M run is about 9–12 H100-hours and the planned
runs about 425–700. In rented H100s the planned runs come to about $1.5–2.3k at the typical on-demand price
of about $4 per GPU-hour; with reruns (500–1,000 hours) about $2–4k, or $1.3–2.5k at cheaper marketplace
rates of about $2.50.

## April validation and the gate

In April the team reports a fixed set of results, for our models and every baseline, from one harness
([ADR 0003](../adr/0003-evaluation.md)). Base models are scored after the final learning-rate decay, never at
mid-plateau checkpoints, and every comparison carries a 95% paired-bootstrap interval over items:

- bits per byte on held-out Romanian text;
- scores on GRILE, RoMath, WWTBM-Ro and the fresh question set, plus the English suite beside open models
  of similar size;
- diacritic accuracy on generated text;
- characters per token of our tokenizer against the baselines';
- unique Romanian tokens available, by quality tier (from experiment 1);
- compute used, and the compute secured for the next stage.

The team then chooses one of three directions by rules agreed in January. The binding thresholds are in
[ADR 0006](../adr/0006-prototype-mix-and-april-gate.md). In one line: **A, scale from scratch** (3B, then
about 8B) if, on the native suite, the lower bound of the 95% paired interval of the 1B minus Neurograf
(560M and 1.5B, interpolated to our size) is above −3 points, our tokenizer needs at least 20% fewer tokens than
each of Llama 3, Gemma 3 and EuroLLM-9B on curated Romanian, enough quality Romanian tokens exist and an
allocation covers the run;
**B, adapt a larger open model** with our data if data or compute fall short; **C, both** if A holds and
there are people for two lines of work.

## After April: scaling beyond 1B

If the gate chooses A or C, the model grows in two steps, each earned by the one before. The reasoning is
in [strategy.md](../strategy.md); the figures are in [cost-estimates.csv](../inventory/cost-estimates.csv).

| Step | When | Training tokens | Estimated H100-hours | Go ahead only if |
|---|---|---|---|---|
| 3B | around May–June 2027 | 60B–300B | ~760–3,800 | the April gate passes |
| About 8B | second half of 2027 | 160B–1T | ~5,400–34,000 | a scaling curve from 150M, 500M, 1B and 3B predicts beating the 8B continued-pretraining yardstick (base against base: bits per byte and native suite) |

The prototype hands over the scaling curve from its three runs, fitted on cooldown branches (a short decay
from a stable-phase checkpoint at several compute budgets per size, inside the margin for restarts;
[ADR 0004](../adr/0004-training-framework.md)), the µP settings, the frozen tokenizer and
the count of unique Romanian tokens from experiment 1.

- **Data, not compute, limits the 8B step.** If about 100B unique Romanian tokens remain, the 1T-token
  plan repeats them about 4 times, roughly the useful limit.
- **Cost.** In rented GPUs the 3B step is about $3–15k at typical prices; the 8B step about $22–136k, and
  up to about $270k at big-cluster rates. That is why 8B depends on a EuroHPC allocation, not cash.
- **Yardstick.** The 8B decision needs an open ~8B model adapted with our data by continued pretraining,
  scored in the same harness, as a base model **and after instruction tuning**: in
  [„Vorbești Românește?”](https://doi.org/10.18653/v1/2024.findings-emnlp.681), continued pretraining
  on less data hurt the base model slightly but tuned better. The 8B decision compares base models;
  instruct scores are reported alongside. It is not in this plan's experiments, so it is trained after
  April and before the 8B run is approved. The `U3` CPT yardstick is estimated at ~3,400 H100-hours
  (~100B tokens on an open ~8B base).
- **Releases.** Each size ships as a base model, then an instruct version, later a reasoning version. The
  3B aims to be a Romanian assistant; the 8B adds tools and coding; computer use waits for year 2.
  Collecting Romanian post-training data starts in February, though it is not one of these experiments
  (see [strategy.md](../strategy.md)).

## Assumptions and dependencies

The plan holds only if bridge compute and owners are in place by early February.

| Assumption | Confirm by | If it fails |
|---|---|---|
| Bridge GPUs for February (partner GPUs, EuroHPC Benchmark access or cloud credits) | 31 January | Start with 150M only; move the 1B run to when compute arrives |
| One owner for each of the six workstreams | 20 January | Merge workstreams and drop experiment 8 |
| UTCN applies to EuroHPC AI for Science at a February or March 2027 cut-off, sized for the post-April runs | Cut-off dates still to be checked | April results still stand; the scaling decision waits for an allocation |
| Strategy adopted, with any changes, on 20 January | 20 January | Re-plan February at the next weekly meeting |
| Public datasets download and process without licence problems | End of February | Drop the affected source and record why |
| Native benchmark sets can be used for evaluation | End of February | Rely more on the fresh question set |

Compute and funding options are listed in [docs/inventory](../inventory/README.md).

---

*Produced by pax@paxdynamics.com, independent researcher.*
