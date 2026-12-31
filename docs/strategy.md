# Romanian LLM: strategy proposal for the prototype phase

*Ported from [Strategy proposal](https://claude.ai/artifact/L6WwfS6n7CrJYr2j6geP1K) on 27 December 2026. This file is the source of truth; the artifact is a view of it.*

Status: proposed (for 20 January 2027)

## Objective and April success criteria

By April 2027, the team shows it can build a Romanian language model from scratch: its own data
pipeline, tokenizer, training run and evaluation, all reproducible from [this repository](../README.md).
The prototype does not need to beat existing models. It needs to prove capability and give a credible
path to scale.

Proposed success criteria, agreed now so that April's result is not a matter of opinion (thresholds
are proposals for the team to adjust; the April gate in
[ADR 0006](adr/0006-prototype-mix-and-april-gate.md) holds the current values):

1. **Reproducible data pipeline.** One documented command rebuilds the training mix from public
   sources, with each source's licence recorded.
2. **Own tokenizer.** Keeps case and every Romanian diacritic, and needs at least 20% fewer tokens than
   each baseline tokenizer (Llama 3, Gemma 3 and EuroLLM-9B's) on curated Romanian text: held-out
   Wikipedia, legal text and books.
3. **Own model.** At least one 500M–1B model trained from scratch to its planned token budget, with no
   unrecovered loss divergence.
4. **Native evaluation.** Results on Romanian benchmarks (GRILE, RoMath, WWTBM-Ro) and held-out bits
   per byte, all models scored in one harness with one scoring rule.
5. **Correct Romanian.** Diacritic accuracy measured on a sample of generated text.
6. **Honest comparison.** Results reported next to existing Romanian and open multilingual models,
   with the gap stated plainly.
7. **Scaling recommendation.** A written proposal for the next stage, based on these results.

## Where Romania stands

Romania already has two models trained from scratch, a large open corpus and native benchmarks. What
is missing is a cased, diacritic-correct, permissively licensed model with a documented, reproducible
pipeline.

| Project | Team | What it is | Licence | What it means for us |
| --- | --- | --- | --- | --- |
| [LLMic](https://arxiv.org/abs/2501.07721) | Politehnica Bucharest | 3B model from scratch, 1T tokens (300B Romanian, 700B English) | Apache 2.0 | Proves from-scratch is feasible; uncased and without diacritics, so it cannot write correct Romanian |
| [Neurograf v1](https://arxiv.org/abs/2610.13134) | ELI-NP / IFIN-HH | Five models, 160M–6B, from scratch on 131B tokens; 80k Romanian tokenizer; 6B Instruct and Translate fine-tunes | Base models Apache 2.0; 6B-Instruct "other" (text not given); 6B-Translate and the instruct SFT data not stated | Closest template for our prototype; 2,048-token context, research quality |
| [OpenLLM-Ro](https://huggingface.co/OpenLLM-Ro) | Academic consortium | Llama, Mistral and Gemma models adapted to Romanian | Chat models CC-BY-NC-4.0; base under the Llama 2 licence | No commercial use; useful baselines; its SFT data is translated, so for comparison only |
| [FuLG](https://huggingface.co/datasets/faur-ai/fulg) | Politehnica Bucharest | About 150B-token Romanian corpus from 95 Common Crawl snapshots | ODC-BY | Main web data source |
| [GRILE](https://doi.org/10.26615/978-954-452-098-4-039) | University of Bucharest | 1,151 grammar questions from Romanian national exams | Open | Native grammar benchmark |
| [GMTW-Ro](https://doi.org/10.3389/frai.2026.1831918) | Politehnica Timișoara | Grounded Romanian tasks scored by code, not by an LLM judge | Open | Catches instruction-following regressions |

None of these groups has been contacted about this initiative. Partner status is tracked in
[inventory/partners.csv](inventory/partners.csv).

## What shapes the strategy

The main constraint is the quality of Romanian text, not compute or raw volume.

- **Diacritics are the biggest data problem.** In Neurograf's corpus, 20.8% of text mass has almost no
  diacritics; the HPLT and FineWeb Romanian sources are at 27.3% and 22.1%
  ([Neurograf, Sections 2.5, 2.7](https://arxiv.org/abs/2610.13134)).
- **Oversampling good sources barely helps.** Repeating Wikipedia ten times and institutional text
  three times moved the share of degraded text only from 20.77% to 20.56%. Cleaning the web majority is
  the stronger lever (same paper, Section 2.8).
- **Raw volume is uncertain but sufficient for a prototype.** The four main web sources hold about
  345B Romanian tokens before cross-source deduplication (FuLG at its paper's 156B; FineWeb-2's 35.0B
  words at 1.417 tokens per word). Their overlap has never been measured; at
  30–80% overlap, 242B–69B tokens would remain (our calculation).
- **The case for from-scratch Romanian models still needs a fair test.** Neurograf-6B beats
  RoLlama2-7B by 69.89% to 53.05% on Romanian-context questions, but only by 68.30% to 64.90% on the
  whole 1,000-question set, and under different protocols
  ([Neurograf, Table 13](https://arxiv.org/abs/2610.13134)). Our April evaluation must compare models
  in one harness.
- **Adapted models can lose instruction-following.** On GMTW-Ro, Llama-3.1-8B-Instruct scores 85.9%
  but its Romanian DPO version 65.8% ([GMTW-Ro, Table 6](https://doi.org/10.3389/frai.2026.1831918)).
  Every release needs a regression check.
- **Extending a foreign tokenizer is not a shortcut.** In an Estonian study, extended tokenizers gave
  no downstream gain at 1B and small losses at 3B
  ([Purason et al., Table 5](https://arxiv.org/abs/2512.03989)). A from-scratch model with its own
  tokenizer avoids the problem.
- **Compute is not the bottleneck for a prototype.** A 1B model on 20B tokens needs roughly 84
  H100-hours (see [Cost estimates](#cost-estimates)).

## Proposed architecture and model sizes

Use a standard dense decoder-only transformer and grow it in three steps, 150M to 500M to 1B, each
trained on about 20 tokens per parameter. Spend the research effort on data and evaluation, not on a
new architecture. Recorded in [ADR 0005](adr/0005-architecture-and-size-ladder.md).

| Choice | Proposal | Why |
| --- | --- | --- |
| Model type | Dense decoder-only, Llama-style | The settled default; tooling and know-how transfer directly |
| Attention | Grouped-query attention, 8 KV heads at 1B | Smaller memory cache when serving; Neurograf's full attention is costly to serve |
| Positions | RoPE, extended later with YaRN | Standard, and allows longer context later |
| Layers | RMSNorm pre-norm, QK-norm, SwiGLU | Stable training, current practice |
| Context | 4k tokens in the prototype, 8k or more at scale | Neurograf calls its 2,048-token context too short for legal documents |
| Embeddings | Tied input and output embeddings at 150M, 500M, 1B and 3B; untied at 8B ([ADR 0005](adr/0005-architecture-and-size-ladder.md)) | Saves parameters where the vocabulary is a large share of the model; 8B has enough body parameters to decouple |

| Step | Parameters | Training tokens | Purpose | Approx. H100-hours |
| --- | --- | --- | --- | --- |
| 1 | 150M | 3B | Test the pipeline, tokenizer and data mixes cheaply | ~6 |
| 2 | 500M | 10B | Confirm the best mix and settings | ~21 |
| 3 | 1B | 20B | The April prototype | ~84 |

Parameter counts are non-embedding parameters. Hours are estimates: 6 × parameters × tokens, at 40%
utilisation of an H100's 989 TFLOPS. The 150M runs are assumed at 12%: a model that small cannot keep
an H100 busy, and Neurograf measured 12.4% at 160M against 42–52% from 560M to 6B
([Neurograf, Table 10](https://arxiv.org/abs/2610.13134)). Repeated runs, sweeps and evaluation add to
them (see [Compute and access](#compute-and-access)).

## Tokenizer

Train our own byte-level BPE tokenizer that keeps case and every diacritic. The tokenizer is part of
what makes the model ours, and getting Romanian right here is cheap. Recorded in
[ADR 0002](adr/0002-tokenizer.md).

- **Algorithm and library:** byte-level BPE with Hugging Face `tokenizers`, so no character is ever
  unknown.
- **Vocabulary:** compare 64k, 96k and 128k on 150M models with the same model body (equal
  non-embedding parameters), by bits per byte, which does not depend on the tokenizer, and by
  characters per token; then confirm the result at 500M (prototype experiment 5). At 150M the
  embeddings dominate the model: Neurograf's untied 80k embeddings are about 77% of its 160M model
  ([Neurograf, Section 3.8](https://arxiv.org/abs/2610.13134)). The vocabulary is chosen for the
  target sizes, 1B–8B, not for 150M. Neurograf's 80k tokenizer reached 4.33 characters per token on its
  Romanian sample, against 3.22 for Llama 3's (same paper, Table 1).
- **Training sample:** about 45–50% Romanian by characters, the rest English educational text, code
  and maths (`configs/mix/prototype.yaml`). Romanian needs more vocabulary than English: 1.61 times as
  many merges at the 100-occurrence level, and about 1.8 times in the low-frequency tail (same paper,
  Table 7); it matches English in characters per token only near a 570k vocabulary (Section 3.3).
  Done in `T0` ([spec 001](../specs/001-tokenizer-candidates/spec.md)): a script and language filter on the sample, since Cyrillic, German, Hungarian and other
  non-Romanian text in FineWeb's Romanian data inflates the vocabulary tail above about 200k
  (Section 3.10).
- **Normalisation:** Unicode NFC; convert cedilla ş/ţ to comma-below ș/ț; split numbers into single
  digits. Reserve special tokens for chat roles, tool calls and reasoning markers before the tokenizer
  is frozen.
- **Never strip diacritics or case.** LLMic did, which means it cannot produce correct Romanian
  spelling ([LLMic, Section 3](https://arxiv.org/abs/2501.07721)).
- **How we judge it:** at least 20% fewer tokens than each of Llama 3, Gemma 3 and EuroLLM-9B's
  tokenizers on the curated set (held-out Wikipedia, legal text and books), measured with
  `tokenizer/chars_per_token.py`; web text is reported separately and not gated. Neurograf's 80k
  tokenizer is a reference, not a target: it needs only about 18% fewer tokens than the original Gemma tokenizer on lightly
  curated text (4.33 against 3.56 characters per token) and about 28% on heavily curated text (4.42
  against 3.17) (Table 1); Gemma 3's is measured, not inferred. In our gate, with runs of spaces
  collapsed (it spends a token per space, which inflates its count on tabular legal text), our 96k and
  128k candidates are within 2% of it on the curated set and the 64k ones 4–6% behind
  ([reports/tokenizer/gate.md](../reports/tokenizer/gate.md)); our lead is on English, not Romanian. An English vocabulary loses most on legal text and
  books (Section 3.7).
  Then bits per byte of 150M models trained with each candidate, as above.

## Data

Merge the four open Romanian web corpora with institutional text, deduplicate across sources first,
then filter for quality and diacritics. The 20B-token prototype needs only about 8B Romanian tokens,
so it can draw on the cleanest tier. Recorded in [ADR 0001](adr/0001-data-pipeline.md); the full
source list with licences is [inventory/data-sources.csv](inventory/data-sources.csv).

| Source | Size | Licence | Status |
| --- | --- | --- | --- |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), Romanian | 35.0B words, 58.3M documents | ODC-By | Verified |
| [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX), Romanian | 39.6B tokens, 40.3M documents | mC4 and OSCAR terms | Verified |
| [FuLG](https://huggingface.co/datasets/faur-ai/fulg) (`faur-ai/fulg`) | About 150B tokens, 98.9M documents | ODC-BY | Verified |
| HPLT, Romanian | About 100B tokens | To check | Open item |
| Institutional: legislation, court decisions, parliamentary transcripts, Romanian Wikipedia | To measure | To check source by source | Open item |

Proposed pipeline, built with [datatrove](https://github.com/huggingface/datatrove), the library behind
FineWeb-2:

1. Extract text: trafilatura for web pages; docling for PDFs, with a check that diacritics survived.
   Institutional PDFs come first: they are the large institutional source.
2. Identify language with GlotLID, with thresholds tuned for Romanian.
3. Deduplicate with MinHash across all sources before any filtering, and record the overlap;
   paragraph-level deduplication is implemented (`D2`, [RoBaseLM](https://doi.org/10.3390/ai7020061)).
4. Drop debris lines (fragments, digit tables, URL lines, navigation and cookie lines), then apply
   FineWeb-2's heuristic filters with thresholds calibrated on Romanian; record diacritic rate as a
   signal rather than a hard cut.
5. Score quality with a classifier ([FineWeb2-Edu-Ro](https://doi.org/10.18653/v1/2026.loreslm-1.13), reused or re-annotated with an Apache-2.0 model), keeping a
   lightly filtered slice for everyday Romanian, and rebalance topics: science, maths and technology
   are scarce in the Romanian web.
6. Remove documents that share 13-word sequences with the evaluation sets.
7. Remove personal data, especially CNPs (personal numeric codes) in court and administrative text.
8. Cap each domain at 1% of all filtered text, so a few large sites do not dominate; curated
   institutional sources can be exempted (`domain_cap.exempt_sources`).

Proposed prototype mix: about 40% Romanian, the rest English educational text, code and maths, so the
model is multilingual from the start. The shares are in `configs/mix/prototype.yaml` and
[ADR 0006](adr/0006-prototype-mix-and-april-gate.md).

## Training method and infrastructure

Use proven open-source tools and a conservative recipe for the prototype, and pick the large-scale
framework once we know which hardware we get.

- **Prototype framework:** nanotron for models up to 1B on a few GPUs
  ([ADR 0004](adr/0004-training-framework.md)). nanochat was the alternative considered; Neurograf
  trained models up to 6B with a modified nanochat.
- **Framework at scale:** Megatron Core on NVIDIA systems; TorchTitan on AMD, where FP8 training is now
  upstream for MI300-class GPUs
  ([PyTorch blog](https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/)).
- **Optimizer:** AdamW as the baseline. Muon is an optional experiment on NVIDIA hardware, adopted only
  if it clearly wins at 500M–1B.
- **Schedule:** warmup-stable-decay, so we can branch from checkpoints and finish each run on the
  highest-quality data. Neurograf used it for about one million logged steps across its family without
  a divergence, decaying to a learning-rate multiplier of 0.05
  ([Neurograf, Sections 4.2 and 4.4](https://arxiv.org/abs/2610.13134)).
- **Precision:** bf16; FP8 only once runs are stable.
- **Reproducibility:** every run's config, seed, data version and code commit stored in this
  repository; experiment tracking in Weights & Biases or a self-hosted MLflow.

The repository layout is described in the [README](../README.md).

## Evaluation and baselines

Build the evaluation suite in February, in parallel with the tokenizer, and score every model, ours and
the baselines, in the same harness with the same scoring rule. Recorded in
[ADR 0003](adr/0003-evaluation.md), which holds the current task list.

| Layer | What it measures | Sets |
| --- | --- | --- |
| Language modelling | How well the model predicts held-out Romanian | Bits per byte per domain: held-out web, Wikipedia and legal text |
| Native knowledge and grammar | Romanian written from the start, not translated | GRILE, RoMath (Baccalaureate), WWTBM-Ro (Global, Romanian-context and per topic) |
| Grammar probe | Whether a small model prefers grammatical Romanian | 100 Romanian grammar minimal pairs |
| Comparability | Results others already report | OpenLLM-Ro translated suite |
| Correct Romanian | Spelling and diacritics in generated text | Diacritic accuracy on a sample of outputs |
| Fresh items | Questions no crawl can contain | About 200 new questions written after the data freeze |

**Scoring rules:**

- Every model comparison uses a paired bootstrap over items, with 95% intervals.
- Base models are scored after the final learning-rate decay (end of run or a cooldown branch), never
  at mid-plateau checkpoints: tens to over 100 WWTBM answers flip between adjacent checkpoints
  ([Neurograf, Section 5.6](https://arxiv.org/abs/2610.13134)).
- Multiple-choice tasks compared across tokenizers use the answer's summed log-likelihood divided by
  its UTF-8 bytes, not per-token normalisation (Section 5.7).
- 150M runs are judged on bits per byte per domain and the grammar probe, not knowledge benchmarks:
  Neurograf's 160M model stays near 36% on WWTBM, where chance is 25% (Section 5.3). Grammar preference
  appears early and saturates around 1–3B (Section 5.2).

**Baselines:** LLMic-3B; Neurograf models of matching size, with 560M and 1.5B scored in our harness as
the April gate's reference; one open multilingual model (EuroLLM-9B, Apertus-8B or Qwen3-8B). Optional in the prototype, but required before the 8B decision: one open ~8B
model adapted to Romanian by continued pretraining. It shows what the same data buys a model that is
not ours, and it is the yardstick our own 8B must beat. It is scored as a base model and after instruction
tuning: in [„Vorbești Românește?”](https://doi.org/10.18653/v1/2024.findings-emnlp.681), continued pretraining on less data hurt the base model slightly but tuned better.

**Contamination:** public exam questions are widely mirrored online, so assume they are in the training
crawl. Training documents that share a 13-word sequence with an evaluation item, or contain a shorter
item whole, are removed ([ADR 0001](adr/0001-data-pipeline.md)); fresh items still get the most weight.

Tool: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), with Romanian tasks
added to it. GMTW-Ro is added for instruction-tuned versions, as a regression check. A standard English
suite (MMLU-Pro, GSM8K, HumanEval, plus HellaSwag and ARC-Challenge for base models and IFEval for
instruct versions; [ADR 0003](adr/0003-evaluation.md)) is added so our models can be compared with open models of
the same size.

## Compute and access

The whole prototype phase needs roughly 500–1,000 H100-hours. That is small, but it has to be
available in February, and the main free route opens later. Compute sources are tracked in
[inventory/compute.csv](inventory/compute.csv) and funding in [inventory/funding.csv](inventory/funding.csv).

The estimate assumes about ten 150M runs (tokenizer and mix tests), four 500M runs, one or two 1B
runs, and evaluating the baselines. At $2.50–4 per H100-hour on the cloud, it would cost about
$1,300–4,000 (see [Cost estimates](#cost-estimates)). The experiments alone come to 360–560 H100-hours
([plan/prototype-2027.md](plan/prototype-2027.md)).

| Route | Who it is for | Size and duration | Fit for us |
| --- | --- | --- | --- |
| [EuroHPC AI for Science](https://eurohpc-ju.europa.eu/eurohpc-ju-call-proposals-ai-science-and-collaborative-eu-projects_en) | Academia, public sector, EU-funded projects | 6-month allocations; access within a month of each cut-off | Main route for scaling; UTCN as applicant. Per-system limits and the 2027 cut-off dates are open items |
| [EuroHPC Benchmark access](https://eurohpc-ju.europa.eu/eurohpc-ju-call-proposals-benchmark-access_en) | Teams preparing a larger application | Limited node-hours, up to 3 months | Bridge for February–March and scaling tests |
| [AI Factories Fast Lane](https://eurohpc-ju.europa.eu/fast-lane-access-ai-factories_en) | Mainly industry; academia is directed to AI for Science | Up to 50,000 GPU-hours, up to 3 months | Only through an industry partner |
| University or partner GPUs | Team members | Whatever exists | Best bridge if available; to collect in the resource inventory |
| Cloud credits | Anyone | Paid or sponsored | Fallback; covers the prototype for a few thousand dollars |

**Timing risk:** AI for Science allocations start about a month after each cut-off, so even a
late-January application gives GPUs around March at best. February and March therefore need a bridge,
and the application itself should be sized for the post-April 3B and 8B runs.

## Scaling beyond 1B

Scale in two steps, 1B to 3B and then to about 8B, and only after the April gate says yes. Each step
must be justified by the one before it.

**When.** The 3B run comes around May–June 2027, as the first test of whether the recipe holds as the
model grows. The 8B run comes in the second half of 2027, and only if the 3B results predict that our
own 8B would beat the 8B continued-pretraining yardstick. The EuroHPC application started in January
should therefore ask for an allocation that starts after April, sized for the 8B run.

**Why.** A 1B model proves the tokenizer and data work, but it is weak at knowledge and reasoning.
Useful work, such as answering questions over Romanian law or helping public administration, needs
roughly 7–8B parameters or more. A full-size model trained from scratch is also the last step of the
sovereignty ladder. Comparing it with an adapted 8B settles the from-scratch question on evidence.

**How.**

1. **Predict before spending.** Fit a scaling curve from the 150M, 500M and 1B runs to predict the loss
   at 3B and 8B. Fit it on cooldown branches: at several compute budgets per size, branch a short decay
   (about 10–20% of the steps so far) from a stable-phase checkpoint and measure the decayed model.
   Neurograf's iso-FLOP analysis used undecayed plateau checkpoints and says the resulting bias is
   unquantified ([Neurograf, Section 4.6](https://arxiv.org/abs/2610.13134)). The branches fit in the
   20–50% margin for restarts and evaluation. If the prediction does not beat the baseline, the run is
   not launched.
2. **Carry settings over with µP.** Learning rates and other settings tuned on small models transfer to
   large ones, so 8B is not re-tuned. Megatron Core has µP since version 0.17.0.
3. **Switch to the full-scale framework.** Megatron Core on NVIDIA machines, TorchTitan on AMD ones;
   the allocated machine decides. Beyond 3B, the model is also split across GPUs (tensor and pipeline
   parallelism).
4. **Grow the data.** Data, not compute, is the bottleneck (table below). Add licensed books, press
   archives and institutional text through partners. Keep English educational text, code and maths in
   the mix, and consider high-quality synthetic or translated Romanian text.
5. **Train in stages.** Main training, then a final stretch on the cleanest data at a falling learning
   rate (annealing), then a longer context. Save checkpoints often and test each one with the same
   harness.
6. **Make it usable.** A base model only continues text. Instruction and preference tuning on Romanian
   data turns it into an assistant. This is a separate workstream, with data still to build.

| Model | Training tokens | Romanian tokens at 40% | Estimated H100-hours |
| --- | --- | --- | --- |
| 3B | 60B (minimum sensible) | 24B | ~760 |
| 3B | 300B (trained longer) | 120B | ~3,800 |
| 8B | 160B (minimum sensible) | 64B | ~5,400 |
| 8B | 375B (1.8 × 10²² FLOP, the same compute as a 3B model on 1T tokens, as LLMic used) | 150B | ~12,600 |
| 8B | 1T (closer to modern practice) | 400B | ~34,000 |

Hours are estimates with the same formula as above (6 × parameters × tokens, at 40% of an H100's
peak). Real runs need 20–50% more for restarts and evaluation. How much Romanian text is left after
removing copies is not yet known. If it is about 100B tokens, the 375B-token plan repeats it about 1.5
times, which is fine. The 1T-token plan repeats it about 4 times, roughly the limit before repeats stop
helping.

The April gate's threshold of 30B quality Romanian tokens
([ADR 0006](adr/0006-prototype-mix-and-april-gate.md)) is enough for 3B: the 300B-token run needs
120B Romanian tokens, four passes over 30B. The 8B step needs more: about 40B unique quality Romanian
tokens for the 375B-token plan and about 100B for the 1T-token plan, at no more than four passes.

Every row stays below 10²³ FLOP, the level at which the EU AI Act presumes a model is general-purpose.
An 8B model on 1T tokens is about 4.8 × 10²² FLOP. This is our reading of the rules, not legal advice.

## Cost estimates

The prototype phase costs about $2–4k in rented GPUs at typical prices, while an 8B model trained on
375B–1T tokens costs about $50k–136k at typical prices, and up to about $270k on big clusters. So the
8B step should run on a EuroHPC allocation, not cash.

The full table, every size at every rate, is [inventory/cost-estimates.csv](inventory/cost-estimates.csv),
generated by `tools/costs.py` (H100-hours = 6 × parameters × tokens / (0.40 × 989 × 10¹² FLOP/s) /
3600, with 0.12 in place of 0.40 for the 150M runs). In short: the 1B prototype run is ~84 H100-hours (~$340 at $4), the whole prototype phase
500–1,000 H100-hours, a 3B run ~760–3,800 and an 8B run ~5,400–34,000.

Each size is priced at three H100 rental rates:

- **$2.50 per GPU-hour, cheap:** marketplace listings and reserved capacity start lower, at $1.71 on
  Vast.ai ([Hackceleration](https://hackceleration.com/labs/pricing-index/gpu-cloud-pricing)).
- **$4, typical:** the median on-demand price across 52 providers was $3.83 on 23 December 2026, up
  about 26% in a year ([GetDeploying](https://getdeploying.com/gpus/nvidia-h100)).
- **$8, big cluster:** CoreWeave's 8-GPU H100 node works out to $8.07 per GPU
  ([ValueAdd VC](https://valueaddvc.com/blog/best-gpu-cloud-providers-2026-coreweave-lambda-nebius-together)).

H100-hours are before 20–50% more for restarts and evaluation. Prices are on-demand list rates in US
dollars and change monthly.

- **Prototype:** fits the $1–3k February bridge at the lower prices, if baseline scoring is covered
  too.
- **3B:** the minimum run could be paid from cash or sponsored credits. The longer one belongs on
  EuroHPC Benchmark or Development access.
- **8B:** needs 64–128 GPUs with fast interconnect, so the cluster rate applies. On 64 GPUs the
  375B-token run takes about 8 days; on 128 GPUs the 1T-token run takes about 11. A EuroHPC allocation
  gives this at no cash cost.
- **Buying:** a complete H100 server costs about $35,700 per GPU, about $300k for eight. That is more
  than renting the largest run in the table.

Compute is not the largest cost. Researchers' time outweighs all the prototype's GPUs. Smaller costs
are CPU time for deduplication, several terabytes of storage, Romanian instruction data for tuning, and
serving. An 8B model runs on one GPU.

## Capabilities and post-training

Each model is first a base (foundation) model; capabilities such as chat, tool use, coding and
reasoning are added in later training stages. The aim is the best open model at each size for
Romanian, competitive on the rest. Matching Gemma or Mistral on English, coding and agents is not
realistic at our data and compute.

**How comparable models are built**

- **Long pretraining.** SmolLM3, a 3B model, trained on 11.2T tokens in three stages with shifting
  shares of web, maths and code, on 384 H100s for 24 days ([SmolLM3 blog](https://huggingface.co/blog/smollm3)).
  That is about 221,000 H100-hours; our longest 3B run is 300B tokens, about 1/40 of its data.
- **Distillation.** Every Ministral 3 model descends from Mistral Small 3.1 by pruning and
  distillation, and each size ships as base, instruct and reasoning variants
  ([Ministral 3 report](https://arxiv.org/abs/2601.08584)). We have no large Romanian teacher of our
  own.
- **Mid-training.** A short phase between pretraining and fine-tuning adds long context and general
  reasoning before tool calling, maths and coding are taught in post-training (SmolLM3). Each
  capability needs its own data.

**Training stages**

1. **Pretraining:** keep code and maths in the non-Romanian share from the start; give later stages
   more weight on code, maths and the cleanest Romanian, then anneal.
2. **Mid-training:** extend the context; add reasoning traces.
3. **Supervised fine-tuning:** Romanian instructions, multi-turn chat, function calling and RAG over
   Romanian documents.
4. **Preference tuning:** DPO, with a regression check on GMTW-Ro.
5. **Reinforcement learning with checkable rewards:** maths answers, code unit tests, tool calls that
   run, Romanian grammar and diacritic checks. This yields the reasoning variant.

**What each size can realistically do**

| Size | Realistic capabilities | Not a goal |
| --- | --- | --- |
| 1B | Base-model results; a simple chat version to prove the post-training pipeline | Product use |
| 3B | Romanian assistant: instructions, basic function calling, RAG, simple code | Matching SmolLM3 or Ministral 3 on English, maths and code |
| About 8B | Coding help, multi-step tool use, a reasoning variant; domain adapters for law, medicine and public administration | Frontier agentic scores |
| Year 2 | Computer use, by adding a vision encoder to the 8B or adapting an open computer-use model | — |

Computer-use models work from screenshots, so they need vision and specialised trajectory data.
Fara-7B predicts mouse and keyboard actions from screenshots and was trained on verified web-task
trajectories costing about $1 each ([Fara-7B](https://arxiv.org/abs/2511.19663)); Mage-VL-Cowork
reaches 66.0% on OSWorld-Verified at 4B ([model card](https://huggingface.co/microsoft/mage-vl-cowork)).

**Benchmarks to report beside the Romanian suite**

| Capability | Benchmarks | Reference: Gemma 4 E4B instruct |
| --- | --- | --- |
| Knowledge and reasoning | MMLU-Pro, GPQA Diamond | 69.4% and 58.6% |
| Maths | GSM8K, MATH, AIME | 42.5% on AIME 2026 without tools |
| Coding | HumanEval and MBPP for base models; LiveCodeBench | 52.0% on LiveCodeBench v6 |
| Agents and tools | τ²-bench, BFCL, Terminal-Bench | 42.2% on τ²-bench |
| Instruction following | IFEval, IFBench | 44.2 on IFBench (thinking) |
| Computer use (year 2) | OSWorld-Verified, WebVoyager | — |

Sources for the Gemma 4 figures: the [Gemma 4 model card](https://huggingface.co/google/gemma-4-E2B)
and [DataLearner](https://www.datalearner.com/en/ai-models/pretrained-models/google-gemma-4-e4b/analysis).
Romanian versions of the agent and tool tasks do not exist yet and would have to be built.

**Decisions this adds now**

- **Reserve special tokens in the tokenizer (done in `T0`, `src/rai/tokenization.py`)** for chat roles, tool calls and reasoning markers, before
  it is frozen in March ([ADR 0002](adr/0002-tokenizer.md)).
- **Add a standard English suite to the harness (done in `E0`, `eval/suites.yaml`)**, so our models are compared with SmolLM3, Gemma 4 and
  Ministral 3 at the same size ([ADR 0003](adr/0003-evaluation.md)).
- **Plan Romanian post-training data from February:** synthetic data generated natively in Romanian
  by teachers whose licences allow it (Neurograf used Apache-2.0 GPT-OSS-120B for 178,502 examples,
  [Section 6.1](https://arxiv.org/abs/2610.13134)), not translated from English: OpenLLM-Ro translated
  about 2.7M examples and reports lost nuance, and cultural knowledge comes mainly from pretraining
  ([„Vorbești Românește?”](https://doi.org/10.18653/v1/2024.findings-emnlp.681)). Open sets are used
  only if written natively or reviewed by native speakers, once their licences are checked;
  OpenLLM-Ro's translated sets serve comparison and evaluation, not training.
- **Release per size** as base and instruct, later a reasoning variant, with domain adapters on the
  instruct model.

## Governance and legal

Adopt open licences and basic compliance practices from day one: they cost little now and are hard to
add later.

- **Licences:** Apache 2.0 for code, tokenizer and weights; every dataset documented with its source and
  licence.
- **EU AI Act:** a 1B model on 20B tokens uses about 1.2 × 10²⁰ FLOP, far below the 10²³ FLOP level the
  Commission's guidelines use as the indicative mark of a general-purpose model
  ([Commission FAQ](https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-gpai-providers)).
  Even so, keep a copyright policy that respects text-and-data-mining opt-outs and a training-data
  summary. Open-source providers are not exempt from either
  ([Article 53](https://artificialintelligenceact.eu/article/53/)).
- **Personal data:** court decisions and administrative documents can contain names and CNPs. Scrub
  them before training and test the model for memorised personal data.
- **Synthetic data:** generate it only with models whose licences allow training other models.
  DeepSeek-R1 (MIT) explicitly allows distillation
  ([licence](https://github.com/deepseek-ai/DeepSeek-R1)), and Gemma 4 is Apache 2.0. Avoid outputs of
  Gemma 3 and earlier, whose terms treat models trained on them as derivatives
  ([Gemma Terms](https://ai.google.dev/gemma/terms)), and of Llama models.
- **Open items for legal advice:** Romanian text-and-data-mining rules, reuse terms for court-decision
  portals, and whether the AI Act's provider duties apply to the prototype at all.

## Risks

The two most likely ways to miss April are no GPUs in February and too few people with time for the
data and evaluation work.

| Risk | Early sign | Mitigation |
| --- | --- | --- |
| No compute in February–March | No GPU source confirmed by 31 January | Benchmark access, partner GPUs or a small cloud budget; start at 150M |
| Limited volunteer time | Work packages without an owner after 20 January | Fewer, smaller deliverables; one owner per work package |
| Poor Romanian data quality | Diacritic-free share stays high after filtering | Diacritic-aware filtering; train on the cleanest tier first |
| Benchmark contamination | Much better scores on old exam items than on fresh ones | Fresh questions written after the data freeze; overlap checks |
| Overclaiming in April | Results shown without baselines | Fixed success criteria; same harness for every model |
| Licence problems | Training data or synthetic data of unclear origin | Licence register; approved list of generator models |
| Scope creep | Applications in five sectors at once | One or two flagship pilots after the prototype |

## Decisions for the team on 20 January

Nine decisions would let February start on time. Each has a proposed answer above and is held in the
record linked; tick each one once the team agrees or changes it.

- [ ] **April goal and success criteria:** the seven criteria in
  [Objective and April success criteria](#objective-and-april-success-criteria); the gate is in
  [ADR 0006](adr/0006-prototype-mix-and-april-gate.md).
- [ ] **Architecture and size ladder:** dense Llama-style transformer; 150M, 500M, then 1B
  non-embedding parameters, with tied embeddings up to 1B
  ([ADR 0005](adr/0005-architecture-and-size-ladder.md)).
- [ ] **Tokenizer:** our own byte-level BPE, case and diacritics kept, vocabulary chosen by experiment
  at equal non-embedding parameters, special tokens reserved for chat, tools and reasoning
  ([ADR 0002](adr/0002-tokenizer.md)).
- [ ] **Data:** the sources in [Data](#data), deduplicated across sources first
  ([ADR 0001](adr/0001-data-pipeline.md)); about 40% Romanian in the prototype mix
  ([ADR 0006](adr/0006-prototype-mix-and-april-gate.md)).
- [ ] **Framework:** nanotron for the prototype; the scale-up framework chosen once hardware is known
  ([ADR 0004](adr/0004-training-framework.md)).
- [ ] **Evaluation:** the suite and baselines in [Evaluation and baselines](#evaluation-and-baselines),
  built from February ([ADR 0003](adr/0003-evaluation.md)).
- [ ] **Compute:** UTCN leads the EuroHPC application; a named bridge for February–March
  ([decision log](decisions/log.md)).
- [ ] **Licences:** Apache 2.0 for code and weights; documented data; approved synthetic-data
  generators ([decision log](decisions/log.md)).
- [ ] **Owners:** one lead each for data, tokenizer, training, evaluation, infrastructure and governance
  ([decision log](decisions/log.md)).

## Sources

- [LLMic: Romanian Foundation Language Model](https://arxiv.org/abs/2501.07721), Politehnica Bucharest
- [Neurograf v1: An End-to-End Romanian-First Language Model Family](https://arxiv.org/abs/2610.13134),
  ELI-NP / IFIN-HH, October 2026
- [Neurograf-6B-Instruct model card](https://huggingface.co/Neurograf/Neurograf-6B-Instruct)
- [GMTW-Ro benchmark](https://doi.org/10.3389/frai.2026.1831918), Frontiers in Artificial Intelligence,
  2026
- [GRILE benchmark](https://doi.org/10.26615/978-954-452-098-4-039), RANLP 2025
- [Teaching Old Tokenizers New Words](https://arxiv.org/abs/2512.03989), Purason et al.
- [OpenLLM-Ro models](https://huggingface.co/OpenLLM-Ro)
- [FineWeb-2 dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
- [CulturaX dataset card](https://huggingface.co/datasets/uonlp/CulturaX)
- [FuLG dataset card](https://huggingface.co/datasets/faur-ai/fulg)
- [EuroHPC AI for Science and Collaborative EU Projects call](https://eurohpc-ju.europa.eu/eurohpc-ju-call-proposals-ai-science-and-collaborative-eu-projects_en)
- [EuroHPC Benchmark access call](https://eurohpc-ju.europa.eu/eurohpc-ju-call-proposals-benchmark-access_en)
- [AI Factories Fast Lane access](https://eurohpc-ju.europa.eu/fast-lane-access-ai-factories_en)
- [EU AI Act, Article 53](https://artificialintelligenceact.eu/article/53/)
- [Commission FAQ on obligations for general-purpose AI providers](https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-gpai-providers)
- [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
- [DeepSeek-R1 repository and licence](https://github.com/deepseek-ai/DeepSeek-R1)
- [FP8 training on AMD GPUs with TorchTitan](https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/)

---

*Produced by pax@paxdynamics.com, independent researcher.*
