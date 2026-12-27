# Romanian LLM: verification and sources

*Ported from [Romanian LLM: decision log](https://claude.ai/artifact/9g1b1V9ybk9DnMmbALKjiX) on 27 December 2026. This file is the source of truth; the artifact is a view of it.*

The decisions themselves are in [log.md](log.md) and the ADRs in [../adr](../adr). This file keeps
what the verification changed and every source it used.

## Corrections the verification made

The research was checked claim by claim against primary sources, and every number was recomputed in
code. Most of it held; these are the corrections, including later ones from cross-checking the
documents.

| Claim | What the check found | Effect |
| --- | --- | --- |
| Neurograf-6B leads RoLlama2-7B by 69.89% to 53.05% on WWTBM | Romanian-context subset only; whole set 68.30% vs 64.90%, under different protocols | From-scratch case needs a fair test in one harness |
| About 21% of Romanian web text is diacritic-free | 20.8% is corpus-wide, not web-only | Wording fixed |
| Neurograf filtered on a word ratio below 0.15 | A diagnostic, not a filter | Adopt only after an ablation |
| Romanian needs 1.61× English's vocabulary | True at the 100-occurrence floor; 0.95 at the 100,000 floor | Scope stated |
| Continued BPE gives up to 9.6% better compression | An average for Qwen-2.5 at 32k added tokens; after CPT a 3B model lost 4.2 points on Belebele-ET | Vocabulary extension dropped |
| In-place vocabulary expansion needed 400B tokens | 400B full-model plus 600B embedding-only tokens | Cost understated before |
| Apertus gives 1.19% of pretraining to Romanian | 1.19% is Romanian's share of FineWeb-2 documents | Wording fixed |
| Gemma 4 has an 8–12B option | Sizes are E2B, E4B, a 26B MoE and 31B dense | Bake-off uses E4B and 26B MoE |
| µP is not in Megatron yet | Shipped in Megatron Core 0.17.0 | µP adopted |
| Muon on AMD is unverified | Shown on MI300X with custom kernels; not in TorchTitan | Muon stays NVIDIA-only |
| GMTW-Ro reports diacritics falling from 0.998 to 0.941 | No such figure; the composite Generation score fell 0.995 to 0.896 | Figure dropped |
| English in CPT keeps over 94% of performance | A figure caption only; English was 20% of CPT tokens | Scope stated |
| CPT makes the team a GPAI provider | Only past one-third of the original compute; ours is 0.67% | Lighter compliance |
| Our own: tokens per word | The ratio was inverted; correct value 1.417 | Gross Romanian is about 345B tokens |
| Our own: "the 1.8 × 10²² plan" | Originally 3B on 1T tokens; 8B on 375B tokens has the same compute | Labels fixed |
| Our own: the April gate's 30B quality tokens | Enough for 3B, not for 8B (needs 40B–100B) | Stated in every document |
| Our own: the 8B yardstick | Required for the 8B decision but in no experiment | Marked required after April |
| Our own: $2–3 per H100-hour | Typical on-demand is now about $3.83 | Costs use $2.50, $4 and $8 ([../inventory/cost-estimates.csv](../inventory/cost-estimates.csv)) |

## Corrections made when porting to the repository

Cross-checking the artifacts against each other and against this repository on 27 December 2026.

| Claim | Correct value | Where it now lives |
| --- | --- | --- |
| Prototype experiments total 310–510 H100-hours | 315–510 H100-hours | [../plan/prototype-2027.md](../plan/prototype-2027.md) |
| The tokenizer succeeds if it beats Llama 3 | The April gate's criterion: at least 20% fewer tokens than the baselines on curated Romanian | [ADR 0002](../adr/0002-tokenizer.md), [ADR 0006](../adr/0006-prototype-mix-and-april-gate.md) |
| FuLG's Hub id and licence unverified | Verified: `faur-ai/fulg`, ODC-BY, about 150B tokens | [log.md](log.md), [../inventory/data-sources.csv](../inventory/data-sources.csv) |
| Prototype framework: nanotron or nanochat | nanotron; nanochat the alternative considered | [ADR 0004](../adr/0004-training-framework.md) |
| Tokenizer sample composition | 45–50% Romanian, the rest English educational text, code and maths | `configs/mix/prototype.yaml`, [ADR 0002](../adr/0002-tokenizer.md) |

## Sources

**Romanian models, data and benchmarks**

- [LLMic: Romanian Foundation Language Model](https://arxiv.org/abs/2501.07721), Politehnica Bucharest
- [Neurograf v1: an end-to-end Romanian-first language model family](https://arxiv.org/abs/2610.13134),
  ELI-NP / IFIN-HH, and its [6B-Instruct model card](https://huggingface.co/Neurograf/Neurograf-6B-Instruct)
- [OpenLLM-Ro models](https://huggingface.co/OpenLLM-Ro) and the
  [RoLlama2-7b-Base card](https://huggingface.co/OpenLLM-Ro/RoLlama2-7b-Base)
- [GRILE benchmark](https://doi.org/10.26615/978-954-452-098-4-039), RANLP 2025
- [GMTW-Ro benchmark](https://doi.org/10.3389/frai.2026.1831918), Frontiers in AI 2026
- Dataset cards: [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2),
  [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX),
  [FuLG](https://huggingface.co/datasets/faur-ai/fulg)

**Methods**

- [Teaching Old Tokenizers New Words](https://arxiv.org/abs/2512.03989), Purason et al.
- [In-place vocabulary expansion](https://arxiv.org/abs/2607.15232)
- [Apertus technical report](https://arxiv.org/abs/2509.14233)
- [EuroLLM-9B technical report](https://arxiv.org/abs/2506.04079)
- [ZAYA1: Muon on AMD MI300X](https://arxiv.org/abs/2511.17127) and
  [TorchTitan issue on distributed Muon](https://github.com/pytorch/torchtitan/issues/2494)
- [English replay in continued pretraining, Elhady et al.](https://doi.org/10.18653/v1/2025.acl-long.1547)
- [Replay and data efficiency, Kotha and Liang](https://arxiv.org/abs/2603.04964)
- [Megatron-LM releases](https://github.com/NVIDIA/Megatron-LM/releases) (µP in Core 0.17.0)
- [FP8 training on AMD GPUs with TorchTitan](https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/)

**Licences and law**

- [Gemma 4 under Apache 2.0](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html),
  [Gemma 4 sizes](https://infoq.com/news/2026/04/google-gemm4), [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
- [DeepSeek-R1 licence](https://github.com/deepseek-ai/DeepSeek-R1)
- EU AI Act: [Article 53](https://artificialintelligenceact.eu/article/53/),
  [Article 101](https://artificialintelligenceact.eu/article/101/),
  [Article 113](https://artificialintelligenceact.eu/article/113/)
- [Commission FAQ on GPAI obligations](https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-gpai-providers)
  and [DLA Piper on the GPAI guidelines](https://www.dlapiper.com/en/insights/publications/ai-outlook/2025/european-commission-publishes-guidelines-for-general-purpose-ai-models-under-the-eu-ai-act)

**Compute and prices**

- EuroHPC: [AI for Science call](https://eurohpc-ju.europa.eu/eurohpc-ju-call-proposals-ai-science-and-collaborative-eu-projects_en),
  [Benchmark access](https://eurohpc-ju.europa.eu/eurohpc-ju-call-proposals-benchmark-access_en),
  [AI Factories Fast Lane](https://eurohpc-ju.europa.eu/fast-lane-access-ai-factories_en),
  [AI Factories Large Scale](https://eurohpc-ju.europa.eu/large-scale-access-ai-factories_en)
- H100 prices: [GetDeploying index](https://getdeploying.com/gpus/nvidia-h100),
  [Hackceleration price index](https://hackceleration.com/labs/pricing-index/gpu-cloud-pricing),
  [ValueAdd VC provider prices](https://valueaddvc.com/blog/best-gpu-cloud-providers-2026-coreweave-lambda-nebius-together)

**Capabilities and comparable models**

- [SmolLM3 blog and training recipe](https://huggingface.co/blog/smollm3)
- [Ministral 3 technical report](https://arxiv.org/abs/2601.08584)
- [Gemma 4 model card](https://huggingface.co/google/gemma-4-E2B) and
  [Gemma 4 E4B benchmark summary](https://www.datalearner.com/en/ai-models/pretrained-models/google-gemma-4-e4b/analysis)
- [Fara-7B](https://arxiv.org/abs/2511.19663) and [Mage-VL-Cowork](https://huggingface.co/microsoft/mage-vl-cowork)

Paper values were read through a fetch tool's summaries of the full texts; check an exact number
against the paper before reusing it.
