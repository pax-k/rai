# Romanian LLM: sources

*Ported from [Romanian LLM: decision log](https://claude.ai/artifact/9g1b1V9ybk9DnMmbALKjiX) on 27 December 2026. This file is the source of truth; the artifact is a view of it.*

The sources behind the decisions in [log.md](log.md) and the ADRs in [../adr](../adr).

**Romanian models, data and benchmarks**

- [LLMic: Romanian Foundation Language Model](https://arxiv.org/abs/2501.07721), Politehnica Bucharest
  ([SYNASC 2025 version](https://doi.org/10.1109/synasc69064.2025.00031))
- [Neurograf v1: an end-to-end Romanian-first language model family](https://arxiv.org/abs/2610.13134),
  ELI-NP / IFIN-HH, and its Hub release (read 27 December 2026): the
  [560M](https://huggingface.co/Neurograf/Neurograf-560M-Base) and
  [1.5B](https://huggingface.co/Neurograf/Neurograf-1.5B-Base) base cards (Apache 2.0; nanochat `.pt`
  checkpoints and `tokenizer.pkl` only, no Transformers files), the
  [6B-Instruct card](https://huggingface.co/Neurograf/Neurograf-6B-Instruct) (licence "other";
  Transformers `NanoChatForCausalLM` with a `tokenizer.json`), and the
  [EN-RO translation](https://huggingface.co/datasets/Neurograf/EN-RO-Translation-SFT-300K) (ODC-By) and
  [Romanian instruct](https://huggingface.co/datasets/Neurograf/Romanian-Instruct-SFT) (no licence stated)
  SFT datasets
- [FuLG: 150B Romanian corpus](https://doi.org/10.48550/arXiv.2407.13657), Bădoiu et al. 2024
- [FineWeb2-Edu-Ro](https://doi.org/10.18653/v1/2026.loreslm-1.13), Negoiță, Masala and Rebedea, LoResLM 2026
- [RoBaseLM](https://doi.org/10.3390/ai7020061), Diac et al., AI 2026 (125M/260M edge-ready Romanian LMs, 4.3B tokens, 4k context; same-size BPB baseline candidate once weights are public)
- [TF3-RO](https://doi.org/10.48550/arXiv.2601.10410), Nadăș et al. 2026
- [„Vorbești Românește?”](https://doi.org/10.18653/v1/2024.findings-emnlp.681), Masala et al.,
  Findings of EMNLP 2024 (OpenLLM-Ro)
- [Diacritic restoration with LLMs](https://doi.org/10.48550/arXiv.2511.13182), Nadăș and Dioșan 2025
  (abstract only)
- [UPB Romanian diacritic restoration](https://arxiv.org/abs/2009.02743), Ruseti and Dascălu, 2020 (encoder baseline for `D5`)
- [UTCN Romanian diacritic restoration](https://doi.org/10.1109/ICCP48234.2019.8959712), Nuțu, Lőrincz and Stan, ICCP 2019 (baseline for `D5`)
- [ByT5 multilingual diacritic & typo restoration](https://doi.org/10.3390/app12052636), Applied Sciences 2022 (accuracy reference for `D5`; byte-level seq2seq, too slow / hallucination-prone for raw web scale)
- [Two-stage Romanian social-media error detection & correction (RoComments + 345k synthetic)](https://doi.org/10.3390/info16030242), Information 2025 (two-stage detect-then-restore pattern and noisy eval reference for `D5`; licence check required before any SFT reuse)
- [MEID (1.5M Romanian error-injection pairs & RoNACC)](https://www.mdpi.com/2076-3417/16/24/12394), Applied Sciences 2026 (rule-based error-injection synthesis method reusable on clean Rai corpora for `D5`)
- [Dedicated mT5 diacritization vs frontier LLMs (Yoruba)](https://www.mdpi.com/2076-3417/16/12/6195), Applied Sciences 2026 (evaluation metrics: DER, WDER, CER, WER, BLEU, ChrF)
- [Arabic diacritic-free duplication augmentation caveat](https://www.mdpi.com/2078-2489/15/7/419), Information 2024 (evidence against duplicating diacriticised + stripped copies; drives `X4` ablation design)
- [RO-FIN-LLM: Romanian tax & accounting domain benchmark](https://www.mdpi.com/2079-8954/14/3/244), Systems 2026 (closed-book vs RAG, legal citations, validity dates, expert rubrics; reference pattern for `U4` domain eval)
- [OpenLLM-Ro models](https://huggingface.co/OpenLLM-Ro) and the
  [RoLlama2-7b-Base card](https://huggingface.co/OpenLLM-Ro/RoLlama2-7b-Base)
- [GRILE benchmark](https://doi.org/10.26615/978-954-452-098-4-039), RANLP 2025
- [GMTW-Ro benchmark](https://doi.org/10.3389/frai.2026.1831918), Frontiers in AI 2026
- Dataset cards: [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2),
  [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX),
  [FuLG](https://huggingface.co/datasets/faur-ai/fulg),
  [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.ro`, CC BY-SA 4.0) and
  [Wikisource](https://huggingface.co/datasets/wikimedia/wikisource) (`20231201.ro`, public-domain works,
  CC BY-SA 4.0): the tokenizer's held-out wiki and books domains (specs/001-tokenizer-candidates)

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
- [Token-length Bias in Minimal-pair Paradigm Datasets](https://aclanthology.org/2024.lrec-main.1410/),
  Ueda, Mita, Oka and Komachi, LREC-COLING 2024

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

**Architecture & training foundations**

- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), Ainslie et al., EMNLP 2023
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), Su et al., 2021
- [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071), Peng et al., ICLR 2024
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), Shazeer, 2020 (SwiGLU)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), Zhang & Sennrich, NeurIPS 2019 (RMSNorm)
- [Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442), Dehghani et al., ICML 2023 (QK-norm)
- [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322), Wortsman et al., ICML 2024 (QK-norm, z-loss)
- [Peri-LN: Revisiting Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2502.02732), Kim et al., ICML 2025
- [2 OLMo 2 Furious (OLMo 2 technical report)](https://arxiv.org/abs/2501.00656), AI2, 2025 (Post-RMSNorm, QK-norm, z-loss, embedding weight decay)
- [MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases](https://arxiv.org/abs/2402.14905), Liu et al., ICML 2024 (deep-and-thin scaling, tied embeddings)
- [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392), Hägele et al., NeurIPS 2024 (WSD schedule, `1-sqrt` & decay-to-0, cooldown branches)
- [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466), Yang et al., ICML 2022 (µP)
- [Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies](https://arxiv.org/abs/2407.13623), Tao et al., NeurIPS 2024
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), Qwen Team, 2025
- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786), Google DeepMind, 2025
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), Meta, 2024

**Capabilities and comparable models**

- [SmolLM3 blog and training recipe](https://huggingface.co/blog/smollm3)
- [Ministral 3 technical report](https://arxiv.org/abs/2601.08584)
- [Gemma 4 model card](https://huggingface.co/google/gemma-4-E2B) and
  [Gemma 4 E4B benchmark summary](https://www.datalearner.com/en/ai-models/pretrained-models/google-gemma-4-e4b/analysis)
- [Fara-7B](https://arxiv.org/abs/2511.19663) and [Mage-VL-Cowork](https://huggingface.co/microsoft/mage-vl-cowork)

Paper values were read through a fetch tool's summaries of the full texts; check an exact number
against the paper before reusing it.

---

*Produced by pax@paxdynamics.com, independent researcher.*
