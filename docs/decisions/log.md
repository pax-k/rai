# Romanian LLM: decision log

*Ported from [Romanian LLM: decision log](https://claude.ai/artifact/9g1b1V9ybk9DnMmbALKjiX) on 27 December 2026. This file is the source of truth; the artifact is a view of it.*

This log records each technical and strategic decision for the Romanian LLM, the options weighed, the
evidence behind the pick, and what would reopen it. Every decision is a proposal for the team on
20 January 2027; "Settled" means the evidence supports it, not that the team has agreed. Where an ADR
in [../adr](../adr) holds a decision, this log keeps the options and evidence and points to the ADR.
All sources are in [sources.md](sources.md).
Cost and H100-hour figures come from [../inventory/cost-estimates.csv](../inventory/cost-estimates.csv).

## Decisions at a glance

| Area | Decision | Status | Reopen if | Record |
| --- | --- | --- | --- | --- |
| Overall approach | Climb the sovereignty ladder: a from-scratch prototype now, continued pretraining as the yardstick | Settled | The team rejects it on 20 January | — |
| Data sources | FineWeb-2, FuLG, CulturaX, HPLT, plus institutional text | Pending a result | Unique tokens after dedup fall far outside 69B–242B | [0001](../adr/0001-data-pipeline.md) |
| Text extraction | trafilatura; docling for PDFs; vision OCR for scans; diacritic-survival check | Settled | docling loses diacritics on a gold set | [0001](../adr/0001-data-pipeline.md) |
| Language ID | GlotLID with Romanian thresholds | Pending a result | Precision below 95% on 500 short diacritic-free documents | [0001](../adr/0001-data-pipeline.md) |
| Heuristic filters | Line filter, then FineWeb-2 rules calibrated on Romanian; no bad-word list; no all-five-diacritics or verb-form line rules; diacritic rate as a soft signal | Settled | An ablation shows harm | [0001](../adr/0001-data-pipeline.md) |
| Quality classifier | FineWeb2-Edu-Ro classifier reused after a licence check, or re-annotated with an Apache-2.0 model; threshold chosen by volume; topic rebalancing; plus a lightly filtered slice | Open | A legal opinion clears Gemma-3-made labels | — |
| Deduplication | MinHash across all sources, with rehydration, in datatrove; paragraph-level deduplication to add | Settled | — | [0001](../adr/0001-data-pipeline.md) |
| Decontamination | Drop documents sharing a 13-word sequence with any evaluation item | Settled | — | [0001](../adr/0001-data-pipeline.md) |
| Domain caps | Canonical URLs; each domain at most 1% of filtered text | Pending a result | Experiment 1 shows a better cap | [0001](../adr/0001-data-pipeline.md) |
| Prototype mix | About 20B tokens, about 40% Romanian | Pending a result | The 30/40/50% test at 150M favours another share | [0006](../adr/0006-prototype-mix-and-april-gate.md) |
| Tokenizer | Our own byte-level BPE; cased, diacritics kept; 64k, 96k or 128k, compared at equal non-embedding parameters by bits per byte and characters per token, the smallest within noise of the best, confirmed at 500M, and chosen for 1B–8B | Pending a result | The April gate's tokenizer condition fails: at least 20% fewer tokens than each of Llama 3, Gemma 3 and EuroLLM-9B's tokenizers on curated Romanian (held-out Wikipedia, legal text, books) | [0002](../adr/0002-tokenizer.md) |
| Tokenizer gate reading | The 20% bar is on the point estimate of the curated reduction against each baseline; the 95% paired-bootstrap interval is reported, not gated; a candidate fails if any held-out document does not round-trip, or a domain loses any diacritic; reports with `--max-docs`, other baselines or another bar are not for the gate (27 December 2026) | Settled | The team prefers to gate on the lower bound | [0002](../adr/0002-tokenizer.md) |
| Experiment 2 arms | The three 70% Romanian candidates: `bpe-64k-ro70`, `bpe-96k-ro70`, `bpe-128k-ro70`, trained on the same documents (28 December 2026) | Settled | Experiment 2's 64k arm wins and a lower Romanian share is wanted for English | [0002](../adr/0002-tokenizer.md) |
| Gated baselines in the tokenizer gate | Llama 3 and Gemma 3 load from ungated copies whose tokenizer files match the official repos' published hashes, recorded in the report; no rerun on the official repos (28 December 2026) | Settled | A copy's files stop matching, or the official tokenizers change | [0002](../adr/0002-tokenizer.md) |
| Legal text in the tokenizer gate | Romanian Wikisource's legislation (132 pages) stands in until the institutional crawl exists; books are the rest of Wikisource (27 December 2026) | Pending a result | The institutional crawl lands: replace the stand-in and rerun the gate | [0002](../adr/0002-tokenizer.md) |
| Special tokens | Reserve tokens for chat roles, tool calls and reasoning markers before the tokenizer is frozen | Settled | — | [0002](../adr/0002-tokenizer.md) |
| Extending an existing tokenizer | Not planned | Settled | A 7–9B study shows gains | [0002](../adr/0002-tokenizer.md) |
| Architecture | Dense Llama/Qwen3-isomorphic decoder: GQA, RoPE (`θ=500k`), Pre-RMSNorm, QK-norm, SwiGLU, doc masking; 4k context ([architecture-benchmark.md](../architecture-benchmark.md)) | Settled | — | [0005](../adr/0005-architecture-and-size-ladder.md) |
| Size ladder | 150M, 500M, 1B non-embedding parameters at ~20 tokens/param; tied embeddings through 3B (`3b-deep` vs `3b-balanced` candidates), untied at 8B (`8b` vs `8b-deep` candidates, `4:1` GQA) | Settled (≤1B); Pending April (3B/8B) | April gate or 500M/1B depth-vs-width evidence | [0005](../adr/0005-architecture-and-size-ladder.md) |
| Prototype framework | nanotron; nanochat the alternative considered | Settled | — | [0004](../adr/0004-training-framework.md) |
| Framework at scale | Megatron Core on NVIDIA, TorchTitan on AMD | Pending a result | Decided by the hardware awarded | [0004](../adr/0004-training-framework.md) |
| Optimizer and schedule | AdamW, warmup-stable-decay (confirmed by Neurograf), µP; WSD decay-to-0 / `1-sqrt` and embedding weight-decay exclusion tested in `X9`; `z_loss` at 3B/8B and FP8; Muon optional on NVIDIA | Pending a result | `X9` shows a clear `ro_bpb` win; or Muon reaches equal loss with 5% fewer tokens at 1B | [0004](../adr/0004-training-framework.md) |
| Precision | bf16; FP8 once runs are stable | Settled | — | [0004](../adr/0004-training-framework.md) |
| Evaluation | One harness; native Romanian sets, fresh questions, bits per byte per domain, diacritic accuracy; paired-bootstrap 95% intervals; base models scored after the final decay; byte-normalised log-likelihood across tokenizers; a 100-item grammar probe, not knowledge benchmarks, at 150M | Settled | — | [0003](../adr/0003-evaluation.md) |
| English comparison suite | MMLU-Pro, GSM8K, HumanEval, HellaSwag, ARC-Challenge (base) and IFEval (instruct) in the same harness, to compare with SmolLM3, Gemma 4 and Ministral 3 at each size | Settled | — | [0003](../adr/0003-evaluation.md) |
| Baselines | LLMic-3B, Neurograf (560M and 1.5B, scored in our harness, as the April gate's reference), an open multilingual model (EuroLLM-9B's tokenizer in the tokenizer gate, whichever model is scored); an adapted ~8B before the 8B decision, scored as base and after instruction tuning, with base models compared for the decision | Settled | — | [0003](../adr/0003-evaluation.md) |
| April gate | Four conditions for scaling from scratch; condition 1 a non-inferiority test: the 95% paired-bootstrap lower bound of our 1B minus Neurograf 560M–1.5B, interpolated to our size, above −3 points | Settled | The team changes the thresholds | [0006](../adr/0006-prototype-mix-and-april-gate.md) |
| Scaling | 3B around May–June 2027, then about 8B in the second half; the scaling curve fitted on cooldown branches | Pending a result | The April gate fails | — |
| Compute | UTCN applies to EuroHPC AI for Science; a February bridge | Open | — (cut-off dates and limits unknown) | — |
| Post-training | Hybrid SFT data, DPO, later GRPO; licensed teacher models only | Settled | — | — |
| Capabilities by size | Base then instruct, later reasoning, per size; 3B a Romanian assistant, 8B tools and coding; computer use in year 2 | Pending a result | Results at 3B and 8B | — |
| Serving | vLLM; SGLang for RAG; GGUF; diacritics rechecked after quantization | Settled | — | — |
| Retrieval (RAG) | Hybrid search with a reranker; embedder to be chosen | Open | A 500-query Romanian test set picks one | — |
| Licences and governance | Apache 2.0; copyright policy, training summary, PII scrubbing, teacher register | Settled | — | — |
| Releases | One Hugging Face organisation: tokenizer, models with checkpoints, licence-cleared corpus and results public; fresh questions and working outputs private | Settled | A sponsor requires another host, or counsel advises gating | [0007](../adr/0007-hugging-face-hub.md) |
| Development process | Spec Kit for each bounded change, under a constitution; Hypothesis property tests for rules that hold for every input; PDD Kit not adopted | Settled | The team prefers another process, or code moves to a language PDD Kit proves | [0008](../adr/0008-development-process.md) |

## Data

Decision: see [ADR 0001](../adr/0001-data-pipeline.md) for the pipeline and
[ADR 0006](../adr/0006-prototype-mix-and-april-gate.md) for the prototype mix. Quality of Romanian
text, not volume, is the constraint.

**Sources**

| Option | Pros | Cons |
| --- | --- | --- |
| FineWeb-2, Romanian | Modern pipeline, deduplicated, PII-masked; ODC-By | Web only; 22.1% of its text mass nearly diacritic-free |
| FuLG | Largest Romanian corpus, about 150B tokens; ODC-BY; verified on the Hub as `faur-ai/fulg` | Common Crawl, so heavy overlap with the others |
| CulturaX | Mature, widely used | Older filtering; mC4 and OSCAR terms |
| HPLT | Separate crawls add diversity | Noisier; 27.3% nearly diacritic-free; size and licence unverified |
| FineWeb2-Edu-Ro | Already quality-filtered for Romanian | A subset, so small |
| Institutional (laws, court decisions, Parliament, Wikipedia, books) | Real Romanian register, highest quality | Costly to collect; reuse terms and personal data to check |

**Pipeline steps**

| Step | Options weighed | Pick and why |
| --- | --- | --- |
| Extraction | trafilatura, resiliparse, Common Crawl WET; docling, marker, MinerU, olmOCR for PDFs | trafilatura (best main-content extraction, used by FineWeb); docling for PDFs; vision OCR only for scans. Check diacritics survive: 17.2% of jurisprudence text mass is degraded |
| Language ID | fastText lid.176, GlotLID, CLD3, OpenLID | GlotLID (used by FineWeb-2) with Romanian thresholds; check diacritic-free and Moldovan-labelled text by hand |
| Heuristic filters | Gopher, C4, FineWeb custom, FineWeb-2 per-language | FineWeb-2's stack. Gopher and C4 are not alternatives: modern pipelines stack them. Drop C4's bad-word list, which removes medical and legal text. Diacritic rate is a signal, not a hard cut |
| Quality filtering | FineWeb-Edu-style classifier, DCLM fastText, perplexity, JQL | The FineWeb2-Edu-Ro classifier reused after a licence check, or re-annotated with an Apache-2.0 model such as GPT-OSS-120B; threshold chosen by volume; topic rebalancing; plus a lightly filtered slice for everyday Romanian. Open: whether labels made with Gemma 3 are allowed |
| Deduplication | Exact hash, MinHash LSH, exact substring, semantic | MinHash across all sources with rehydration; paragraph-level exact deduplication to add; exact-substring removal for legal boilerplate |
| Pipeline framework | datatrove, NeMo Curator, Dolma, data-juicer | datatrove: FineWeb-2's own recipe, CPU-only |
| Personal data | — | Scrub CNPs with regex and checksum; probe checkpoints for memorised CNPs |

**Evidence**

- Four web sources hold about 345B Romanian tokens gross, counting FuLG at its paper's 156B. FineWeb-2's 35.0B words are converted at
  1.417 tokens per word, Neurograf's corpus ratio. Their overlap has never been measured: at 30% to 80%
  overlap, 242B to 69B unique tokens would remain.
- In Neurograf's corpus, 20.8% of text mass has almost no diacritics (22.1% in FineWeb-2 RO, 27.3% in HPLT — not 60–70%). The figure is corpus-wide, not web-only.
- **Diacritic restoration (`D5`) and `X4` arms:** restoration runs in the data pipeline before tokenization, never inside the tokenizer (`ADR 0002`). `D5` benchmarks fast encoder/tagger baselines (UPB, UTCN, RoBERT character/subword tagger, optional two-stage detect-then-restore per `info16030242`) against ByT5 (`app12052636`) as an accuracy upper bound on `DER`, `WDER`, `CER`, throughput (`chars/sec`), and non-diacritic edit rate (invariant: never alter existing diacritics or non-diacritic letters). ByT5 is not deployed raw at multi-billion-token web scale due to byte-level autoregressive latency and typo-rewrite hallucination risk. Rule-based error-injection synthesis (MEID pattern, `16/24/12394`) can be re-run on licence-clean Rai corpora to train a fast tagger; noisy sets (RoNACC, RoComments) serve as `D5` eval only until licences are cleared (`S6`).
- **No diacritic-free duplication:** duplicating documents in both diacriticised and stripped forms wastes token budget (`15/7/419`). `X4` tests `keep` vs `drop` vs `restore 100%` vs (optional) `restore 85–90%` (leaving 10–15% *naturally* stripped web text, never cloned copies). Evaluation never strips Romanian diacritics (unlike Arabic *harakat*); folding is used only for decontamination (`E7`) and the paired diagnostic (`E8`).
- Oversampling clean sources barely helps. Wikipedia at 10× and institutional text at 3× moved degraded
  exposure from 20.77% to 20.56%. Cleaning the web majority is the stronger lever.
- The 20B-token prototype needs only about 8B Romanian tokens, so it can use the cleanest tier.
- Repeating data is benign up to about four passes and harmful past sixteen, as Neurograf cites.

## Tokenizer

Decision: see [ADR 0002](../adr/0002-tokenizer.md) (settings, special tokens, how it is judged).
"BPE vs SentencePiece" is not a real choice: SentencePiece is a library that implements both BPE and
Unigram.

| Option | Pros | Cons |
| --- | --- | --- |
| Byte-level BPE (HF tokenizers) | Never an unknown token; the modern default (Llama 3, Qwen) | Purely frequency-based |
| Unigram (SentencePiece) | Somewhat better on morphology | Slower to train; rare in new models |
| SentencePiece BPE with byte fallback | Proven (Llama 2, Gemma) | Same trade-offs as BPE |
| Morphology-aware (pre-split on suffixes) | Better fit for inflected Romanian | Research-grade, small gains |
| SuperBPE, byte-level models | Fewer tokens, or no tokenizer | Tooling immature |
| Extend an existing model's tokenizer | Reuses a strong base | No downstream gain in the evidence (below) |

**Evidence**

- Neurograf's 80k tokenizer reaches 4.33 characters per token on Romanian, against 3.56 for the original Gemma tokenizer, 3.22
  for Llama 3 and 2.77 for Phi-2. Against Gemma that is only about 18% fewer tokens on lightly curated
  text, and about 28% on heavily curated text (4.42 vs 3.17), so it is a reference for our gate, not a
  target ([Neurograf, Table 1](https://arxiv.org/abs/2610.13134)). An English vocabulary loses most on
  legal text and books (Section 3.7).
- Romanian needs about 1.61 times English's vocabulary at the 100-occurrence floor (118,194 vs 73,391
  merges), about 1.8 times in the low-frequency tail; at the 100,000 floor the ratio is 0.95 (Table 7).
  It matches English in characters per token only near a 570k vocabulary (Section 3.3).
- At 150M the embeddings dominate: Neurograf's untied 80k embeddings are about 77% of its 160M model
  (Section 3.8). Hence vocabulary candidates are compared at equal non-embedding parameters, judged by
  bits per byte, and confirmed at 500M (prototype experiment 5).
- The script and language filter on the tokenizer sample is done in spec 001, since Cyrillic, German,
  Hungarian and other non-Romanian text in FineWeb's Romanian data inflates the vocabulary tail above
  about 200k (Section 3.10). Open, optionally: when inflectional and derivational affixes enter the
  vocabulary (Section 3.5).
- Gate reading and legal stand-in (27 December 2026; confirmed on 28 December by Claude on the
  user's instruction, open to the team on 20 January): spec 001 gates on the
  point estimate, not the interval's lower bound, and adds round-trip and diacritic checks on every
  held-out document. On the local sample EuroLLM-9B is the binding baseline, and 96k-ro70 sits at
  20.8% [19.9, 21.6] on Wikipedia and books: a lower-bound gate would fail it, the point estimate
  passes it. No institutional crawl exists yet, so Wikisource's legislation stands in for legal
  text, kept apart from the books domain. On the full run a lower-bound rule would change one verdict:
  64k-ro70 (18.6% lower bound against Gemma 3) would fail; the point-estimate rule keeps it in
  experiment 2, where bits per byte decide.
- Experiment 2 arms (28 December 2026, user decision): one Romanian share for every size, so the sweep
  varies only the vocabulary. The 70% candidates all pass the gate (64k-ro48 fails at 19.94%), and
  they need 0.5–0.9% fewer tokens than the 48% ones on curated Romanian, at a cost of 2–4% more tokens
  on English (gate report).
- Gated baselines (28 December 2026): Llama 3 and Gemma 3 are gated on the Hub, so the gate loads
  `NousResearch/Meta-Llama-3-8B` and `axolotl-mirrors/gemma-3-4b-pt` and checks every tokenizer file
  against the sha256 the Hub publishes for the official repo; all match, and `gate.json` records both
  revisions. A rerun on the official repos would score the same files, so it is not required (T037).
- Extending a tokenizer by continued BPE compressed 9.6% better on average (Qwen-2.5, 32k added tokens),
  but after continued pretraining Llama-3.2-3B scored 48.7 on Belebele-ET against 52.9 with its default
  tokenizer. At 1B there was no gain.
- LLMic is uncased and strips diacritics, so it cannot write correct Romanian. We never strip case or
  diacritics.

## Architecture

Decision: see [ADR 0005](../adr/0005-architecture-and-size-ladder.md) and the full 1B/3B/8B peer comparison and literature review in [architecture-benchmark.md](../architecture-benchmark.md). A standard **Qwen3-isomorphic** dense design keeps research effort on data and evaluation, preserves zero-friction `Qwen3ForCausalLM` serving (`vLLM`, `SGLang`, `llama.cpp`, `Megatron Core`, `TorchTitan`), and ensures any failure points to the data or tokenizer.

| Choice | Options weighed | Pick and why |
| --- | --- | --- |
| Dense vs MoE / Hybrids | Dense; MoE; hybrid linear-attention/SSM (Gated DeltaNet, Mamba-2); Gemma 4 PLE | Dense up to about 8B; MoE, SSM hybrids, and PLE skipped for now (kernel/ROCm risk, serving/quantization friction, overkill for 4k–32k context) |
| Attention | MHA, GQA, MLA, sliding-window hybrids, NoPE | GQA (`head_dim=128`, power-of-2 KV heads: 4 at 150M/500M, 8 at 1B, `3:1–4:1` at 3B/8B). NoPE / SWA reconsidered in `U2` only if ≥64k–128k serving is required and leaving `Qwen3ForCausalLM` is approved |
| Positions | RoPE, ALiBi, NoPE | RoPE (`θ=500,000`), extended later with YaRN; doc-level masking enabled |
| Norm and MLP | Pre-RMSNorm, Post-Norm (OLMo 2), Peri-LN (Gemma 3); SwiGLU, xIELU | Pre-RMSNorm + per-head QK-norm + SwiGLU (Qwen3 exact stack); `z_loss` (`1e-4`) enabled at 3B/8B & FP8; Peri-LN/Post-Norm kept as fallback only if spikes occur despite QK-norm + z-loss + µP |
| Context | 2k, 4k–8k, 32k+ | 4k in the prototype, 8k or more at scale. Neurograf calls its 2,048-token context too short for legal documents |
| Size ladder | — | 150M, 500M, 1B non-embedding parameters at about 20 tokens per parameter; 3B candidates (`3b-deep` `36×2048` vs `3b-balanced` `28×3072`) and 8B candidates (`8b` `32×4096` vs `8b-deep` `36×4096`) in `src/rai/model_shapes.py` |
| Embeddings | Tied, untied | Tied through 1B and 3B (matches Llama 3.2 3B, Qwen3-4B, SmolLM3-3B, Ministral 3 3B, Gemma 3 4B); untied at 8B (matches Llama 3.1 8B, Qwen3-8B, Ministral 3 8B, Apertus 8B, OLMo 2/3 7B) |

## Training framework and recipe

Decision: see [ADR 0004](../adr/0004-training-framework.md). A small, readable framework for the
prototype; the full-scale framework is chosen by the hardware awarded.

| Option | Pros | Cons |
| --- | --- | --- |
| Megatron Core / NeMo | Most proven at scale; FP8, MoE, every kind of parallelism; µP since 0.17.0 | Heavy, NVIDIA-centric |
| TorchTitan | PyTorch-native, FSDP2, works on AMD; FP8 upstream for MI300-class GPUs | Younger; distributed Muon needs custom code |
| nanotron | Small and readable | Fewer large-scale features |
| nanochat | Great for small models; Neurograf trained up to 6B with a modified version | Not built for large runs |
| MaxText (JAX) | Excellent on TPUs | Only on Google hardware |
| DeepSpeed | Mature, ROCm-friendly | Losing momentum |

**Recipe**

| Choice | Options weighed | Pick and why |
| --- | --- | --- |
| Optimizer | AdamW, Muon, Shampoo/SOAP, Lion | AdamW as the baseline. Muon is an optional test at 150M–500M on NVIDIA, adopted only if it reaches equal loss with at least 5% fewer tokens at 1B. On AMD it has been shown on MI300X with custom kernels, but is not built into TorchTitan |
| Schedule | Cosine, warmup-stable-decay | WSD: branch from checkpoints and finish on the cleanest data. Neurograf ran it for about one million logged steps without a divergence, decaying to a multiplier of 0.05 (Sections 4.2, 4.4) |
| Hyperparameters | Full sweeps, µP | µP plus small sweeps at proxy scale, so 3B and 8B are not re-tuned |
| Precision | bf16, FP8 | bf16 first; FP8 once runs are stable |
| Parallelism | FSDP2, tensor, pipeline | FSDP2 or a distributed optimizer up to 3B; tensor and pipeline parallelism beyond |
| Operations | — | Slurm; Weights & Biases or self-hosted MLflow; every run's config, seed, data version and commit in this repository |

## Evaluation and baselines

Decision: see [ADR 0003](../adr/0003-evaluation.md) (suites, scoring, contamination check).
Evaluation is built in February, before training, because it decides every later choice.

| Option | Pros | Cons |
| --- | --- | --- |
| lm-evaluation-harness | Standard, reproducible | Mostly multiple choice |
| lighteval | Multilingual tasks | Smaller task library |
| OpenLLM-Ro translated suite | Already in Romanian; results others report | Tests translated reasoning, not native Romanian |
| Native exam sets (GRILE, RoMath, WWTBM-Ro) | Real Romanian | Public items are likely in the training crawl |
| Fresh questions written after the data freeze | Cannot be in any crawl | About 200 items to write |
| LLM-as-judge plus linguists | Measures fluency and correctness | Costly; judge bias |

**Baselines:** LLMic-3B; Neurograf models of matching size, with 560M and 1.5B scored in our harness as
the April gate's reference; **RoBaseLM-S/M** (125M/260M, 4.3B tokens, 4k context) as same-size BPB baseline for `rai-150m` once weights are public on the Hub (never citing paper perplexity); one open multilingual model (EuroLLM-9B, Apertus-8B or Qwen3-8B). An open ~8B model adapted by continued pretraining is optional in the
prototype but required before the 8B decision, as the yardstick our own 8B must beat.

**Evaluation rejections & domain pattern:** static embedding cosine similarity between minimal pairs such as `fata`/`fată` is **not** adopted (they are distinct morphological/lexical items — *fata*, *fată*, *față* — and static cosine is non-comparable across tokenizers); instead `E8` adds a contextual prompt-robustness probe on non-ambiguous stripped inputs (`Romania`, `caine`, `Constitutie`) alongside `DER`/`WDER` on generated output. For post-April instruct & RAG releases (`U4`), adopt the **RO-FIN-LLM** domain-eval pattern (`2079-8954/14/3/244`: closed-book vs RAG, legal source citations, validity dates, expert rubrics) without blocking the April 1B base gate.

**Evidence**

- Neurograf-6B leads RoLlama2-7B by 69.89% to 53.05% only on Romanian-context WWTBM items; on the whole
  1,000-question set it is 68.30% to 64.90%, under different protocols. Hence one harness.
- On GMTW-Ro, Llama-3.1-8B-Instruct scores 85.9% and its Romanian DPO version 65.8%; Gemma-2-9B 82.6%
  and its Romanian version 71.3%. Adapting can cost instruction-following, so every release needs a
  regression check.
- GRILE is 1,151 grammar questions from Romanian national exams, peer-reviewed at RANLP 2025.
- EuroLLM-9B ranks first (Borda 1.2) among pre-trained models on translated Romanian benchmarks.
- Tens to over 100 WWTBM answers flip between adjacent Neurograf checkpoints, so base models are scored
  only after the final decay ([Neurograf, Section 5.6](https://arxiv.org/abs/2610.13134)).
- Neurograf's 160M model stays near 36% on WWTBM (chance 25%), while grammar preference appears early
  and saturates around 1–3B (Sections 5.3, 5.2). So 150M runs are judged on bits per byte per domain
  and the grammar probe.
- Neurograf compares models across tokenizers with log-likelihood divided by the answer's UTF-8 bytes
  (Section 5.7); we do the same.

## Strategy, scaling, compute and cost

The approach: prove from-scratch capability with a 1B prototype by April, use continued pretraining
as the yardstick, and scale to 3B and then about 8B only if the April gate and later evidence say so.
The full plan is in [../strategy.md](../strategy.md); the prototype experiments are in
[../plan/prototype-2027.md](../plan/prototype-2027.md).

**Approaches weighed**

| Approach | Pros | Cons |
| --- | --- | --- |
| Continued pretraining (CPT) of an ~8B open model | Useful model fast; proven (BgGPT on Gemma; OpenLLM-Ro); about 3,400 H100-hours for 100B tokens | Not our model; licence and roadmap set elsewhere; does not build pretraining know-how |
| From scratch only, at full size | Full ownership | Tens of thousands of GPU-hours with no evidence yet; Romanian data alone too small |
| Two tracks in parallel | Delivers a model and builds capability | Too much for a volunteer team in four months |
| Sovereignty ladder, from-scratch prototype first (chosen) | Fits the project's phased plan and goal; cheap; every step useful alone | CPT yardstick still has to be built before the 8B decision |

**The April gate.** Decision: see [ADR 0006](../adr/0006-prototype-mix-and-april-gate.md) (four
conditions for scaling from scratch, direction A; otherwise adapt a larger open model, B, or do both, C).
Condition 1 is a non-inferiority test: the lower bound of the 95% paired-bootstrap interval of our 1B
minus the reference on the native Romanian suite must be above −3 points. The reference is Neurograf
560M and 1.5B, scored in our harness after the final decay and interpolated log-linearly in total parameter
count (Neurograf 586M and 1,516M; ours with tied embeddings) to our model's size inside each bootstrap resample (Neurograf's WWTBM accuracy rises 19.55 points
per decade of parameters under per-token scoring, [Section 5.4](https://arxiv.org/abs/2610.13134), and about 21 byte-normalised, Table 13). On 1,000 questions the 95%
interval is about ±3 points, as wide as the margin, so a point estimate cannot decide. The bar is
demanding: Neurograf trained on 131B tokens, our 1B on about 8B Romanian. Condition 2 is the tokenizer
bar above.

**Scaling and cost.** Training tokens, H100-hours and costs per size, from the 150M run to about 8B,
are in [../inventory/cost-estimates.csv](../inventory/cost-estimates.csv), generated by
`tools/costs.py`: H100-hours = 6 × parameters × tokens at 40% of an H100's 989 TFLOPS, before 20–50%
more for restarts and evaluation, priced at $2.50, $4 and $8 per hour. Neurograf's whole campaign
implies about 45% utilisation, which supports the assumption from 500M up (it measured 42–52% from 560M
to 6B). The 150M runs are overhead-bound and assumed at 12% (12.4% at 160M,
[Neurograf, Table 10](https://arxiv.org/abs/2610.13134)), so each costs ~6 H100-hours. In round figures:
1B on 20B tokens is ~84 H100-hours, 3B ~760–3,800, about 8B ~5,400–34,000; the prototype experiments
come to 360–560. The 8B step goes ahead only if a scaling curve from the 150M–3B runs predicts beating
the adapted 8B. The curve is fitted on cooldown branches: a short decay (about 10–20% of the steps so
far) branched from stable-phase checkpoints at several budgets per size, because Neurograf's iso-FLOP
fit used undecayed plateau checkpoints and leaves the bias unquantified (Section 4.6). It needs about 40B–100B unique quality Romanian
tokens, at no more than four passes; the gate's 30B covers 3B only.

**Compute routes:** EuroHPC AI for Science with UTCN as applicant (six-month allocations, academia and
public sector), sized for the post-April runs. February bridge: EuroHPC Benchmark access, partner GPUs,
or $1–3k of cloud. AI Factories Fast Lane and Large Scale are for industry. Buying is not worth it: a
complete H100 server costs about $35,700 per GPU.

## Capabilities by size

The decision is to release each size as a base (foundation) model, then an instruct version, later a
reasoning version, and to aim for the best open model at each size for Romanian rather than matching
Gemma or Mistral everywhere.

| Option | Pros | Cons |
| --- | --- | --- |
| Base model only | Cheapest; a clean foundation | Nobody can use it directly |
| Base plus instruct and reasoning per size (chosen) | What Ministral 3 ships at 3B, 8B and 14B; one pipeline for every size | Needs Romanian post-training data we must build |
| Match Gemma 4 or Ministral 3 on English, code and agents | Headline benchmarks | They train on far more data (SmolLM3-3B: 11.2T tokens, about 221,000 H100-hours) or distil from larger models; out of reach |
| Computer use now | Strong demo | Needs vision and GUI trajectory data; year 2 at the earliest |

**Targets:** 1B proves the pipeline. 3B is a Romanian assistant: instructions, basic function calling,
RAG, simple code. About 8B adds coding help, multi-step tool use and a reasoning variant, with domain
adapters for law, medicine and public administration. Computer use would need a vision encoder on the
8B or an adapted open computer-use model.

**Stages:** pretraining with code and maths kept in, later stages weighted towards code, maths and the
cleanest Romanian; mid-training for long context and reasoning traces; SFT on Romanian instructions,
chat, function calling and RAG; DPO with a GMTW-Ro regression check; reinforcement learning with
checkable rewards (maths answers, code tests, tool calls that run, Romanian grammar and diacritic
checks).

**Evidence**

- Each Ministral 3 size descends from Mistral Small 3.1 by pruning and distillation, and ships as base,
  instruct and reasoning models.
- SmolLM3-3B trained on 11.2T tokens in three stages on 384 H100s for 24 days; a mid-training phase
  built general reasoning before post-training added tool calling, maths and coding.
- Gemma 4 E4B instruct, the reference at small size: MMLU-Pro 69.4%, GPQA Diamond 58.6%, AIME 2026
  42.5%, LiveCodeBench v6 52.0%, τ²-bench 42.2%.
- Computer use at small size: Mage-VL-Cowork reaches 66.0% on OSWorld-Verified at 4B; Fara-7B acts from
  screenshots and was trained on verified web trajectories at about $1 each.

## Post-training, serving, retrieval and governance

These decisions apply after the prototype, but are fixed now so data and licences are handled right
from the start.

| Area | Options weighed | Pick and why |
| --- | --- | --- |
| SFT data | Translated sets, teacher-generated synthetic data, native human-written | Hybrid: native Romanian seeds, synthetic expansion with a licensed teacher, native-speaker review. Pure translation leaves "translated Romanian" |
| Preference tuning | PPO, DPO, SimPO, KTO, ORPO | DPO: stable and cheap; then a regression check on grounded tasks |
| Reasoning | GRPO with verifiable rewards | Later, on maths, code and grammar checks |
| Post-training tools | TRL, Axolotl, LLaMA-Factory, OpenRLHF, verl | Axolotl or TRL for SFT and DPO; verl for RL |
| Teacher models | — | Only licences that allow training other models: DeepSeek-R1 (MIT, distillation allowed), Gemma 4 (Apache 2.0), gpt-oss-120b (Apache 2.0, as Neurograf states). Avoid outputs of Gemma 3 and earlier, whose terms make trained models derivatives, and of Llama models |
| Serving engine | vLLM, SGLang, TensorRT-LLM, TGI, llama.cpp | vLLM for the API (largest community); SGLang for RAG with shared prefixes; GGUF via llama.cpp for on-premises use |
| Quantization | FP8, AWQ int4, GGUF Q4–Q6 | All three by target; recheck diacritics after quantizing, as LLMic lost 0.72 points at GPTQ int4 |
| Retrieval | pgvector, Qdrant; BGE-M3 or Neurograf's Romanian embedders; dense, BM25, hybrid | Hybrid search with a reranker, since legal text needs exact keyword matches. Embedder open until a 500-query Romanian test set exists |
| Licences | Apache 2.0, restrictive custom licences | Apache 2.0 for code, tokenizer and weights. OpenLLM-Ro's chat models are CC-BY-NC-4.0, so a permissive Romanian model would be new |
| Releases | Hugging Face Hub; own website or institutional repository; Zenodo for data | The Hub: the baselines and Romanian corpora are there, and every tool in the repo reads it directly. Fresh questions stay private so they are not crawled into training data ([ADR 0007](../adr/0007-hugging-face-hub.md)) |
| Development process | Spec Kit, PDD Kit, no fixed process | Spec Kit: agent-neutral, offline, Python and `uv`; specs kept as a dated record, ADRs as the lasting one. PDD Kit has no Python backend, so Python stays a trusted boundary with tests; Hypothesis property tests check the same kind of rule in Python ([ADR 0008](../adr/0008-development-process.md)) |
| Governance | — | Licence register for data and teachers; copyright policy respecting text-and-data-mining opt-outs; training-data summary; CNP scrubbing and memorisation tests |

**EU AI Act.** The prototype (1B on 20B tokens, about 1.2 × 10²⁰ FLOP) is far below the 10²³ FLOP
indicative criterion for a general-purpose model, and so is every planned size: 8B on 1T tokens is
about 4.8 × 10²². CPT of Apertus-8B on 100B tokens is 0.67% of its estimated 7.2 × 10²³ FLOP, far below
the one-third mark at which a modifier becomes a provider. Article 53(2) exempts open-source providers
only from duties (a) and (b), not the copyright policy and training summary, so we keep both. Chapter V
has applied since 2 August 2025; fines reach 3% of turnover or EUR 15 million. This is our reading, not
legal advice.

## Open items

- [ ] **Data:** cross-source overlap and unique quality Romanian tokens (prototype experiment 1, see
  [../plan/prototype-2027.md](../plan/prototype-2027.md)); HPLT's own Romanian count and licence.
- [x] **FuLG:** verified on the Hub as `faur-ai/fulg`, ODC-BY, about 150B tokens.
- [ ] **Legal (counsel):** whether the AI Act's provider duties apply at all; Romanian text-and-data-
  mining opt-out rules; data-protection safeguards for CNPs; ReJust reuse terms; Gemma-3-made labels in
  the quality classifier.
- [ ] **EuroHPC:** 2027 cut-off dates, per-system node-hour limits for AI for Science, and which machine
  the award lands on (it fixes the framework at scale, ADR 0004).
- [ ] **Licences:** Qwen, Mistral, Llama and gpt-oss licence files; Neurograf's licence (ask the
  authors); OpenLLM-Ro SFT data licences.
- [ ] **Yardstick:** cost and timing of the adapted ~8B model needed before the 8B decision.
- [ ] **Retrieval:** build a 500-query Romanian test set to choose the embedder.
- [ ] **Unverified claims:** Megatron Core 0.16 adding layer-wise distributed Muon; the AI for Science
  call's 20,000–90,000 node-hour range.
- [ ] **Decision record:** the Claude Science decision record is a separate draft, not yet in the repo. It
  lacks the scaling, cost and data-threshold updates; anything it adds goes into this log first.

---

*Produced by pax@paxdynamics.com, independent researcher.*
