# Blood Acceleration Candidates for Rai

Status: exploratory reference (30 December 2026)

Evaluation of which components in `rai` are worth experimenting with rewriting in [Blood](https://blood-lang.org/) (`anomalyco/blood`) for dramatic speedups, grounded in measured pipeline runtimes from `outputs/full_run.log` and `outputs/train_full.log`.

## Blood Context (Pre-Alpha Constraints & Strengths)

- **Strengths:** LLVM `-O3` / ThinLTO native codegen without GC pauses, compile-time memory safety without lifetime annotations, structured concurrency, `std.simd`, first-party `pkg/parquet` (streaming Parquet writer), `std.json` + `@derive`, ultra-fast native regex (`bgrep`-class), `cdylib` / `@c_fn` / `Ffi.archives` C ABI interop, compact Wasm (~25–27% smaller gzipped than Rust), and built-in property-based testing (`verify`) + `blood bench` / `blood profile`.
- **Constraints:** Early pre-alpha (`v0.0.x`, breaking changes expected), no first-party Python bindings generator (interop via standalone CLI or `cdylib` + `ctypes`/`cffi`), and unaudited TLS/crypto stack (not suitable for public network-edge services).

---

## Empirical Baseline: Where Pipeline Time Actually Goes

Measured on the 1M-document run (`outputs/full_run.log`: 500k FineWeb-2 + 500k HPLT 2.0, 3.59B chars ≈ 0.85B tokens, 4 tasks): **~148.5 minutes wall-clock (~10 core-hours)**. Scaling to the full **30B-token `S4` pass (~35× larger)** projects to **~350 core-hours** per pass before reruns or `D1` threshold retuning.

**90.3% of total pipeline wall-clock was spent in just three bottlenecks:**

| Step | Measured (1M docs, 4 tasks) | Share of Pipeline | Projected at 30B tokens | Actual Root Cause |
|---|---:|---:|---:|---|
| **`GopherRepetitionFilter`** (`datatrove`) | **46m 32s** | **31.3%** (89.1% of `filter`) | **~103 core-hrs** | Uses `SpaCyTokenizer` for `ron_Latn` + pure-Python `find_all_duplicate()` allocating `"".join(words[i:i+n])` strings and Python `set`s for 5–10-grams + 2–4-grams (flagged in [roadmap.md](roadmap.md) `D3`). |
| **`LanguageFilter` (`GlotLID`)** (`datatrove`) | **47m 00s** (14m 43s + 32m 16s) | **31.6%** (81–86% of `prepare`) | **~104 core-hrs** | `GlotLID.__init__` defaults to `k=-1`, forcing fastText C++ to score & return all 2,102 labels and building a 2,102-entry Python dict per document. |
| **`MinhashDedupSignature`** (`datatrove` Stage 1) | **39m 55s** | **26.9%** (99.9% of `dedup`) | **~88 core-hrs** | Calls `SpaCyTokenizer.word_tokenize(simplify_text(text))` + Python list comprehension hashing `" ".join(x)` per 5-gram before NumPy MinHash. |
| Custom `rai` `prepare`/`filter` steps + `GopherQuality` + `PII` | **13m 01s** | **8.8%** | **~29 core-hrs** | 6–8 separate pure-Python char/regex passes + double NFC (`cedilla_count` + `normalize`) + `GopherQuality` calling `SpaCyTokenizer` again. |
| Parquet I/O (PyArrow C++) + `cap` + MinHash Stages 2–4 | **~2m 00s** | **1.4%** | **~5+ core-hrs** *(Stage 3 & `domain_chars` scale poorly)* | Already C++, except Stage 3 (`MinhashDedupCluster`) and `domain_chars` are single-process Python and will hit a RAM/CPU wall at 30M+ docs. |

---

## Tiered Component Map

### Tier 0 — Transformative Wins (Saves Hundreds of Core-Hours at 30B Scale)

| # | Component & Files | Expected Speedup | Why Blood Fits | Integration Shape |
|---|---|---:|---|---|
| **1** | **Unified Native `filter` Stage** (`GopherRepetition` + `GopherQuality` + `FineWebQuality` + `LineFilter` + `Decontaminator` + `PII`)<br>`data/pipeline.py`, `src/rai/steps.py`, `src/rai/text.py` | **30×–80×**<br>*(52m → ~1m on 1M docs)* | Eliminates `SpaCyTokenizer` and Python string-joined n-gram sets completely. One pass over UTF-8 bytes does line filtering, rolling 64-bit hashes for 2–10-gram repetition, Gopher/FineWeb heuristics, exact+folded decontamination (`E7`), and CNP/IBAN/email/phone masking. Directly addresses `D3` (*"GopherRepetition cost addressed"*). | Standalone Blood CLI reading/writing Parquet (`pkg/parquet`) or streaming Arrow/JSONL shards, invoked by `data/pipeline.py --stages filter`. |
| **2** | **End-to-End Native MinHash + Paragraph Dedup** (`stage_dedup` Stages 1–4 + `D2` `ParagraphDeduplicator`)<br>`data/pipeline.py`, `src/rai/steps.py` | **30×–80×**<br>*(40m → <1m on 1M docs)* | Replaces `SpaCyTokenizer` + Python 5-gram hashing in Stage 1 with SIMD UTF-8 shingling + 64-bit MinHash (`std.simd`), and replaces `MinhashDedupCluster`'s single-threaded recursive Python Union-Find (RAM/CPU bottleneck at 33M+ docs) with flat `u32` arrays + path halving. Can fuse `ParagraphDeduplicator` into the same pass. | Standalone Blood CLI replacing `stage_dedup`, emitting identical `deduped/` and `removed/dedup/` Parquet with `minhash_cluster_id` and `minhash_cluster_size`. |
| **3** | **Fused `prepare` Stage + FastText/GlotLID Inference**<br>`data/pipeline.py`, `src/rai/steps.py`, `src/rai/text.py` | **15×–30×**<br>*(56m → ~2–4m on 1M docs)* | Fuses `StandardMetadata` (canonical URL/domain), single-pass NFC + cedilla count + comma-below mapping (eliminating double NFC), CNP masking, diacritic counts, and lexical/Heaps counts into one UTF-8 scan. For GlotLID: call fastText C++ via `Ffi.archives` with `k=5` (avoiding the 2,102-entry Python dict) or implement fastText's float32 subword-hash + dot-product directly in Blood with `std.simd` (evaluating `ron_Latn` + top-K). *(Quick Python baseline check: test `k=5` on `GlotLID` first.)* | Standalone Blood worker or `cdylib` called in batches via `ctypes` inside a thin `datatrove` wrapper. |

### Tier 1 — Cleanest Isolated High-Payoff Experiments (Lowest Risk, Fast ROI)

| # | Component & Files | Expected Speedup | Why It’s Great for Early Experiments | Integration Shape |
|---|---|---:|---|---|
| **4** | **SFT Quality Engine (`sft-quality-toolkit`)**<br>`src/rai/posttrain/quality.py`, `src/rai/posttrain/prepare.py`, `posttrain/audit.py`, `posttrain/build_decontam_index.py` | **30×–100×** | `MinHashLSH` runs nested pure-Python loops over 128 perms × shingles; `BlindDecontamIndex` hashes every exact + folded 13-gram with `blake2b` in Python; `audit_sft_jsonl` uses custom strict-JSON Python hooks. Already architected as a **zero-dependency standalone engine** (no PyTorch, `datatrove`, or Parquet coupling). **Best Day-1 Blood experiment** to test compiler ergonomics, `blood bench`, and built-in property tests against existing Hypothesis invariants. | Single native CLI (`rai-sft-audit`): JSONL in → JSON report / `.blind_index.json` out. |
| **5** | **Tokenizer Sample Prep, `HeldoutExcluder`, and `build_stream` Interleaver**<br>`src/rai/tokenizer_sample.py`, `src/rai/stream.py`, `tokenizer/train.py` | **15×–50×** on prep/exclusion | In `outputs/train_full.log`, training 6 tokenizers took **41m / 6.38 GB peak RSS**, partly due to `prepare_parts` calling `unicodedata.name(ch)` per character (`non_latin_share`), `stop_word_share`, Python `HeldoutExcluder`, and JSONL round-tripping. `src/rai/stream.py` has to `fork()` a worker pool before loading the Rust tokenizer just to hide Python `HeldoutExcluder` cost. A native rolling-hash excluder + Romanian script/stopword filter removes the `fork()` workaround and cuts RAM 5×–10×. | `cdylib` (`ctypes` batch API) or standalone Blood pre-filter ahead of `tokenizer/train.py` and `data/build_stream.py`. |

### Tier 2 — Moderate Payoff / Scale-Up & Specialized Niches

| # | Component & Files | Expected Speedup | Notes |
|---|---|---:|---|
| **6** | **Single-Process Corpus Aggregators (`domain_chars`, `overlap.py`, `lexical.py`, `calibrate.py`)**<br>`data/pipeline.py`, `data/overlap.py`, `data/lexical.py`, `data/calibrate.py` | **10×–30×** *(+ prevents OOM)* | All currently call `pq.read_table(...).to_pylist()` in a single process. Fast at 1M docs, but will OOM/crawl at 33M docs (`S4`). `domain_chars` is already flagged in `D3`. Streaming Blood pass uses O(domains) memory. |
| **7** | **Diacritic Invariant Enforcer & Noise/Metrics (`D5` / `X4`)**<br>`src/rai/restore.py` (`enforce_diacritic_invariants`, `inject_diacritic_noise`, `DER`/`WDER`/`CER`) | **20×–50×** on post-processing | Uses Python per-char loops and `difflib.SequenceMatcher` on length-mismatched seq2seq outputs. Worth rewriting if `X4` restores the ~25% nearly-diacritic-free slice across a 30B-token corpus (~7.5B tokens) using a fast tagger where Python invariant checking becomes the bottleneck. |
| **8** | **Client-Side Wasm Tokenizer Playground**<br>`spaces/tokenizer-demo/index.html` | **Smaller + faster cold load** | Currently downloads `@huggingface/transformers@3` from CDN and runs JS BPE. Blood's Wasm output (~25% smaller gzipped than Rust) could power a tiny, zero-CDN Romanian BPE + cedilla normalizer + PII highlighter module. |
| **9** | **Paired-Bootstrap Statistical Kernels**<br>`src/rai/tokenizer_gate.py`, `src/rai/gate_stats.py`, `src/rai/bpb.py` | **20×–50×** on bootstrap loops | Currently runs in seconds on ~3k docs; only worth porting if running large automated ablation sweep matrices. |
| **10** | **Local WARC/HTML Extraction (`S1`)**<br>`src/rai/extract.py` (`HtmlExtractor`) | **10×–30×** if re-extracting WARC | `trafilatura` is CPU-heavy Python/lxml at millions-of-pages scale, though replicating its heuristics is non-trivial. `data/fetch_institutional.py` is rate-limited at `delay_s=2.0` (network-bound). |

### Tier 3 — Low Payoff / Already Native or I/O-Bound (Keep in Python / TS)

- **Token Shard Writer** (`src/rai/shards.py`): Already backed by Rust (`tokenizers`) + C++ (`pyarrow`/`numpy`).
- **Checkpoint Converters** (`tools/convert_nanotron_model.py`, `tools/convert_neurograf_model.py`): Disk/RAM-bandwidth bound on `safetensors` + PyTorch parity forward pass; runs once per checkpoint.
- **Hub Fetchers, Export Wrappers, Release/Provenance Tooling** (`data/fetch_other.py`, `data/fetch_institutional.py`, `src/rai/export/builders.py`, `tools/publish.py`, `tools/sync_hub.py`, `tools/costs.py`, `src/rai/cards.py`, `src/rai/mix.py`, `src/rai/manifest.py`): Network-bound, subprocess wrappers, or sub-second scripts.
- **Eval Scorers & Normalizers** (`src/rai/eval_grammar.py`, `src/rai/eval_native.py`, `src/rai/eval_fresh.py`, `src/rai/eval_diacritics.py`, `eval/efficiency.py` analytic mode): Milliseconds of CPU on small benchmark sets.
- **Frontend & Client SDK** (`packages/sdk/`, `packages/demo-ui/`, `spaces/rai-blueprint/`): I/O and DOM glue.

### Tier 4 — Do Not Rewrite in Blood

- **Pretraining, Post-Training & GPU Eval** (`train/`, `train/.nanotron/`, `posttrain/train.py`, `eval/run.py`, `eval/bpb.py`, `tools/train_restore.py`): GPU/CUDA/NCCL/FlashAttention bound.
- **BPE Training Core** (`tokenizer/train.py` → `BpeTrainer`): Already multi-threaded Rust inside HuggingFace `tokenizers` (only sample prep/filtering belongs in Tier 1).
- **PDF Layout/OCR Extraction** (`src/rai/extract.py` `PdfExtractor` / `docling`): Deep-learning vision/layout models.
- **Serving API Gateway** (`packages/api/src/gateway.ts`): I/O-bound reverse proxy waiting on vLLM TTFT/SSE streaming; Blood's TLS/crypto stack is pre-alpha and unaudited, making it unsuitable for a public auth/network edge.

---

## Recommended 3-Step Experiment Sequence

1. **Experiment A (Warm-up / Proof of Value — Tier 1 #4):** Port `src/rai/posttrain/quality.py` (`MinHashLSH` + `BlindDecontamIndex` + `audit_sft_jsonl`) into a standalone Blood CLI (`rai-sft-audit`). Zero FFI, 1:1 parity diff against Python, and direct comparison of Blood's built-in property tests against existing Hypothesis tests.
2. **Experiment B (Biggest Immediate Wall-Clock Win — Tier 0 #1):** Build a fused Blood `filter` binary (`GopherRepetition` + `GopherQuality` + `FineWebQuality` + `LineFilter` + `Decontaminator` + `PII`) and benchmark against the logged **52m 14s** `filter` run on `outputs/full/deduped/` (target: **<2 min**).
3. **Experiment C (Unlock Full 30B-Token `S4` Scale — Tier 0 #2 & #3):** Build Blood `MinHash` (Stages 1–4 + `ParagraphDeduplicator`) and fused `prepare` (single-pass `rai.text` + fastText `k=5` via `Ffi.archives` or native `std.simd`), targeting a reduction of the 1M-doc pipeline from **~2.5 hours → ~5–8 minutes** (~20×–30× end-to-end).
