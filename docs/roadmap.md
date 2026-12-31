# Technical roadmap

Status: proposed (updated 31 December 2026)

What has to be built, in what order, to go from this repository to a trained, scored and released
Romanian model. It lists the technical work only; people, dates, funding and partners are in the
[prototype plan](plan/prototype-2027.md) and the [strategy](strategy.md). Visual end-to-end maps of
this file live in [diagrams.md](diagrams.md#end-to-end-master-blueprint-executive-view) (Mermaid,
executive + per-ID dependency graph) and [blueprint.html](blueprint.html) (offline interactive view).
Decisions live in the [ADRs](adr/README.md); this file never overrides one.

## How to read it

- **Phases** group work by layer: foundation, data, tokenizer, evaluation, training, experiments,
  release, scale-up. Phases overlap; the dependency column, not the phase number, decides order.
- **Roadmap items** (F1, D2, M3, …) are bounded changes. Each one that adds a stage, an experiment, an
  evaluation task or a training config becomes a Spec Kit spec ([ADR 0008](adr/0008-development-process.md)).
  Items marked *no spec* are small enough for a single commit.
- **Spec numbers** (`specs/NNN-name/`) are assigned when `/speckit-specify` runs, in the order work
  starts. When an item gets one, its row here links it. Tasks live in the spec's `tasks.md`, not here,
  so the two cannot drift.
- **Status**: done, in progress, partial, next, planned, optional, conditional.
- **Experiments** keep the numbers of the [prototype plan](plan/prototype-2027.md#experiments-in-order)
  (experiment 1 to 9).

## Where things stand

| Phase | State (31 December 2026) |
|---|---|
| 0. Foundation | Scaffold (`F0`), run provenance (`F1`), and CI/hygiene (`F2`: `.github/workflows/ci.yml`, ruff, Hypothesis profiles, smoke E2E) done; `src/rai/log.py` (`F3` partial); `tests/test_docs_sync.py` guards roadmap/diagram/blueprint sync |
| 1. Data pipeline | All five stages run end to end (full run: 741,476 documents, 2.53B characters); `D2` (paragraph dedup + legal boilerplate) and `D5` (CharCNN+BiGRU diacritic restorer: `0.82%` DER, `56.6k chars/s`) done; `D1` calibration and `D6` extended PII partial; `D3`/`D4` planned |
| 2. Data sources | FineWeb-2 and HPLT 2.0 wired and run; `S1` (HTML/PDF extraction + diacritic survival check) done; non-Ro fetched at 150M volume (`S5`) and provisional 150M stream built (`S7`, with `X4` diacritic policies & `S3` selector); `S2`/`S3`/`S4`/`S6` scaffolds/configs done, live runs pending |
| 3. Tokenizer | Six candidates gated ([spec 001](../specs/001-tokenizer-candidates/spec.md)); `X2` provisionally chose and froze `bpe-96k-ro70` (`T2`, `T3`); per-source quota fix (`--quota-config`) implemented in `tokenizer/train.py`, CPU retrain + 500M confirmation (`X5`) before final freeze |
| 4. Evaluation | `E0`, `E1`, `E2` (`ro_bpb`), `E3` (100 counterbalanced grammar minimal pairs), `E8` (generation diacritics + ASCII probe), `E9` (April gate paired-bootstrap table), `E10` (serving efficiency & KV) done; `E4`–`E7` scaffolds & diacritic-folded decontam partial |
| 5. Training | `M1`–`M6` all done (`train/launch.py`, nanotron + QK-norm, `Qwen3ForCausalLM` parity converter, `M5` cooldown/scaling fit, `M6` tied LM-head FLOPs in `costs.py`, `X9`/`U2` knobs & `SCALE_CANDIDATES`) |
| 6. Experiments | `X2` (vocab at 150M, 5 runs → `bpe-96k-ro70`), `X3` (Ro share `30/40/50%` → `50%` Ro wins all 3 Ro domains, `p_holm=0.0006`), and `X9` (recipe screen → baseline `linear→0.05×` + embed WD wins 8/8) done; `X4` configs/runners ready; `X1` partial; `X5`, `X6`, `X7` planned; `X8` optional |
| 7. Release | Hub layout (`R1`), card generator (`R2`), publish & sync tools (`R3`), private provisional tokenizer (`R4`), and `export/` (Phase 3) done; public releases wait on `S6` verification, `X5`, `X6` |
| 8. Scale-up | Conditional on the April gate; `3b`/`8b` candidate shapes recorded in `src/rai/model_shapes.py` and [architecture-benchmark.md](architecture-benchmark.md) |

## Milestones

Technical checkpoints, each reached when the items listed are done.

| Milestone | Needs | Unlocks |
|---|---|---|
| **A. First 150M run scored** | F1, M1, M2, M3, M4, E1, E2; S5 and S7 at the 150M volume | Experiment 2; experiments 3 and 4 once S7 exists |
| **B. Vocabulary frozen** | T3 (after T1 and T2: X2, X5) | Tokenizer release (R4); final token counts |
| **C. Prototype mix frozen** | D1, D4, S4, S5, S7, E7 (decontamination on), B | Experiment 6 |
| **D. 1B trained and scored** | X6, X7, E9, M5 | The April gate |
| **E. Released** | R1–R7 | Public tokenizer, models, results |

The critical path is to milestone A: the provenance helper, the training scaffold, tokenized shards,
the launcher, checkpoint conversion and the bits-per-byte evaluator. The Romanian data is enough for
it: `outputs/full/capped` holds about 0.6B tokens, and a 150M run's Romanian share (about 1.2B tokens)
is 2 passes over it. The non-Romanian data is not: the `data/fetch_other.py` samples hold about 0.26B
tokens against about 1.8B needed, so S5 fetched them at the 150M volume into `corpora/other_150m`
(about 2.0B tokens; the tokenizer's English held-out documents are held out there too).
The 500M confirmation (experiment 5) needs at least 1B unique Romanian tokens, so S4 has to process
more of FineWeb-2 and HPLT before it.

```mermaid
flowchart LR
    F1["F1 run provenance"] --> M1["M1 train scaffold"]
    M1 --> M2["M2 tokenized shards"]
    M1 --> M3["M3 launch + manifest"]
    M2 --> M3
    M1 --> M4["M4 nanotron → HF"]
    F1 --> E1["E1 eval provenance"]
    E1 --> E2["E2 ro_bpb"]
    M3 --> A{{"A. first 150M run"}}
    S5 --> A
    M4 --> A
    E2 --> A
    A --> X2["X2 vocab at 150M"] --> X5["X5 500M"]
    A --> X3["X3 Ro share"] --> X5
    D5["D5 diacritic restoration"] --> X4["X4 diacritics arms"]
    A --> X4 --> X5
    X5 --> B{{"B. vocab frozen"}}
    M2 --> S7["S7 mix builder"]
    S7 --> X3
    S7 --> X4
    T1["T1 close spec 001"] --> B
    S4["S4 experiment 1 at scale"] --> C{{"C. mix frozen"}}
    S5["S5 non-Romanian sources"] --> C
    D1["D1 calibration"] --> D4["D4 quality tiers"] --> C
    S7 --> C
    E7["E7 decontamination"] --> C
    B --> C
    C --> X6["X6 1B run"] --> D{{"D. 1B scored"}}
    M5["M5 cooldown + fit"] --> X6
    E9["E9 gate comparison"] --> D
    X7["X7 baselines"] --> D
    classDef ms fill:#fef3c7,stroke:#d97706,color:#78350f
    class A,B,C,D ms
```

The graph shows the main dependencies; the tables below are authoritative.

## Phase 0: Foundation

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| F0 | Scaffold | uv project, `src/rai` library with thin script front-ends, offline tests and fixtures, Hypothesis property tests, Colab notebooks, cost model, Spec Kit and constitution | — | done ([spec 000](../specs/000-foundation/spec.md)) |
| F1 | Run provenance | `src/rai/manifest.py`: commit with dirty flag, config path, hash and resolved copy, seed, input file hashes or upstream manifest references, `uv.lock` hash, package versions, timestamp. Moves `git_commit` and `file_sha256` out of `src/rai/tokenizer_sample.py`. Written by `data/pipeline.py` (per stage), `tokenizer/*`, `eval/run.py`; extended by M3 for training. Constitution VI | — | done ([spec 002](../specs/002-run-provenance/spec.md)) |
| F2 | CI and hygiene | `.github/workflows/ci.yml` (`uv sync --frozen`, `ruff check`, `ruff format --check`, `pytest`); declared ruff rule set and one formatting pass; `tests/conftest.py` with Hypothesis `dev` and `ci` profiles and a marker for tests needing extras or network; an offline end-to-end test of `data/pipeline.py` on `configs/smoke.yaml`; `pyarrow` declared (imported by `src/rai/io.py`); `hello()` stub removed; `LICENSE` (Apache 2.0, settled in the [decision log](decisions/log.md)), `NOTICE` for the CC BY-SA held-out texts, `license` in `pyproject.toml` | — | done |
| F3 | Typing and logging | Type checker scoped to `src/rai` (the package ships `py.typed`); `src/rai/log.py` writing to stderr and the run directory, replacing `print` in stage scripts | F1, F2 | partial (`src/rai/log.py` done) |
| F4 | Mutation testing | `mutmut` on `src/rai/text.py` and `src/rai/mix.py` (ADR 0008 open item) | F2 | optional |
| F5 | Spec Kit upkeep | Specify CLI 1.5.1 and `specify integration upgrade claude`; decide on the `git` extension and on integrations for other contributors' agents (ADR 0008 open items) | — | planned, *no spec* |

## Phase 1: Data pipeline

The five stages (prepare, dedup, filter, cap, overlap) exist and run. This phase makes them
calibrated, scalable and complete. ADR 0001 governs it.

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| D0 | Pipeline core | `data/pipeline.py` on datatrove; `src/rai/steps.py` (metadata, normaliser, CNP masking, diacritic and lexical signals, line filter, decontamination, domain cap); GlotLID language filter (datatrove) in `data/pipeline.py`; `data/overlap.py`, `data/lexical.py`; configs smoke and sample (full came with spec 001) | F0 | done ([spec 000](../specs/000-foundation/spec.md)) |
| D1 | Gold set and threshold calibration | Labelled Romanian gold set (stratified, with short diacritic-free documents); precision and recall per filter rule; line-filter removal on Wikipedia and legal text; Neurograf's medium-tier line rules measured against ours (ADR 0001 open item); LID, Gopher and FineWeb-quality thresholds set from evidence, closing those `TODO`s in the configs (the domain cap is tuned in S4) and the "Pending a result" rows of the decision log | F1; S1 for real legal text (Wikisource stand-in acceptable) | partial (`data/calibrate.py` done) |
| D2 | Paragraph dedup and legal boilerplate | Paragraph-level exact dedup before MinHash; exact-substring removal for legal boilerplate, gated by source | F1; S2 to tune the legal part | done |
| D3 | Cluster execution | Executor chosen by config (local or Slurm); domain character counts computed per rank and merged, replacing the single-process count in the cap stage; GopherRepetition cost addressed | F1; cluster access | planned |
| D4 | Quality classifier and tiers | Per-document quality score and topic labels; a top tier for the anneal stage and gate condition 3 (30B quality tokens); threshold chosen by volume; topic rebalancing of the Romanian share from the topic labels and a lightly filtered slice for everyday Romanian (ADR 0001 and 0006 open items). FineWeb2-Edu-Ro after a licence check, or re-annotation with an Apache 2.0 model | D1; S4 for volumes | planned |
| D5 | Diacritic restoration | `src/rai/restore.py` and a front-end over documents flagged `nearly_diacritic_free` (~21–27% web mass); benchmark fast taggers (UPB, UTCN, RoBERT, optional two-stage detect-then-restore) vs. ByT5 upper bound on `DER`, `WDER`, **sentence-level accuracy** (`sentence_accuracy` for context-sensitive pairs like *fata*/*fața*), `CER`, `chars/sec`, and non-diacritic edit rate (using MEID-style rule synthesis on clean Rai text if needed, plus RoNACC/RoComments as noisy eval); property tests (restoration never changes an existing diacritic or non-diacritic letter) | F1 | done (31 December 2026: native 1.08M `CharCNNBiGRU` `char-d5`, `0.82%` DER / `1.88%` WDER / `0.00%` non-diacritic edits @ `56.6k chars/s`, [restore_bench.md](../reports/d5/restore_bench.md)) |
| D6 | Extended PII | IBAN (with checksum) and ID-card series masked with the validate-then-mask pattern of CNPs; property tests | D1 (evidence of these identifiers); S2 | partial (`mask_pii` done; institutional evidence pending) |

## Phase 2: Data sources

What reaches the pipeline, and how the training mix is assembled from it. ADR 0001 and ADR 0006 govern it.

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| S1 | HTML and PDF extraction | trafilatura (HTML) and docling (PDF) as datatrove steps; vision OCR only for scans; a diacritic-survival check on a small gold set of source files with reference text (ADR 0001 reopen condition) | — | done |
| S2 | Institutional collection | Rate-limited downloaders for legislatie.just.ro, Monitorul Oficial and Parliament transcripts (ReJust after its reuse terms are recorded), respecting robots and TDM opt-outs; raw files with a manifest of URL, date, reuse terms and sha256; output `corpora/institutional/*.jsonl` | S1; reuse terms in the decision log | partial (`data/fetch_institutional.py` done; live crawl pending) |
| S3 | Institutional source on | Source enabled in the configs and exempt from the domain cap; a real selector for `ro_institutional` in `src/rai/mix.py`; the Wikisource legal stand-in in the tokenizer held-out set replaced and the gate rerun | S2, D6 | partial (selector wired; live institutional data pending) |
| S4 | Experiment 1 at scale | CulturaX, FuLG, and FinePDFs / FinePDFs-Edu (`ron_Latn`, audited for `diacritic_rate`/`degenerate_vocab`/`punct_rate`) enabled with FineWeb-2 and HPLT; full sources (or a recorded fixed fraction) through prepare and dedup; overlap and unique Romanian tokens per source, counted in tokens; `available_tokens` filled in `configs/mix/prototype.yaml`; domain cap tuned | D3; a gate-passing candidate tokenizer (counts redone with the frozen one as a follow-up); CulturaX terms accepted | partial (`configs/exp1_scale.yaml` & token overlap done; live run pending) |
| S5 | Non-Romanian sources at training volume | FineWeb-Edu, FineMath and Stack-Edu contents (replacing the codeparrot-clean stand-in) fetched to the token budgets of the mix, permissive code licences only, with manifests. In two steps: first the 150M volume for experiment 2 (about 1.8B tokens across en_edu, code and maths, with Stack-Edu replacing codeparrot-clean), then the 1B mix's budgets | F1 | done for the 150M volume (`corpora/other_150m`: 4.6B, 2.05B and 1.03B characters, about 2.0B tokens with `bpe-64k-ro70`); planned (1B) |
| S6 | Licence register | CulturaX and HPLT licence checks (ADR 0007 open item); every source's licence URL, date checked, redistribution and attribution recorded; `verified: true` only with that evidence; a `--release` mode in the mix validator that fails on any unverified source | — | partial (`licences.yaml` & `--release` guard done; manual checks pending) |
| S7 | Mix builder | Budgets per source and stage turned into document streams; parameterised Romanian share (experiment 3) and diacritic arms (experiment 4); tokenizer held-out documents excluded; four-epoch limit and no source exhaustion enforced; composition logged; manifest. The 150M arms use a provisional mix from `outputs/full/capped` and the `data/fetch_other.py` samples. For experiment 2 the provisional version must give every vocabulary arm the same documents | M2 for the 150M arms; S4 (`available_tokens`), S5 and D4 (anneal tier) for the 1B mix | done (provisional 150M stream, [spec 003](../specs/003-vocabulary-choice/spec.md)); planned (1B) |

## Phase 3: Tokenizer

ADR 0002 governs it. The vocabulary is chosen by training (experiments 2 and 5), so the freeze sits after
milestone A.

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| T0 | Candidates and gate | Held-out set, six candidates (64k, 96k, 128k × 47.5% and 70% Romanian), characters-per-token gate with paired bootstrap, Neurograf 80k reference | F0, D0 | done ([spec 001](../specs/001-tokenizer-candidates/spec.md)) |
| T1 | Close spec 001 | T037 closed, the gate's Llama 3 and Gemma 3 copies being hash-verified against the official repos; T035 labels checked on full texts, SC-006 met; T029 gate wording confirmed in ADR 0002; obsolete one-round candidates deleted; `bpe-64k-ro48` rebuilt from a clean tree, byte-identical (T038) | — | done (28 December) |
| T2 | Vocabulary choice | Experiment 2 at 150M (X2) and its 500M confirmation (X5), with ADR 0002's tie-break: the smallest vocabulary within noise of the best | milestone A | provisional: `bpe-96k-ro70` ([bpb.md](../reports/exp2/bpb.md), [spec 003](../specs/003-vocabulary-choice/spec.md)); 500M confirmation (X5) planned |
| T3 | Freeze | Canonical frozen location, a test pinning the `tokenizer.json` sha256 and the special-token IDs, ADR 0002 accepted; provisional freeze after X2 (private upload in R4). **Before `final` public freeze (X5):** fix sequential source exhaustion in `tokenizer/train.py` to enforce explicit per-source quotas (~65% Ro mixing web + wiki/legal/`finepdfs-edu`, ~20% En, ~10% code, ~5% maths/LaTeX) so `maths` and formal Romanian are represented, re-run the Spec 001 gate, and confirm at 500M | T1, T2 | provisional freeze (`tokenizer/frozen/bpe-96k-ro70/`, [spec 003](../specs/003-vocabulary-choice/spec.md)); final freeze after X5 |
| T4 | Unigram arm and affix diagnostic | Unigram candidate with a suffix-alignment metric; separately, the vocabulary size at which affixes enter the BPE candidates (both ADR 0002 optional items) | T0 | optional |

## Phase 4: Evaluation

ADR 0003 governs it; ADR 0006 sets the gate it feeds.

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| E0 | Runner and English suites | `eval/run.py` over `eval/suites.yaml`; English base and instruct suites; Colab baseline notebook; Neurograf nanochat-to-Transformers converter with logit checks | F0 | done |
| E1 | Eval provenance and per-item logs | `--log_samples` always on, so paired bootstrap over items is possible; Hub revisions pinned; a manifest per run (F1); `--limit` results marked not for report (ADR 0003); byte-normalised multiple-choice scoring for cross-tokenizer comparison | F1 | done ([spec 003](../specs/003-vocabulary-choice/spec.md)) |
| E2 | `ro_bpb` evaluator | Bits per byte per domain (web, Wikipedia, legal, as ADR 0003 sets; books reported, not used for decisions) on the held-out set for any Transformers model, with per-document outputs; generalised from the converter's check in `tools/convert_neurograf_model.py`; `ro_bpb` set to ready. Tests: bits per byte from per-token losses equals the byte-level total divided by UTF-8 bytes, whatever the tokenizer (a property test with two tokenizers on one text); per-document values summed match the pooled value; paired bootstrap over documents | E1; held-out set from spec 001 | done ([spec 003](../specs/003-vocabulary-choice/spec.md)) |
| E3 | Grammar minimal pairs | 100 items with phenomenon tags as an lm-eval task, including counterbalanced pairs (inverted grammatical context); report raw log-likelihood, byte-normalised log-likelihood and preference flip rate between the two; validator for NFC, comma-below and evaluator negative controls | E1 | done |
| E4 | Native multiple-choice tasks | GRILE, RoMath and WWTBM-Ro as lm-eval tasks after licence checks; WWTBM breakdown (global, Romanian context, per topic); for `romath`, separate answer extraction, numerical normalisation and final comparison with dual strict/format-normalised reporting, Romanian format regression tests and evaluator negative controls | E1 | partial (YAMLs & normaliser done; datasets pending licence checks) |
| E5 | Fresh question set | About 200 private questions; schema, validator and a task that reads from a private path, never the Hub | E1 | partial (loader/validator done; private authoring pending) |
| E6 | OpenLLM-Ro and GMTW-Ro | Translated suite for comparability and the instruct regression set; for `ro_gsm8k`, separate extraction, Romanian numerical/unit/date/`ş/ţ` normalisation and comparison with dual strict/format-normalised scores and regression tests; check reuse of Apache-2.0 task plugins from `Romanian-AI-Initiative/evaluation` | E1 | partial (YAMLs & normaliser done) |
| E7 | Decontamination on | Every Romanian task's items exported to `eval/decontam/` (the fresh set to a private path only); check `question`, `solution` and `answer` fields separately (not only concatenated); add a diacritic-folded matching channel for stripped web copies; `decontamination.paths` and `text_keys` filled in the pipeline configs; property and synthetic tests for exact, normalised and approximate matches | E3, E4, E5 | partial (`export_decontam.py` & diacritic-folded channel done) |
| E8 | Diacritic accuracy on generation | Fixed Romanian prompts, generated continuations, `DER`/`WDER`/`CER` of comma-below letters against a reference; paired diacritics vs. plain-ASCII diagnostic (`rai-diacritics-108` + contextual robustness on non-ambiguous stripped prompts, avoiding static `fata`/`fată` cosine), isolating diacritic effects from score normalisation | E1; D5 for the reference | done |
| E9 | Gate comparison and results table | Paired bootstrap over items of ours minus reference, with Neurograf interpolated log-linearly in total parameter count (586M and 1,516M; ours with tied embeddings, ADR 0006) inside each resample; the −3-point lower-bound check; one results table with 95% intervals | E1, E4, E5 | done |
| E10 | Serving efficiency & KV benchmark | `eval/efficiency.py`: `batch=1` and `batch=N` TTFT, TPOT, `tok/s`, tokenizer-adjusted `ro_words/s`, peak VRAM, and offline analytic KV-cache / tokenizer–SWA co-design calculator across all `SHAPES` and `SCALE_CANDIDATES`, writing `results.json`, `report.md`, and `manifest.json` (ADR 0003) | E1, M1 | done |

## Phase 5: Training infrastructure

ADR 0004 (nanotron, AdamW, warmup-stable-decay, µP, bf16) and ADR 0005 (architecture and sizes) govern it.

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| M1 | Training scaffold | nanotron as a pinned `train` extra (`uv add --optional train`); experiment tracker chosen in ADR 0004 first (W&B or MLflow); `src/rai/model_shapes.py` turning ADR 0005's starting point (width = 128 × depth, GQA, SwiGLU, QK-norm, tied embeddings, 4k context) into 150M, 500M and 1B shapes with an equal non-embedding body across vocabularies; µP settings; config generator; tests that build configs without a GPU. Closes ADR 0005's open item on shapes, and the ADR names where they live | F1 | done ([spec 003](../specs/003-vocabulary-choice/spec.md)) |
| M2 | Tokenized shards | A stage that tokenizes a source into the binary shards nanotron reads, with `encode_raw` semantics (literal special-token strings stay text, ADR 0002), document boundaries, shuffling, token counts per source and a manifest naming the tokenizer hash | M1; a tokenizer candidate | done ([spec 003](../specs/003-vocabulary-choice/spec.md)) |
| M3 | Launch and run manifest | `train/launch.py` (local `torchrun`) and a Slurm template; refuses a dirty tree unless the override is recorded; the run manifest (F1 plus data version, tokenizer hash, hardware, tracker link); per-source stream composition logged (ADR 0006) | M1, M2 | done ([spec 003](../specs/003-vocabulary-choice/spec.md)) |
| M4 | Checkpoint conversion | nanotron checkpoints to a Transformers directory `eval/run.py` loads, with a Transformers class that has QK-norm; logit parity against nanotron's forward pass, as in the Neurograf converter; tied output layer | M1 | done ([spec 003](../specs/003-vocabulary-choice/spec.md)) |
| M5 | Cooldown branches and scaling fit | Decay branches (10–20% of the steps so far) from stable checkpoints, switching to the anneal stage for the final decay; scaling curve fitted on decayed checkpoints only | M3, M4, E2 | done |
| M6 | Output-layer cost | `tools/costs.py` adds the tied output layer's FLOPs per vocabulary, so the CSV, not prose, holds the 9–12-hour 150M figure | M1 (widths) | done |

## Phase 6: Prototype experiments

Each is an experiment spec with hypothesis, metric, pass/fail rule, H100-hour budget from
[cost-estimates.csv](inventory/cost-estimates.csv) and run manifest (the
[spec template](../.specify/templates/overrides/spec-template.md) has the fields).

| ID | Experiment | Decision it informs | Depends on | Status |
|---|---|---|---|---|
| X1 | 1: cross-source overlap | Unique Romanian text; usable volume | = S4 | partial (500k documents each of FineWeb-2 and HPLT) |
| X2 | 2: vocabulary at 150M | 64k, 96k or 128k, by bits per byte per domain at equal body, two seeds for the best. Arms: `bpe-64k-ro70`, `bpe-96k-ro70` and `bpe-128k-ro70` (decided 28 December 2026: all three pass the gate, 64k-ro48 does not, and the 70% candidates are better on Romanian). Every arm trains on the same documents in the same order, so arms differ in tokens, not text, and bits per byte compare like with like. Tokenizer held-out documents excluded from training (S7). About 18 H100-hours | milestone A (with S5 and S7 at the 150M volume); gate-passing candidates | done (30 December 2026: `bpe-96k-ro70`, `all_three`, [bpb.md](../reports/exp2/bpb.md), [spec 003](../specs/003-vocabulary-choice/spec.md)) |
| X3 | 3: Romanian share at 150M | 30%, 40% or 50% in the 1B mix | milestone A; S7 | done (31 December 2026: `50%` Ro wins all 3 Ro decision domains at `p_holm=0.0006` while still beating Neurograf-1.5B on En/code/maths, [bpb.md](../reports/exp3/bpb.md)) |
| X4 | 4: diacritics at 150M | Keep, drop, restore 100%, or restore 85–90% (keeping 10–15% *natural* stripped web text — never cloned duplicates) on the ~21–27% nearly diacritic-free slice; evaluate with `ro_bpb` and `E8` (`DER`/`WDER` + plain-ASCII probe), keeping score normalisation constant | milestone A; D5; S7 | planned |
| X5 | 5: 500M confirmation | Final 1B configuration; confirms or overturns the vocabulary. Needs at least 1B unique Romanian tokens (4 passes at most) | X2, X3, X4; S4 for at least 1B unique Romanian tokens | planned |
| X6 | 6: 1B run, 20B tokens | The April result | X5, milestone C, M5 | planned |
| X7 | 7: baselines in our harness | Where the prototype stands (Neurograf 560M and 1.5B, RoBaseLM-S/M 125M/260M once weights are public on Hub, LLMic-3B, an open multilingual model) | E1 and E2 to start (English suites, `ro_bpb`); E4 and E5 for the native suite; E9 for the comparison | planned |
| X8 | 8: Muon against AdamW | Optimizer for the next stage; also checks whether Megatron Core has layer-wise distributed Muon (ADR 0004 open item) | M3 | optional |
| X9 | 9: Recipe ablations at 150M | WSD decay floor (`min_decay_lr_ratio=0.0` vs `0.05`) & shape (`1-sqrt` vs `linear`), plus excluding token embeddings from weight decay (`--exclude-embed-wd`), evaluated by `ro_bpb` with paired bootstrap before locking `X5` (500M) and `X6` (1B). Keeps `X2`–`X4` defaults untouched. ~12–18 H100-hours ([architecture-benchmark.md](architecture-benchmark.md)) | X2; M3 | done (31 December 2026: baseline `linear→0.05×` + embed WD beat `combined` `1-sqrt`/`lr→0`/`--exclude-embed-wd` on 8/8 domains; remaining arms skipped, keep baseline recipe, [bpb.md](../reports/exp9/bpb.md)) |

## Phase 7: Release

[ADR 0007](adr/0007-hugging-face-hub.md) governs it. The constitution's licence and privacy rules become
guards in code.

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| R1 | Hub layout | ADR 0007 updated for `rai-llm` (models, datasets, Spaces, private bucket); `configs/release/hub.yaml` with repo IDs, no tokens | team decision | done |
| R2 | Card generator | Tokenizer, model and dataset cards rendered from manifests (`src/rai/cards.py`); refuses public cards while any source is unverified | F1, S6 | done |
| R3 | Publish tool | Guarded CLI (`tools/publish.py`) and private bucket sync (`tools/sync_hub.py`) with `--dry-run`, `step-<n>` branches, and Hypothesis privacy/licence tests | R1, R2 | done |
| R4 | Tokenizer release | Frozen tokenizer with chat template and a short technical note | T3, R3, F2 (licence) | private provisional (`rai-llm/rai-tokenizer`, [spec 003](../specs/003-vocabulary-choice/spec.md)); public after final freeze (X5) + S6 |
| R5 | Data documentation | Datasheet and training-data summary of the frozen mix from pipeline manifests: sources, licences, tokens per source and tier, filtering, CNP masking, decontamination, opt-out handling | milestone C, S6, R2 | planned |
| R6 | Results and Romanian task datasets | Results normalised to one schema and published; licence-cleared Romanian tasks published; the fresh set kept private | E9, R3 | planned |
| R7 | 1B base release | Converted checkpoints (M4) with logit parity, card and checkpoint branches | X6, R3, S6 | planned |
| R8 | Corpus release | The cleaned Romanian corpus, redistributable sources only (ADR 0007) | milestone C, S6, R3, R5 | planned |

## Phase 8: After the April gate

| ID | Item | Scope and deliverables | Depends on | Status |
|---|---|---|---|---|
| U1 | Framework port (A or C) | The 1B recipe on the awarded machine's framework (Megatron Core on NVIDIA or TorchTitan on AMD, not both), Slurm launch, µP transfer, cooldown branches, conversion to Transformers, parity test against nanotron at small scale | April gate; machine known (ADR 0004 open item) | conditional |
| U2 | 3B and about 8B shapes and context extension | Select 3B (`3b-deep` `36×2048` 16Q/4KV vs `3b-balanced` `28×3072` 24Q/8KV, **tied embeddings**) and 8B (`8b` `32×4096` vs `8b-deep` `36×4096`, `32Q/8KV`, **untied embeddings**) from `SCALE_CANDIDATES` in `src/rai/model_shapes.py` using quality + `E10` serving efficiency; enable `z_loss` (`1e-4`) for 3B/8B and FP8; preserve `Qwen3ForCausalLM` isomorphism (RoPE `θ=500k` → YaRN) up to 32k–64k unless ≥64k–128k serving justifies NoPE (`SmolLM3ForCausalLM`) or 3:1/5:1 SWA (gated on a bounded 3B-token 150M proxy + long-context retrieval eval); keep Peri-LN/Post-Norm as stability fallback ([ADR 0005](adr/0005-architecture-and-size-ladder.md), [architecture-benchmark.md](architecture-benchmark.md)) | U1 | conditional (A or C) |
| U3 | Continued-pretraining yardstick | An open model of about 8B adapted with our mix, scored as base and after instruction tuning in our harness; compared with our 8B's predicted bits per byte and native-suite score. Direction B's main line; required before the 8B decision (ADR 0006 open item) | milestone C, E9; a machine | conditional (optional for April) |
| U4 | Post-training | Instruct versions per size (config-driven SFT, DPO, later GRPO; licensed Apache-2.0/MIT teacher models only, per the decision log); add two-axis Safety & Robustness evaluation (`rai-eval-sec` / `ro_injection`) and domain eval modelled on RO-FIN-LLM (closed-book vs. RAG, legal citations, validity dates, expert rubrics) | a base model; E6 for the instruct regression set | conditional; specified after April |

## Next specs, in order

Milestone A, foundation (`F0`–`F2`), training infrastructure (`M1`–`M6`), core evaluation (`E0`–`E3`,
`E8`–`E10`), and the first two 150M experiments (`X2` vocabulary choice → `bpe-96k-ro70`; `X3`
Romanian share → `50%` Ro) are done. The next priority is locking the remaining 150M ablations and
corpus supply before the 500M confirmation (`X5`) and final tokenizer freeze (`T3`).

1. **X4 diacritics arms at 150M** *(unblocked — `D5` done 31 Dec 2026, `char-d5` 0.82% DER @ 56.6k chars/s)*:
   run the `keep`/`drop`/`restore` 150M arms (`X4`) to cut the `18.99%` plain-ASCII prompt DER measured in `E8`.
2. **X9 pre-500M recipe ablations at 150M** *(done, 31 December 2026)*: `combined` (`1-sqrt` to `0.0` + `--exclude-embed-wd`) lost to the baseline (`linear` to `0.05×` + embed WD) on 8/8 domains ([bpb.md](../reports/exp9/bpb.md)); keep baseline recipe.
3. **S4 (Experiment 1 at scale)**: process FineWeb-2, HPLT, CulturaX, FuLG, and FinePDFs-Edu through
   prepare and dedup for ≥1B unique Romanian tokens (and tune the domain cap), unblocking `X5` and `D4`.
4. **X5 (500M confirmation)** and **T3 final freeze (milestone B)**: retrain the tokenizer with
   `--quota-config` (~65% Ro mixing web + wiki/legal/`finepdfs-edu`, ~20% En, ~10% code, ~5% maths),
   confirm `96k` vs `128k` and winning `X3`/`X4`/`X9` settings at 500M, then publish `R4` (after `S6`).
5. **Milestone C & X6 (1B prototype run)**: finish `D1` calibration, `D4` quality tiers, `S5` 1B
   non-Ro volume, `E7` decontamination ON, and `S6` licence verification, then train the 1B model.
6. Meanwhile, off the critical path: finish **E4**–**E6** dataset licence checks and private fresh
   question authoring (`E5`), run **S2**/**S3** institutional collection, and score baselines (**X7**)
   as tasks become ready.

## Keeping this file current

- When `/speckit-specify` starts an item, add the spec link to its row and set it in progress.
- When a spec converges, set the row to done. A spec that splits or merges items says so here.
- A new item gets the next ID in its phase. Items are never renumbered.
- Status here, in the README's status table, in [diagrams.md](diagrams.md) (executive + per-ID blueprint), and in [blueprint.html](blueprint.html) change in the same commit — enforced automatically by `tests/test_docs_sync.py` (`uv run pytest`).
