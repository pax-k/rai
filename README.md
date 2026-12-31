# Rai

Rai ("heaven" in Romanian) is a Romanian language model built from scratch, in the open: data pipeline,
tokenizer, training and evaluation, all reproducible from this repository.

The aim is a model Romania owns end to end: its corpus, its tokenizer, its training runs and its weights.
The prototype phase, February to April 2027, trains 150M, 500M and 1B models on our own pipeline and
tokenizer, scores them against existing Romanian models in one shared harness, and ends at the **April
gate**: scale from scratch to 3B and about 8B, adapt a larger open model, or both.

New here? Read [docs/overview.md](docs/overview.md) (the plain-English story), then
[docs/strategy.md](docs/strategy.md) (the full case), then open the
[smoke-test notebook](#google-colab) to run the pipeline without a local setup.

## At a glance

| | Proposal (for the team on 20 January 2027) | Record |
|---|---|---|
| Approach | Climb a "sovereignty ladder": own the data and evaluation, then the tokenizer and training, then a foundation model; continued pretraining of an open model is the yardstick | [strategy](docs/strategy.md) |
| Data | FineWeb-2, HPLT, CulturaX, FuLG and institutional text, deduplicated across sources with datatrove; CNPs masked | [ADR 0001](docs/adr/0001-data-pipeline.md) |
| Tokenizer | Our own byte-level BPE (64k, 96k or 128k); case and every diacritic kept; 128 special tokens with fixed IDs; ChatML template | [ADR 0002](docs/adr/0002-tokenizer.md) |
| Evaluation | lm-evaluation-harness, same settings for every model; native Romanian sets plus a standard English suite | [ADR 0003](docs/adr/0003-evaluation.md) |
| Training | nanotron for the prototype; Megatron Core or TorchTitan at scale; AdamW, warmup-stable-decay, µP, bf16 | [ADR 0004](docs/adr/0004-training-framework.md) |
| Model | Dense Llama-style decoder (GQA, RoPE, RMSNorm, QK-norm, SwiGLU), 4k context; 150M → 500M → 1B at ~20 tokens per parameter | [ADR 0005](docs/adr/0005-architecture-and-size-ladder.md) |
| Mix | 20B tokens, about 40% Romanian; the rest English educational text, code and maths | [ADR 0006](docs/adr/0006-prototype-mix-and-april-gate.md) |
| Compute | ~375–580 H100-hours of planned prototype runs (incl. Exp 9 +12–18h; ~$2–4k with reruns); EuroHPC via UTCN for 3B and 8B | [cost-estimates.csv](docs/inventory/cost-estimates.csv) |
| Releases | One Hugging Face organisation; Apache 2.0 | [ADR 0007](docs/adr/0007-hugging-face-hub.md) |
| Process | Spec Kit per bounded change, under a constitution; Hypothesis property tests for privacy and tokenizer rules | [ADR 0008](docs/adr/0008-development-process.md) |

## How the code fits together

All components below exist and run today.

```mermaid
flowchart LR
    SRC[("Romanian sources<br/>Hub datasets, local JSONL")]
    subgraph PIPE["data/pipeline.py (datatrove)"]
        direction TB
        P["prepare, per source<br/>canonical URL, NFC, cedilla → comma-below,<br/>CNP masking, GlotLID, diacritic and lexical signals"]
        D["dedup<br/>MinHash across all sources"]
        F["filter<br/>line filter, Gopher and FineWeb quality,<br/>decontamination, PII"]
        C["cap<br/>at most 1% per domain"]
        P --> D --> F --> C
    end
    O["overlap.md<br/>data/overlap.py"]
    TOK["tokenizer/train.py<br/>BPE 64k, 96k, 128k"]
    CPT["tokenizer/chars_per_token.py<br/>compare with baselines"]
    MIX["configs/mix/prototype.yaml<br/>checked by data/mix.py"]
    TR["train/launch.py<br/>nanotron + QK-norm"]
    EV["eval/run.py<br/>lm-evaluation-harness"]
    SRC --> P
    D --> O
    C --> TOK --> CPT
    C --> MIX
    TOK --> TR
    MIX --> TR
    TR -->|"checkpoints"| EV
```

Shared code lives in `src/rai/`: text normalisation and CNP masking (`text.py`), the custom datatrove
steps (`steps.py`), the tokenizer definition, special tokens and chat template (`tokenization.py`), and mix
validation (`mix.py`).

## Roadmap

The phases below are the timeline for people and resources. The technical roadmap (foundation,
data, tokenizer, evaluation, training, experiments and release, each broken into specs, with milestones
and the critical path to the first 150M run) is [docs/roadmap.md](docs/roadmap.md).

```mermaid
flowchart LR
    P1["Team<br/>by 10 Jan"] --> P2["Strategy<br/>by 20 Jan"] --> P3["Resources<br/>by 31 Jan"]
    P3 --> P4["Prototype<br/>Feb–Mar<br/>150M, 500M, 1B"] --> P5["Validation<br/>April"]
    P5 --> G{"April gate:<br/>all four hold?"}
    G -->|"yes"| A["A. Scale from scratch<br/>3B, then about 8B"]
    G -->|"no"| B["B. Adapt a larger open model<br/>with our data and evaluation"]
    G -->|"yes, with people for both"| C["C. Both"]
    classDef gate fill:#fef3c7,stroke:#d97706,color:#78350f
    class G gate
```

Direction A needs all four: on the native Romanian suite, the lower bound of the 95% paired-bootstrap
interval of our 1B minus the reference (Neurograf 560M and 1.5B, scored in our harness after the final
decay and interpolated to our size) is above −3 points; our tokenizer needs at least 20% fewer tokens than
each of Llama 3, Gemma 3 and EuroLLM-9B on the curated set (held-out Wikipedia, legal text and books); at
least 30B Romanian tokens pass the quality bar; compute is allocated. The thresholds are owned by
[ADR 0006](docs/adr/0006-prototype-mix-and-april-gate.md). More diagrams (sovereignty ladder, Gantt
timeline, size ladder, consortium, capabilities by size) are in [docs/diagrams.md](docs/diagrams.md).

## Status

As of 31 December 2026. Experiment 2 (150M vocabulary ablation on 3B tokens, 5 runs across 2 seeds on H100) is complete — `bpe-96k-ro70` is provisionally frozen (`tokenizer/frozen/bpe-96k-ro70/`, [bpb.md](reports/exp2/bpb.md)), Experiment 3 (150M Romanian share ablation: 30/40/50%) is complete (`50%` Ro wins all 3 Ro decision domains at `p_holm=0.0006`, [bpb.md](reports/exp3/bpb.md)), and Experiment 9 (150M WSD `1-sqrt` decay-to-0 + `--exclude-embed-wd` recipe test) is complete (baseline `linear` to `0.05×` + standard embed WD won 8/8 domains, [bpb.md](reports/exp9/bpb.md)). Each open item has an ID and its dependencies in the [technical roadmap](docs/roadmap.md).

| Part | State | What is left |
|---|---|---|
| Data pipeline | Runs end to end: prepare, dedup, filter, cap, overlap report; full run of 500k FineWeb-2 and 500k HPLT documents (741,476 kept, 2.53B characters); paragraph dedup (`D2`), HTML/PDF extraction (`S1`), and `char-d5` diacritic restorer (`D5`: `0.82%` DER @ `56.6k chars/s`) done | FinePDFs/FinePDFs-Edu, CulturaX, FuLG and institutional sources (`S2`–`S4`); gold-set calibration (`D1`); quality classifier (`D4`) |
| Tokenizer | Six candidates gated ([spec 001](specs/001-tokenizer-candidates/spec.md)); Experiment 2 chose `bpe-96k-ro70` ([bpb.md](reports/exp2/bpb.md)); provisionally frozen in `tokenizer/frozen/bpe-96k-ro70/` with pinned SHA256 test; `--quota-config` wired in `tokenizer/train.py` | Retrain with per-source quotas (~65% Ro web+wiki+legal+`finepdfs-edu`, ~20% En, ~10% code, ~5% maths), confirm top-2 (`96k` vs `128k`) at 500M (`X5`), final public freeze |
| Training mix | Provisional 3B-token streams built (`outputs/streams/exp2`, `exp3`); Experiment 3 (`50%` Ro) complete; shares set in `configs/mix/prototype.yaml` | `available_tokens` from experiment 1 (`S4`); licence verification (`S6`, `verified: true`); 1B mix stream (`S7`) |
| Training | End-to-end nanotron + QK-norm + WSD pipeline (`train/launch.py`, `train/run_exp2_arm.sh`, `train/run_exp3_arm.sh`, `tools/convert_nanotron_model.py` with verified bf16 logit parity); Exp 2 (5× 150M), Exp 3 (3× 150M), and Exp 9 (`1-sqrt` + `--exclude-embed-wd` vs baseline — kept baseline) completed on H100; `M5` cooldown/scaling fit, `M6` LM-head costs, `X9` recipe knobs & `3b`/`8b` `SCALE_CANDIDATES` wired | Exp 4 (diacritics), 500M confirmation (`X5`), 1B prototype (`X6`) |
| Evaluation | `ro_bpb` (`eval/bpb.py`, `eval/compare_bpb.py`), 100 grammar minimal pairs (`E3`), diacritics probe (`E8`), April gate paired-bootstrap table (`E9`), serving efficiency (`eval/efficiency.py`, `E10`), and English suites run; Neurograf 560M/1.5B, Exp 2, and Exp 3 150M BPB scored and exported to `rai-llm/rai-eval-results` | Native Romanian multiple-choice tasks (`GRILE`, `RoMath`, `WWTBM-Ro`, `E4`), private fresh questions (`E5`), OpenLLM-Ro/GMTW-Ro (`E6`), and full decontamination enablement (`E7`) |
| Cost model | `tools/costs.py` writes `cost-estimates.csv`, checked by tests | — |
| Colab | Smoke-test and baseline-evaluation notebooks | — |
| Tests | 555+ passing (`uv run pytest`), including pinned frozen-tokenizer tests, CI workflow (`F2`, `.github/workflows/ci.yml`), and `tests/test_docs_sync.py` (roadmap ↔ diagrams ↔ blueprint ↔ Space ↔ costs sync) | — |
| Licence | Apache 2.0 (`LICENSE`, `NOTICE`, CC BY-SA 4.0 notice for `eval/tokenizer/`) | — |

First numbers, from the full data run and the tokenizer gate (not April-gate results):

- **Overlap.** 500,000 documents each from FineWeb-2 and HPLT 2.0: 0.6% of characters removed as
  near-duplicates (0.3% of FineWeb-2, 1.0% of HPLT), with 2,866 clusters shared across the two
  (`outputs/full/overlap.md`). Experiment 1 repeats this on the full sources and adds CulturaX and FuLG.
- **Tokenizer.** Six BPE candidates (64k, 96k and 128k, each at 48% and 70% Romanian) scored on the
  curated held-out set (Wikipedia, books, and Wikisource legislation standing in for legal text) in the
  [gate report](reports/tokenizer/gate.md): 4.00 to 4.28 characters per token, against 3.20 for Gemma 3
  and EuroLLM-9B and 2.91 for Llama 3. Five pass the 20% bar against every baseline; 64k-ro48 misses it
  at 19.9%, and 64k-ro70 clears it by 0.7 points. Neurograf's 80k tokenizer gets 3.48 on the same set,
  but it splits space-aligned legal tables badly; with runs of spaces collapsed, our 96k and 128k
  candidates are within 2% of it and 64k is 4 to 6% behind.

Next: share the documents and contact partners by 10 January 2027, agree the strategy and gate thresholds
on 20 January, finish the resource inventory and start the EuroHPC application by 31 January, and run the
first 150M models in February. The experiments, in order, are in the
[prototype plan](docs/plan/prototype-2027.md).

## Project structure

```text
rai/
├── configs/
│   ├── smoke.yaml            # offline pipeline run on tests/fixtures
│   ├── sample.yaml           # small slice of the real sources
│   └── mix/prototype.yaml    # 1B training mix, annealing stage, tokenizer sample
├── data/
│   ├── pipeline.py           # prepare → dedup → filter → cap → overlap, on datatrove
│   ├── overlap.py            # cross-source overlap report (experiment 1)
│   ├── lexical.py            # per-source Heaps fits and lexical-signal report
│   ├── mix.py                # validate a mix, print token budgets per source
│   └── fetch_other.py        # English, code and maths samples for the tokenizer
├── tokenizer/
│   ├── train.py              # train BPE candidates
│   ├── heldout.py            # build the held-out set for the gate
│   └── chars_per_token.py    # gate report: chars per token per domain, vs baselines, with intervals
├── train/                    # nanotron configs and launch scripts
├── compute/                  # community GPU coordinator, worker, operator CLI, TorchTitan+TorchFT launcher
├── eval/
│   ├── suites.yaml           # Romanian and English suites
│   ├── run.py                # runner on lm-evaluation-harness
│   └── tasks/                # 8 Romanian lm-eval task directories
├── src/rai/                  # shared code: text, datatrove steps, tokenizer, mix
├── tools/costs.py            # H100-hours and costs → docs/inventory/cost-estimates.csv
├── notebooks/                # Colab front-ends to the scripts
├── tests/                    # pytest suite and offline fixtures
├── corpora/                  # local corpora (corpora/other/ from fetch_other.py), not committed
└── docs/                     # strategy, plan, ADRs, decision log, inventory, diagrams
```

`outputs/` (pipeline and evaluation runs), `artifacts/` (trained tokenizers) and `corpora/` are ignored by
git.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The `eval` extra adds lm-evaluation-harness and torch; `uv run --extra eval` installs it on first use.
Gated datasets and models (CulturaX, Llama 3) need their terms accepted on the Hub and a login:

```bash
hf auth login
```

## Commands

### Offline smoke test

No downloads, CPU only, a few minutes. Start here.

```bash
uv run python data/pipeline.py configs/smoke.yaml
```

```bash
uv run python tokenizer/train.py --ro "outputs/smoke/capped/*.parquet" --vocab-size 2000 --min-frequency 1 --no-heldout --out outputs/smoke/tokenizers
```

```bash
uv run pytest
```

The fixtures are a few paragraphs in many combinations, so near-duplicate removal is very high by design.

### Sample run on real sources

Streams 20,000 documents each from FineWeb-2 and HPLT 2.0 (`ron_Latn`) and downloads the GlotLID model on
first run.

```bash
uv run python data/pipeline.py configs/sample.yaml
```

```bash
cat outputs/sample/overlap.md
```

Every stage writes Parquet under the config's `output_dir` and skips tasks already done. Run some stages
only with `--stages`:

```bash
uv run python data/pipeline.py configs/sample.yaml --stages dedup filter cap overlap
```

### Tokenizer

The tokenizer trains on a sample that is 47.5% Romanian by characters; the rest is English educational
text, code and maths, in the `tokenizer_sample` shares of `configs/mix/prototype.yaml`. First fetch the
non-Romanian part. `--ro-chars` is the number of Romanian characters you will train on (96.6M in the
sample run), and the script sizes the others to match:

```bash
uv run python data/fetch_other.py --ro-chars 96.6e6
```

It streams FineWeb-Edu, FineMath and Stack-Edu code with file contents (Common Pile's
`stackv2_edu_filtered`, files under a permissive licence only), and writes `corpora/other/<name>/` with `train.parquet`, a held-out
`heldout.jsonl` and a `manifest.json` that records the dataset, licence, seed and sizes. To set sizes
directly, pass `--chars code=3e7` and so on. The tokenizer candidates of spec 001 were trained with
permissively licensed Python from codeparrot-clean in place of Stack-Edu, and their manifests say so.

For the 150M runs (experiment 2), the non-Romanian part at training volume, about 1.8B tokens:

```bash
uv run python data/fetch_other.py --chars en_edu=4.6e9 code=2.05e9 maths=1.03e9 --out corpora/other_150m
```

Build the held-out set first ([specs/001-tokenizer-candidates](specs/001-tokenizer-candidates/quickstart.md)):
Wikipedia and Wikisource go to `eval/tokenizer/` (committed, CC BY-SA), legal, web and English text to
`artifacts/heldout/`. None of it is used for training. The config lists the download commands.

```bash
uv run python tokenizer/heldout.py configs/tokenizer/heldout.yaml
```

Train the six candidates (three sizes, 47.5% and 70% Romanian), named `bpe-<size>k-ro<share>`, each with a
`manifest.json`. The Romanian part passes a script, language-ID and stop-word filter, and held-out text is
kept out of the sample.

```bash
uv run python tokenizer/train.py --ro "outputs/sample/capped/*.parquet" --other "corpora/other/*/train.parquet" --vocab-size 64000 96000 128000 --ro-share 0.475 0.7 --heldout eval/tokenizer artifacts/heldout --out artifacts/tokenizers
```

Then the gate report against Llama 3, Gemma 3 and EuroLLM-9B (the default baselines; gated ones need
`hf auth login`): at least 20% fewer tokens than each on the curated set (wiki, legal, books), with 95%
paired-bootstrap intervals; web and English are reported, not gated.

```bash
uv run python tokenizer/chars_per_token.py --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" "legal=eval/tokenizer/legal.jsonl" "web=artifacts/heldout/web.jsonl" "en=artifacts/heldout/en.jsonl" --tokenizer "artifacts/tokenizers/bpe-*-ro*" --json reports/tokenizer/gate.json --markdown reports/tokenizer/gate.md
```

`--ro-share` defaults to 0.475. All shares use one character budget, `--max-chars` (default 1e9) or
less: the script lowers it to the largest budget every share can fill and records it in each manifest.
Exactly one of `--heldout DIR...` and `--no-heldout` (smoke runs only) is required. Without `--other`
the tokenizer trains on Romanian only and is named `...-ro100`. The 128 special tokens (chat, tools, reasoning, code infilling, vision placeholders and
a reserved block) have fixed IDs pinned by `tests/test_tokenizer.py`: changing them after the freeze breaks
every checkpoint.

### Training mix

```bash
uv run python data/mix.py configs/mix/prototype.yaml
```

Prints the Romanian share per stage and token budgets per source. Once a source has `available_tokens`, it
also prints how many passes the mix makes over it and flags more than four.

### Evaluation

```bash
uv run python eval/run.py --model HuggingFaceTB/SmolLM3-3B --suite english_base --dry-run
```

```bash
uv run --extra eval python eval/run.py --model HuggingFaceTB/SmolLM3-3B --suite english_base
```

`--dry-run` prints the lm-eval commands. `--kind instruct` applies the chat template and adds
instruct-only tasks. `--limit N` caps each task at N examples to check that a model loads; such scores are
not comparable and are never reported. HumanEval runs generated code, so run it on a disposable machine
such as Colab. Results go to `outputs/eval/<model>/<task>/`. Details: [eval/README.md](eval/README.md).

### Cost estimates

```bash
uv run python tools/costs.py
```

```bash
uv run pytest tests/test_costs.py
```

H100-hours are 6 × parameters × tokens at 40% of an H100's peak (12% for 150M runs, which are
overhead-bound), before 20–50% for restarts. The CSV is
the only place cost figures are set; the docs quote it.

### Scaling up

Each stage is a datatrove `LocalPipelineExecutor`. On the cluster, swap in `SlurmPipelineExecutor` and raise
`tasks` in the config; the stages and outputs stay the same.

## Google Colab

The notebooks clone the repository, run `uv sync --frozen` and call the same commands as above, so nothing
needs installing locally.

| Notebook | Runtime | What it does |
|---|---|---|
| [smoke.ipynb](notebooks/smoke.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pax-k/rai/blob/main/notebooks/smoke.ipynb) | CPU | Pipeline on the fixtures, a tiny tokenizer, the test suite |
| [eval_baseline.ipynb](notebooks/eval_baseline.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pax-k/rai/blob/main/notebooks/eval_baseline.ipynb) | GPU: T4 up to ~1.7B, L4 for 3B, A100 for 8B | Scores a Hub model or checkpoint with `eval/run.py` |

- Set `REF` in the setup cell to run a branch or commit other than `main`.
- Add a Hugging Face token as a Colab secret named `HF_TOKEN`, never in a cell.
- The Colab disk is wiped when the session ends: use the Drive cell, or push results to the Hub.

Colab suits onboarding, evaluation and tokenizer work. Training past toy size and full-corpus processing
run on the cluster. More in [notebooks/README.md](notebooks/README.md).

## Documentation

`docs/` is the source of truth for the plan and every decision. Index: [docs/README.md](docs/README.md).

| Document | What |
|---|---|
| [overview.md](docs/overview.md) | The story so far, in plain English |
| [strategy.md](docs/strategy.md) | Full strategy: scaling, costs, capabilities, post-training, governance, risks |
| [architecture-benchmark.md](docs/architecture-benchmark.md) | 1B/3B/8B architecture benchmark vs. top open models, scientific papers, `X9` ablations and `U2` scale-up checklist |
| [inference-infrastructure.md](docs/inference-infrastructure.md) | Inference serving architecture, KV-cache sizing across 150M–8B, AI gateway comparison, and live `150m-base` runbook ([deploy/README.md](deploy/README.md), [ADR 0009](docs/adr/0009-inference-infrastructure.md)) |
| [compute-network.md](docs/compute-network.md) | Community GPU compute network: Ubuntu 24.04 VPS provisioning, Tailscale ACLs, sole-operator CLI, Docker worker onboarding, and `torchft` + `torchtitan` DiLoCo ([plan](docs/plan/community-compute.md), [ADR 0010](docs/adr/0010-community-compute-and-diloco.md)) |
| [roadmap.md](docs/roadmap.md) | Technical roadmap: phases, specs, milestones and the critical path |
| [plan/prototype-2027.md](docs/plan/prototype-2027.md) | Prototype plan: six workstreams, nine experiments, the April validation |
| [adr/](docs/adr/README.md) | One architecture decision record per choice (0001–0010) |
| [decisions/log.md](docs/decisions/log.md) | Every decision with the options weighed, the evidence and what would reopen it |
| [decisions/sources.md](docs/decisions/sources.md) | Sources behind the decision log |
| [diagrams.md](docs/diagrams.md) | End-to-end master blueprint (executive + granular per-ID) and all architecture/timeline diagrams, in Mermaid |
| [blueprint.html](docs/blueprint.html) | Offline interactive end-to-end blueprint (executive view, clickable per-ID dependency map, live cost & data supply calculator) |
| [inventory/](docs/inventory/README.md) | Data sources, compute, funding, partners and cost estimates, as CSV |
| [team/contributor-profile.md](docs/team/contributor-profile.md) | Template for introducing yourself to the team |
| [eval/README.md](eval/README.md), [notebooks/README.md](notebooks/README.md), [train/README.md](train/README.md) | Component notes |

## Artifacts

Shareable views of the docs on claude.ai. They mirror the repository: change `docs/` first, then refresh
the view. Each link opens only for the people it has been shared with.

| Artifact | Mirrors |
|---|---|
| [Strategy proposal](https://claude.ai/artifact/L6WwfS6n7CrJYr2j6geP1K) | [strategy.md](docs/strategy.md) |
| [Slide deck](https://claude.ai/artifact/K3xh3B497NbN6uBqQUEcoy) | [strategy.md](docs/strategy.md), [diagrams.md](docs/diagrams.md) |
| [Whiteboard](https://claude.ai/artifact/CmaRFqT23AXhiV6n3t8dHB) | [strategy.md](docs/strategy.md), [diagrams.md](docs/diagrams.md) |
| [The story so far](https://claude.ai/artifact/A8qrGv9paUCbrTQq9e5vsD) | [overview.md](docs/overview.md) |
| [Prototype plan, February to April](https://claude.ai/artifact/PE4kyRCmiFxL71gRoLoeZU) | [plan/prototype-2027.md](docs/plan/prototype-2027.md) |
| [Decision log](https://claude.ai/artifact/9g1b1V9ybk9DnMmbALKjiX) | [decisions/log.md](docs/decisions/log.md), [decisions/sources.md](docs/decisions/sources.md) |
| [Resource inventory](https://claude.ai/artifact/LqWueY79mwGqnAZSC6QUQF) | [inventory/](docs/inventory/README.md) (its Team tab stays out of git: personal data) |
| [Introduction and contributor template](https://claude.ai/artifact/AxDwUvp1c5Z8U3cug3JNCx) | [team/contributor-profile.md](docs/team/contributor-profile.md) |

## Contributing

- Introduce yourself with the [contributor profile](docs/team/contributor-profile.md); filled profiles stay
  outside the repository.
- A decision changes in `docs/` first: the ADR or the decision log, then any artifact that mirrors it.
- A new stage, experiment, evaluation task or training config starts with Spec Kit (`/speckit-specify`, then
  plan, tasks, analyze, implement, converge), checked against the
  [constitution](.specify/memory/constitution.md); specs go in `specs/` ([ADR 0008](docs/adr/0008-development-process.md)).
- Cost figures change only in `tools/costs.py`; regenerate the CSV and run its test.
- Every run's config, seed, data version and commit are recorded in this repository.
- Commit notebooks without outputs (`tests/test_notebooks.py` checks): `uvx nbstripout notebooks/*.ipynb`.
- Never strip case or diacritics, and never change a special-token ID once the tokenizer is frozen.
