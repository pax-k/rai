# ro-llm

A Romanian language model from scratch: data pipeline, tokenizer, training and evaluation,
all reproducible from this repository. The plan and resources start at [docs/README.md](docs/README.md);
decisions are recorded in [docs/adr](docs/adr).

## Layout

| Path | What |
|---|---|
| `data/` | datatrove pipeline (`pipeline.py`), cross-source overlap report (`overlap.py`), mix budgets (`mix.py`) |
| `tokenizer/` | tokenizer training (`train.py`) and comparison (`chars_per_token.py`) |
| `train/` | training configs and launch scripts (next) |
| `eval/` | suites (`suites.yaml`) and runner (`run.py`) on lm-evaluation-harness; Romanian task configs go in `eval/tasks/` |
| `configs/` | pipeline configs: `sample.yaml` (real sources, small slice), `smoke.yaml` (offline fixtures); training mixes in `mix/` |
| `src/rollm/` | shared code: normalisation and CNP masking, datatrove steps, tokenizer definition, special tokens and chat template, mix validation |
| `docs/` | strategy, prototype plan, decision log, resource inventory (CSV) and ADRs in `docs/adr/`; index in `docs/README.md` |
| `notebooks/` | Colab front-ends to the scripts: offline smoke test (CPU) and baseline evaluation (GPU); see `notebooks/README.md` |
| `tools/` | `costs.py`: H100-hour and cost estimates, written to `docs/inventory/cost-estimates.csv` |

## Setup

```bash
uv sync
```

No local machine? The [Colab notebooks](notebooks/README.md) clone the repo and run the same commands:
[smoke.ipynb](notebooks/smoke.ipynb) (CPU) for the smoke test below, [eval_baseline.ipynb](notebooks/eval_baseline.ipynb)
(GPU) for evaluation. Colab suits onboarding, evaluation and tokenizer work; training past toy size runs on the cluster.

## Offline smoke test (no downloads)

```bash
uv run python data/pipeline.py configs/smoke.yaml
uv run python tokenizer/train.py --ro "outputs/smoke/filtered/*.parquet" --vocab-size 2000 --min-frequency 1 --out outputs/smoke/tokenizers
uv run pytest
```

The fixtures are a few paragraphs in many combinations, so near-duplicate removal is very high by design.

## Sample run on real sources

Streams 20k documents each from FineWeb-2 and HPLT 2.0 (`ron_Latn`) and downloads the GlotLID model on first run.

```bash
uv run python data/pipeline.py configs/sample.yaml
cat outputs/sample/overlap.md
```

Then train the candidates and compare them. Put curated evaluation text in `eval/tokenizer/`.
Llama 3 is gated: accept its licence on the Hub and run `hf auth login` first.

```bash
uv run python tokenizer/train.py --ro "outputs/sample/filtered/*.parquet" --vocab-size 64000 96000 128000 --out artifacts/tokenizers
```

```bash
uv run python tokenizer/chars_per_token.py --texts "eval/tokenizer/**/*.txt" --tokenizer artifacts/tokenizers/bpe-64k artifacts/tokenizers/bpe-96k artifacts/tokenizers/bpe-128k meta-llama/Meta-Llama-3-8B
```

For the 45–50% Romanian tokenizer sample, pass the non-Romanian share with `--other` (`--ro-share` defaults to 0.475).

## Training mix

`configs/mix/prototype.yaml` sets the 1B mix (about 40% Romanian, the rest English educational text,
code and maths), a later annealing stage, and the tokenizer sample (47.5% Romanian), with each source's licence.

```bash
uv run python data/mix.py configs/mix/prototype.yaml
```

## Tokenizer special tokens

128 special tokens with fixed IDs: chat (ChatML), tools, reasoning, code infilling, vision placeholders
and a reserved block. See ADR 0002. `tests/test_tokenizer.py` pins the IDs; changing them after the
freeze breaks every checkpoint.

## Evaluation

Romanian and English suites, same harness and settings for every model (ADR 0003). Romanian tasks are
still `todo` and are skipped until their configs are added.

```bash
uv run python eval/run.py --model HuggingFaceTB/SmolLM3-3B --suite english_base --dry-run   # prints the commands
uv run --extra eval python eval/run.py --model HuggingFaceTB/SmolLM3-3B --suite english_base      # installs lm-eval and torch, then runs
```

`--limit N` caps each task at N examples for a quick check; such scores are not comparable and are never reported.
A single GPU is enough for baselines up to about 8B: [notebooks/eval_baseline.ipynb](notebooks/eval_baseline.ipynb)
runs this on Colab.

## Scaling up

Each stage is a datatrove `LocalPipelineExecutor`. On the cluster, swap in `SlurmPipelineExecutor`
and raise `tasks` in the config. The stages and outputs stay the same.
