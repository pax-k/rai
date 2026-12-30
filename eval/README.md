# eval/

lm-evaluation-harness with Romanian tasks added (GRILE, RoMath, WWTBM-Ro), bits per byte on
held-out text, a 100-item grammar minimal-pair probe, diacritic accuracy on generated text, and the
fresh question set.

`eval/tokenizer/` holds the committed part of the tokenizer's held-out set for
`tokenizer/chars_per_token.py`: Wikipedia, legal text and Wikisource books (CC BY-SA), built by `tokenizer/heldout.py`
and never used for tokenizer training. Web and English held-out text stays in `artifacts/heldout/`. The April gate's 20% tokenizer
condition is measured on Wikipedia, legal text and books pooled; web and English text are reported, not
gated for token reduction, though a round-trip failure or lost diacritic on any domain fails a candidate (the 20% bar is ADR 0006's;
the round-trip and diacritic conditions are specs/001-tokenizer-candidates, research R5).

## Running

`run.py` scores a model on one or more suites from `suites.yaml`, with the same settings for every model
(ADR 0003). The `eval` extra installs lm-evaluation-harness with its Hugging Face backend (torch, accelerate).

```bash
uv run python eval/run.py --model HuggingFaceTB/SmolLM3-3B --suite english_base --dry-run
uv run --extra eval python eval/run.py --model HuggingFaceTB/SmolLM3-3B --suite english_base
uv run --extra eval python eval/run.py --model HuggingFaceTB/SmolLM3-3B --suite english_base --limit 50
```

- `--kind instruct` applies the chat template and adds instruct-only tasks (`english_instruct`).
- `--limit N` caps each task at N examples (a fraction below 1 takes that share). Use it to check that a model
  and the tasks load; limited scores are not comparable with full runs and are never reported.
- HumanEval executes generated code: `run.py` passes `--confirm_run_unsafe_code` and sets `HF_ALLOW_CODE_EVAL=1`
  for that task only. Run it on a disposable machine, such as Colab.
- Results go to `outputs/eval/<model>/<task>/`.

## Comparing models

Rules from ADR 0003:

- Compare models with a paired bootstrap over items and report 95% intervals.
- Score base models after the final learning-rate decay (end of run or a cooldown branch), never at a
  mid-plateau checkpoint.
- For multiple-choice tasks compared across tokenizers, divide the answer's summed log-likelihood by its
  UTF-8 bytes (byte-normalised), not by its tokens.
- Report WWTBM-Ro as Global, Romanian-context and per topic.
- Judge 150M runs on bits per byte per domain (web, Wikipedia, legal) and the grammar probe, not on
  knowledge benchmarks.

## Serving efficiency & KV-cache benchmark (`E10`)

`efficiency.py` measures `batch=1` and `batch=N` TTFT, TPOT, `tok/s`, tokenizer-adjusted Romanian `words/s`, peak VRAM, and analytic KV-cache / tokenizer–SWA co-design savings:

```bash
uv run python eval/efficiency.py --shape 150m 1b 3b-deep 8b --seq-lens 4096 8192 --batch-sizes 1 16 --out outputs/eval/efficiency_analytic
uv run --extra eval python eval/efficiency.py --model artifacts/models/exp2/150m-bpe-96k-ro70-s0 --seq-lens 512 4096 --batch-sizes 1 16 --out outputs/eval/efficiency_150m
```

On Colab: [notebooks/eval_baseline.ipynb](../notebooks/eval_baseline.ipynb) (GPU runtime; a T4 up to about 1.7B,
an L4 for 3B, an A100 for 8B).
