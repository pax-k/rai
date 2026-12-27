# eval/

lm-evaluation-harness with Romanian tasks added (GRILE, RoMath, WWTBM-Ro), bits per byte on
held-out text, diacritic accuracy on generated text, and the fresh question set.

`eval/tokenizer/` holds the curated texts for `tokenizer/chars_per_token.py`
(legal text and Wikipedia, never used for tokenizer training).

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

On Colab: [notebooks/eval_baseline.ipynb](../notebooks/eval_baseline.ipynb) (GPU runtime; a T4 up to about 1.7B,
an L4 for 3B, an A100 for 8B).
