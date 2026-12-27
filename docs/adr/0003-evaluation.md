# ADR 0003: One evaluation harness, Romanian and English suites

Status: proposed (for 20 January 2027)

## Decision
Score every model, ours and the baselines, with **lm-evaluation-harness**, one setting per task and
no published numbers (`eval/suites.yaml`, `eval/run.py`):

- **Romanian:** GRILE, RoMath, WWTBM-Ro, about 200 fresh questions, bits per byte on held-out text,
  the OpenLLM-Ro suite; GMTW-Ro for instruct versions. Native sets weigh more than translated ones.
- **English, for comparison with SmolLM3, Gemma 4 and Ministral 3 at the same size:** MMLU-Pro,
  GSM8K, HumanEval, plus HellaSwag and ARC-Challenge, which still give signal at 1B. IFEval for
  instruct versions.
- Outside the harness: diacritic accuracy on generated text; characters per token.
- Only full runs are reported. `eval/run.py --limit` is for checking that a model and the tasks load.
- Baselines up to about 8B fit on one GPU, so they can be scored before the allocation, including on
  Colab ([notebooks/eval_baseline.ipynb](../../notebooks/eval_baseline.ipynb)).

## Why
Published Romanian results use different protocols (Neurograf vs RoLlama2), so only a shared harness
gives a fair comparison. The English suite shows where we trail same-size models, stated plainly.

## Open items
- Add the Romanian task configs under `eval/tasks/`, after checking each dataset's licence.
- Check n-gram overlap between benchmarks and training data; weigh fresh items most.
