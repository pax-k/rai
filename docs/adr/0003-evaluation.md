# ADR 0003: One evaluation harness, Romanian and English suites

Status: proposed (for 20 January 2027)

## Decision
Score every model, ours and the baselines, with **lm-evaluation-harness**, one setting per task and
no published numbers (`eval/suites.yaml`, `eval/run.py`):

- **Romanian:** GRILE, RoMath, WWTBM-Ro, about 200 fresh questions, bits per byte on held-out text,
  a 100-item grammar minimal-pair probe, the OpenLLM-Ro suite; GMTW-Ro for instruct versions. Native
  sets weigh more than translated ones. WWTBM-Ro is reported as Global, Romanian-context and per topic
  ([Neurograf, Table 13 and Section 5.5](https://arxiv.org/abs/2610.13134)).
- **English, for comparison with SmolLM3, Gemma 4 and Ministral 3 at the same size:** MMLU-Pro,
  GSM8K, HumanEval, plus HellaSwag and ARC-Challenge, which still give signal at 1B. IFEval for
  instruct versions.
- Outside the harness: diacritic accuracy on generated text; characters per token.
- Only full runs are reported. `eval/run.py --limit` is for checking that a model and the tasks load.
- Every model comparison uses a paired bootstrap over items and reports 95% intervals.
- Base models are scored after the final learning-rate decay (end of run or a cooldown branch), never
  at a mid-plateau checkpoint.
- Multiple-choice tasks compared across tokenizers use byte-normalised continuation log-likelihood: the
  summed log-likelihood of the answer divided by its UTF-8 bytes, not per-token normalisation.
- Knowledge benchmarks are not used to judge 150M runs. 150M decisions use bits per byte per domain
  (web, Wikipedia, legal) and the grammar probe.
- Baselines up to about 8B fit on one GPU, so they can be scored before the allocation, including on
  Colab ([notebooks/eval_baseline.ipynb](../../notebooks/eval_baseline.ipynb)).

## Why
Published Romanian results use different protocols (Neurograf vs RoLlama2), so only a shared harness
gives a fair comparison. The English suite shows where we trail same-size models, stated plainly.

Neurograf's evaluation shows why the rules above are needed
([Neurograf, Sections 5.2–5.7](https://arxiv.org/abs/2610.13134)):

- Tens to more than one hundred WWTBM answers change between adjacent checkpoints (Section 5.6), so a
  mid-plateau score is noise; the decay settles them.
- Token-normalised scores depend on the tokenizer: the same answer has a different number of tokens in
  each model. Neurograf switched to byte normalisation to compare models with different tokenizers
  (Section 5.7).
- The 160M model stays near 36% on WWTBM, against 25% chance (Section 5.3), too close to chance to
  separate runs. Grammar preference appears early, even at 160M, and gains little beyond the
  billion-parameter range (Section 5.2), so the probe is a cheap check for small runs.
- On 1,000 questions the 95% interval is about ±3 points (Table 13); a paired bootstrap over the
  same items is tighter than comparing two separate intervals.

## Open items
- Add the Romanian task configs under `eval/tasks/`, after checking each dataset's licence.
- Build the 100-item grammar probe (`ro_grammar_pairs`): a shared prefix with a correct and an
  incorrect continuation, scored by log-likelihood.
- Export each Romanian task's items to `eval/decontam/` (question, options and answer per item) so the
  pipeline's decontamination step reads them (ADR 0001); weigh fresh items most.
