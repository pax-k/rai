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
- Outside the harness: diacritic accuracy on generated text (`DER`, `WDER`, **sentence-level accuracy** `sentence_accuracy` to catch context-sensitive single-word errors like *fata* vs *fața*, `CER`, plus a paired diacritics vs. plain-ASCII robustness probe on non-ambiguous prompts — never static embedding cosine similarity on ambiguous pairs like `fata`/`fată`, which conflates distinct forms and is non-comparable across tokenizers); characters per token; and **serving efficiency** (`eval/efficiency.py`, `E10`: `batch=1` and `batch=16` TTFT, TPOT, `tok/s`, tokenizer-adjusted `ro_words/s`, peak VRAM, and analytic KV-cache footprint at 512–32k).
- Only full runs are reported. `eval/run.py --limit` is for checking that a model and the tasks load.
- Every model comparison uses a paired bootstrap over items and reports 95% intervals.
- Base models are scored after the final learning-rate decay (end of run or a cooldown branch), never
  at a mid-plateau checkpoint.
- Multiple-choice tasks compared across tokenizers use byte-normalised continuation log-likelihood: the
  summed log-likelihood of the answer divided by its UTF-8 bytes, not per-token normalisation.
- Minimal-pair grammar probes (`ro_grammar_pairs`) include counterbalanced pairs (inverting the
  grammatical context so each form alternates as the correct continuation) and report raw
  log-likelihood, byte-normalised log-likelihood and the preference flip rate between the two
  ([Ueda et al., LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.1410/)).
- Generative Romanian math and QA tasks (`romath`, `openllm_ro` / `ro_gsm8k`) separate **answer
  extraction**, **normalisation** and **final comparison**; keep the original strict score for
  comparability and report format-normalised scores separately (Romanian thousand separators `.`,
  decimal comma `,`, percentages, currencies/units, dates/times, spelled-out numbers and
  cedilla `ş/ţ` vs. comma-below `ș/ț`), with a regression test for every confirmed parser bug.
- Every new evaluation task includes **evaluator negative controls** (trivial baselines such as
  constant, irrelevant or always-refuse outputs) to verify the scorer cannot be gamed.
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
- Partial (`E4`–`E6`): task YAML scaffolds and Romanian numerical/format normalisers are in place under `eval/tasks/` (8 task directories); dataset licence checks (`GRILE`, `RoMath`, `WWTBM-Ro`) and private fresh-set authoring (`E5`) remain pending. Check reuse of Apache-2.0 task plugins from `Romanian-AI-Initiative/evaluation` (G4) where aligned.
- Done (`E3`): 100-item grammar minimal-pair probe (`eval/tasks/ro_grammar_pairs/`), with counterbalanced pairs, phenomenon tags, raw vs. byte-normalised log-likelihood, preference flip rate, and negative-control validators.
- Partial (`E7`): `eval/export_decontam.py` (per-field `question`/`solution`/`answer` export) and the diacritic-folded matching channel in `src/rai/steps.py` are implemented; full export to `eval/decontam/` and enabling in 1B pipeline configs waits on `E4`/`E5`. Weigh fresh items most.
- For post-training / instruct releases (roadmap `U4`), add two-axis Safety & Robustness evaluation
  (Security × Task Utility, Secure Task Completion Rate, multi-seed consistency and always-refuse /
  irrelevant negative controls, e.g. `rai-eval-sec` / `ro_injection`), and adopt a domain-evaluation
  pattern modelled on [RO-FIN-LLM](https://www.mdpi.com/2079-8954/14/3/244) (closed-book vs. RAG,
  legal source citations, validity dates, expert rubrics) for 1B-instruct / 3B+ regulated domains.
- For 150M BPB leaderboard comparability (`X7`), add [RoBaseLM-S/M](https://doi.org/10.3390/ai7020061)
  (125M/260M, 4.3B tokens) to `eval/bpb.py` once weights are publicly hosted on the Hub (never
  citing published paper perplexity).
