Custom lm-evaluation-harness task configs for the Romanian sets (one YAML per task;
see the harness's task guide). `eval/run.py` passes this folder with `--include_path`
once it holds task files.

Requirements for every task added here (ADR 0003):

- **Licence verified first:** record the dataset's licence and reuse terms before adding a task.
- **Evaluator negative controls:** include a sanity test with trivial baselines (constant,
  irrelevant or always-refuse outputs) to verify the scorer cannot be gamed.
- **Romanian generative formatting (`romath`, `openllm_ro` / `ro_gsm8k`):** document answer
  extraction, normalisation and final comparison separately; keep the original strict score for
  comparability and report format-normalised scores alongside it, with regression tests for
  Romanian formats (`.` thousand separators, `,` decimals, percentages, currencies/units,
  dates/times, spelled-out numbers, `ş/ţ` vs. `ș/ț`).
- **Minimal pairs (`ro_grammar_pairs`):** use counterbalanced pairs and report raw log-likelihood,
  byte-normalised log-likelihood and preference flip rate.
- **Reuse where aligned:** check whether an Apache-2.0 task plugin from
  `Romanian-AI-Initiative/evaluation` (G4) can be reused or kept compatible.
