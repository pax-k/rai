# Rai Constitution

Status: proposed (for 20 January 2027), with [ADR 0008](../../docs/adr/0008-development-process.md).

These rules govern every Spec Kit spec, plan and task in this repository, and every change made
without one. Each rule is already stated in the README or an ADR; this file collects them so that
`/speckit-plan` and `/speckit-analyze` can check work against them. Where a rule names an ADR, the
ADR holds the detail and wins over this summary.

## Core Principles

### I. The repository is the source of truth; decisions change in `docs/` first

- A decision changes in its ADR (`docs/adr/`) or in the decision log (`docs/decisions/log.md`) before
  any code, config, spec or claude.ai artifact that depends on it.
- A spec or plan under `specs/` never overrides an ADR. A plan that needs a different decision MUST
  list the ADR change as its first task, and the change waits for the team's agreement.
- claude.ai artifacts are views of `docs/`. They are refreshed after the repository, never edited
  first.
- Cost and H100-hour figures are set only in `tools/costs.py`, which writes
  `docs/inventory/cost-estimates.csv`; docs, specs and plans quote the CSV.

Rationale: one record of what was decided and why, which a newcomer can trust.

### II. Romanian text is kept as written

- Normalisation is Unicode NFC, then cedilla ş/ţ/Ş/Ţ to comma-below ș/ț/Ș/Ț (ADR 0002). No step
  lowercases text, strips diacritics or folds them, in the data, the tokenizer or evaluation.
- Diacritic rate and other text signals are recorded as metadata, not used as hard cuts, unless an
  ADR says otherwise (ADR 0001).

Rationale: case and diacritics carry meaning in Romanian, and a stripped corpus cannot be restored
cheaply.

### III. The tokenizer contract is frozen once released

- The 128 special tokens keep the IDs pinned by `tests/test_tokenizer.py`. No change to them, their
  order or the chat template after the tokenizer freeze (ADR 0002).
- Changing the vocabulary after the freeze is a new tokenizer, with a new ADR, never an edit.

Rationale: every checkpoint depends on these IDs; changing one breaks them all.

### IV. Personal data and evaluation sets stay protected

- CNPs are masked in the prepare stage, before any later output (including `removed/`) is written
  (ADR 0001). Only codes that pass the date, county and checksum checks are masked.
- Training data is decontaminated against the evaluation sets before a mix is frozen (ADR 0001).
- The fresh question set and working outputs stay private; personal data and the team list never go
  on the Hub (ADR 0007). Filled contributor profiles stay outside the repository.
- Secrets (Hugging Face tokens, API keys) never go in code, configs, notebooks, specs or plans.

Rationale: personal data in a released model cannot be withdrawn, and a leaked benchmark no longer
measures anything.

### V. Every source has a recorded licence

- Each source in a mix config records its licence; `rai.mix.validate` rejects one without it.
- `verified: false` blocks release, not experiments: a source is verified before anything trained on
  it is published (ADR 0006, ADR 0007).

Rationale: the model is meant to be released under Apache 2.0, which only holds if the data allows it.

### VI. Runs are reproducible from the repository

- Every pipeline, training and evaluation run records its config, seed, data version and commit in
  this repository.
- Configs live in `configs/` or `train/`; scripts read them rather than hard-code settings.
- Commands in specs and docs use `uv run`, against the locked environment in `uv.lock`.

Rationale: April-gate results must be rebuilt and checked by others.

### VII. Comparisons are fair and reported with their uncertainty

- Every model, ours and the baselines, is scored in one harness with the same settings (ADR 0003).
- Base models are scored after the final learning-rate decay, never at a mid-plateau checkpoint.
- Comparisons carry a 95% paired-bootstrap interval over items; multiple-choice scores across
  tokenizers are byte-normalised.
- Scores run with `--limit` are for checking that a model loads; they are never reported.
- Gate thresholds are set in ADR 0006 before the results are seen, and are not moved to fit them.

Rationale: the April gate decides months of compute; a biased comparison decides it wrongly.

### VIII. Tested, then property-tested where a rule holds for every input

- `uv run pytest` passes before a change is committed; the suite runs offline on `tests/fixtures/`.
- A rule that must hold for every input (CNP masking, normalisation, mix validation, special-token
  IDs, decontamination) is checked with Hypothesis property tests as well as examples.
- A bug fix adds a test that fails without it.
- Notebooks are committed without outputs (`tests/test_notebooks.py`).

Rationale: Python has no proof tool, so property tests are the strongest check available for the
rules that protect privacy and checkpoints.

## Scope and simplicity

- Prototype work (February to April 2027) follows `docs/plan/prototype-2027.md`. A spec for an
  experiment names the experiment number, the decision it informs, its metric, its H100-hour budget
  from `cost-estimates.csv`, and what counts as pass or fail.
- Shared code goes in `src/rai/`; stage scripts in `data/`, `tokenizer/`, `train/`, `eval/` and
  `tools/` stay thin front-ends to it.
- New dependencies are added with `uv add` and justified in the plan. Prefer the frameworks the ADRs
  chose (datatrove, tokenizers, nanotron, lm-evaluation-harness) to new ones.

## Development workflow

- Use Spec Kit (`/speckit-specify` → `/speckit-clarify` → `/speckit-plan` → `/speckit-tasks` →
  `/speckit-analyze` → `/speckit-implement` → `/speckit-converge`) for a change that adds a stage,
  an experiment, an evaluation task or a training config. A typo, a doc fix or a one-file change
  does not need a spec.
- Feature directories in `specs/` are committed and kept as a dated record ("flow-forward"): a later
  change gets a new directory that links the one it supersedes. Lasting decisions move into an ADR
  or the decision log; the spec links to them.
- `/speckit-analyze` runs before `/speckit-implement`; `/speckit-converge` runs until it reports
  `Converged`. A plan's Constitution Check lists any rule above that the plan cannot meet, and why.

## Governance

- This constitution is proposed with ADR 0008 and takes effect when the team adopts it. Until then it
  guides contributors and agents but binds no one.
- An amendment changes this file and, where it changes a decision, the ADR or decision log in the
  same commit. Versions follow semantic versioning: MAJOR removes or redefines a principle, MINOR
  adds one or materially expands it, PATCH clarifies wording.
- Reviewers check a change against these principles; `/speckit-analyze` checks specs, plans and tasks
  against them.

**Version**: 0.1.0 | **Ratified**: TODO(RATIFICATION_DATE): on adoption, expected 2027-01-20 | **Last Amended**: 2026-12-27
