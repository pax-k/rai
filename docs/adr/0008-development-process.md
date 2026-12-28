# ADR 0008: Development process: Spec Kit and property tests

Status: proposed (for 20 January 2027)

## Decision
Plan and build each bounded change with **Spec Kit** ([github/spec-kit](https://github.com/github/spec-kit),
MIT), governed by a **constitution** that collects the rules this repository already follows. Check the rules
that must hold for every input with **Hypothesis** property tests. Do not adopt PDD Kit.

- **Installed for Claude Code**, with the skills invoked only by hand
  (`specify init --here --integration claude --script sh --integration-options="--no-model-invocation"`,
  Specify CLI 1.5.0). It adds `.specify/` (constitution, templates, scripts) and
  `.claude/skills/speckit-*/`. Other agents can be added with `specify integration install <key>`.
- **Constitution:** [`.specify/memory/constitution.md`](../../.specify/memory/constitution.md). Each principle
  restates a rule from the README or an ADR, and the ADR wins where they differ: `docs/` first; Romanian
  text kept as written; frozen special-token IDs; CNP masking, decontamination and private evaluation sets;
  recorded licences; reproducible runs; fair comparisons with intervals; property tests.
- **When to use it:** a change that adds a stage, an experiment, an evaluation task or a training config.
  The flow is `/speckit-specify` → `/speckit-clarify` → `/speckit-plan` → `/speckit-tasks` →
  `/speckit-analyze` → `/speckit-implement` → `/speckit-converge`, repeating the last two until
  convergence reports `Converged`. A typo, a doc fix or a one-file change needs no spec.
- **Specs are a dated record, ADRs the lasting one.** `specs/NNN-name/` directories are committed and not
  rewritten after delivery ("flow-forward"); a later change gets a new directory that links the one it
  supersedes. A spec never overrides an ADR: a plan that needs a different decision changes the ADR first.
- **Spec template shaped like our experiments:**
  [`.specify/templates/overrides/spec-template.md`](../../.specify/templates/overrides/spec-template.md)
  adds the workstream, the ADRs relied on, and for experiments the hypothesis, the decision informed, the
  metric, the pass/fail rule, the H100-hour budget and the run manifest, mirroring the experiment table in
  the [prototype plan](../plan/prototype-2027.md). It also adds invariants and data licences.
- **Property tests:** [Hypothesis](https://hypothesis.readthedocs.io/) in the `dev` group, for CNP masking,
  normalisation and diacritic counts, line filtering, canonical URLs, mix validation, decontamination and
  the special-token IDs (`tests/test_properties_*.py`). They run with the rest of `uv run pytest`.
- **Roadmap:** [docs/roadmap.md](../roadmap.md) lists every planned spec by phase, with its
  dependencies and status, and links each spec directory once it exists. Work done before Spec Kit is
  recorded in [specs/000-foundation](../../specs/000-foundation/spec.md). The first specs on the
  critical path are the shared run manifest, the `train/` nanotron scaffold, tokenized shards, the
  launcher, checkpoint conversion, evaluation provenance with per-item logs and the `ro_bpb` evaluator; the eight Romanian evaluation tasks and
  diacritic restoration for experiment 4 follow.

## Why
- The prototype has six workstreams converging on one gate. A written spec, plan and task list per change
  lets owners review intent before code, and `/speckit-analyze` and `/speckit-converge` check the work
  against it, which a chat with an agent alone does not leave behind.
- Spec Kit is agent-neutral (about 40 integrations), runs offline from assets bundled in the CLI, and needs
  only Python and `uv`, which the project already uses. It adds files but does not change our code or docs.
- Its core template is written for applications (ranked user stories), so a project-local override fits
  it to experiments without a reusable preset.
- [PDD Kit](https://github.com/githubnext/pdd-kit) proves code with Lean, Verus, LemmaScript, Pulse, Gobra
  or TLA+; for Python it has no backend, and a unit "stays a trusted boundary with tests". A Lean model of
  our Python would prove the model, not the code that runs. It is also a research prototype (0.0.x),
  installed per user with `curl | bash`.
- What PDD Kit gets right carries over: state each rule as a sentence true for every input, check it with
  examples and with inputs nobody chose, and make sure a wrong implementation fails. Hypothesis does this
  in Python, against the code that runs. The rules worth it are those whose failure cannot be undone:
  personal data in a released model, a benchmark leaked into training data, a changed token ID.

## Reopen if
- The team prefers another planning process, or none, on 20 January.
- Specs drift from the ADRs, or the flow costs more review time than it saves on the first three specs.
- Part of the code moves to a language PDD Kit can prove (Rust, TypeScript, C, C#, Go, Lean), or a
  protocol between services appears that a TLA+ model would check.

## Open items
- Whether to add the `git` extension, which creates a branch per feature.
- Whether to add integrations for the agents other contributors use.
- Mutation testing (for example `mutmut`) on `src/rai/text.py` and `src/rai/mix.py`, to find rules no test
  pins.
- Upgrade to Specify CLI 1.5.1 with `uv tool upgrade specify-cli`, then `specify integration upgrade claude`.
