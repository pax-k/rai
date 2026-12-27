# Feature Specification: [FEATURE NAME]

**Feature Branch**: `[###-feature-name]`

**Created**: [DATE]

**Status**: Draft

**Input**: User description: "$ARGUMENTS"

<!--
  Rai's spec template (project-local override of Spec Kit's core spec-template).
  Read .specify/memory/constitution.md first. A spec never overrides an ADR: if this work needs a
  different decision, say so under "Decisions it depends on" and stop until the ADR changes.
  Keep the section headings below: the speckit skills look for them.
-->

## Context *(mandatory)*

- **Workstream**: [Data | Tokenizer | Training | Evaluation | Infrastructure | Governance]
- **Plan reference**: [section or experiment number in docs/plan/prototype-2027.md, or "none"]
- **Decisions it depends on**: [ADR numbers and decision-log rows, e.g. "ADR 0001 (CNP masking), ADR 0006 (mix)"]
- **Supersedes**: [earlier specs/ directory, or "none"]

## Experiment *(include if this work runs an experiment or a training run)*

<!--
  Mirror the experiment table in docs/plan/prototype-2027.md. Remove this section for tooling work
  that runs nothing.
-->

- **Experiment**: [number and name, e.g. "2: tokenizer sweep"]
- **Question / hypothesis**: [what we expect and why]
- **Decision it informs**: [e.g. "vocabulary size for the 1B–8B models"]
- **Arms**: [settings compared, with everything else held equal]
- **Metric**: [e.g. bits per byte per domain, characters per token, native suite; how intervals are computed]
- **Pass / fail rule**: [fixed before the run; for the April gate, quote ADR 0006]
- **Budget**: [H100-hours from docs/inventory/cost-estimates.csv, plus reruns]
- **Run manifest**: [where config, seed, data version and commit are recorded]

## User Scenarios & Testing *(mandatory)*

<!--
  The "users" here are usually contributors running a command, a reviewer reading a report, or the
  team deciding at the gate. Each story should be independently testable, ideally offline on
  tests/fixtures/.
-->

### User Story 1 - [Brief Title] (Priority: P1)

[Who does what, with which command or file, and what they get]

**Why this priority**: [Value, or which decision it unblocks]

**Independent Test**: [How to check it alone, e.g. "uv run python data/pipeline.py configs/smoke.yaml then ..."]

**Acceptance Scenarios**:

1. **Given** [input data or config], **When** [command], **Then** [output, file, metric or error]
2. **Given** [initial state], **When** [action], **Then** [expected outcome]

---

### User Story 2 - [Brief Title] (Priority: P2)

[Describe it]

**Why this priority**: [Explain]

**Independent Test**: [Describe]

**Acceptance Scenarios**:

1. **Given** [initial state], **When** [action], **Then** [expected outcome]

---

[Add more user stories as needed, each with an assigned priority]

### Edge Cases

- [Romanian text: cedilla forms, decomposed diacritics, diacritic-free documents, mixed scripts]
- [Personal data: valid and invalid CNPs, 13-digit numbers that are not CNPs]
- [Scale: empty shards, a source that runs out within a stage, a task restarted mid-run]

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: [Stage/script] MUST [capability]
- **FR-002**: [Stage/script] MUST [capability]
- **FR-003**: [Stage/script] MUST [behaviour, e.g. "record its counts as datatrove stats"]

*Mark unclear points as:* **FR-00X**: ... [NEEDS CLARIFICATION: what is not specified]

### Invariants *(include if a rule must hold for every input)*

<!--
  Rules that become Hypothesis property tests (constitution, principle VIII). State each as a sentence
  that is true for all inputs, e.g. "Normalising twice gives the same text as normalising once".
-->

- **INV-001**: [For every ..., ...]

### Data and licences *(include if the work adds or changes a source)*

- **[Source]**: [Hub id or path, licence, `verified` state, personal-data handling]

### Key Entities *(include if the work defines data)*

- **[Entity]**: [What it represents and its fields, e.g. a document's metadata keys]

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: [Measurable result, e.g. "the smoke pipeline finishes offline in under 5 minutes"]
- **SC-002**: [Measurable result, e.g. "the report gives 95% paired-bootstrap intervals for every comparison"]

## Assumptions

- [Assumption, e.g. "bridge GPUs are available in February"]
- [Scope boundary, e.g. "HTML extraction is out of scope"]

## Constitution notes

- [Any principle this work cannot meet, and why; otherwise "none"]
