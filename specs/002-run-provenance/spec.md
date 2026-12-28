# Feature Specification: Run provenance

**Feature Branch**: `main` (no git extension; the spec directory is the record)

**Created**: 2026-12-28

**Status**: Complete (28 December 2026)

**Input**: Roadmap item F1: "`src/rai/manifest.py`: commit with dirty flag, config path, hash and
resolved copy, seed, input file hashes or upstream manifest references, `uv.lock` hash, package
versions, timestamp. Moves `git_commit` and `file_sha256` out of `src/rai/tokenizer_sample.py`.
Written by `data/pipeline.py` (per stage), `tokenizer/*`, `eval/run.py`; extended by M3 for training."

## Context *(mandatory)*

- **Workstream**: Infrastructure
- **Plan reference**: none (critical path to milestone A in [docs/roadmap.md](../../docs/roadmap.md))
- **Decisions it depends on**: constitution principle VI (runs are reproducible from the repository);
  ADR 0003 (evaluation: one harness, one setting); ADR 0007 (cards rendered from manifests, later R2)
- **Supersedes**: none. Spec 001's candidate and held-out manifests keep their fields; this spec adds
  the shared ones next to them.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Every pipeline stage leaves a manifest (Priority: P1)

A contributor runs `uv run python data/pipeline.py configs/smoke.yaml`. Each stage it runs writes
`<output_dir>/manifests/<stage>.json` recording the commit, the config (path, sha256 and a resolved
copy), the stage's inputs, the environment and the time. A reviewer holding only
`outputs/full/manifests/` can tell which code, config and data produced `outputs/full/capped/`.

**Why this priority**: the pipeline output feeds the tokenizer, the shards (M2) and every training
run; without a per-stage record nothing downstream can name its data version.

**Independent Test**: run the smoke pipeline offline and check the five manifests and their links.

**Acceptance Scenarios**:

1. **Given** `configs/smoke.yaml`, **When** the pipeline runs every stage, **Then**
   `outputs/smoke/manifests/{prepare,dedup,filter,cap,overlap}.json` exist, each with the same
   `config.sha256`, and each stage after `prepare` names the previous stage's manifest and its sha256
   under `upstream`.
2. **Given** a JSONL or Parquet source, **When** `prepare` runs, **Then** its manifest records the
   sha256 of every input file; **given** a Hub source, **then** it records the dataset id, the options
   and the resolved revision (or `null` with the reason when the Hub cannot be reached).
3. **Given** `--stages dedup filter`, **When** `prepare.json` already exists, **Then** `dedup.json`
   references it; **when** it does not exist, **then** `upstream` records it as missing rather than
   failing the run.

---

### User Story 2 - Tokenizer and evaluation runs carry the same record (Priority: P1)

`tokenizer/train.py`, `tokenizer/heldout.py`, `tokenizer/chars_per_token.py`, `data/fetch_other.py`
and `eval/run.py` add the shared fields to the manifest or report they already write (or, for
`eval/run.py`, write one), so every run in the repository has one shape of provenance.

**Why this priority**: experiment 2 compares models trained on different candidates; the comparison is
only checkable if the tokenizer, the evaluation and (later) training all record provenance alike.

**Independent Test**: the existing offline tests of these scripts, extended to check the new fields.

**Acceptance Scenarios**:

1. **Given** a candidate trained by `tokenizer/train.py`, **When** its `manifest.json` is read,
   **Then** it holds every field it held before (spec 001's gate reads them) plus `run`: argv,
   environment and time.
2. **Given** `eval/run.py --dry-run`, **When** it plans tasks, **Then** it writes
   `<out>/<model>/manifest.json` with the model, the suites file's sha256, the tasks run and skipped,
   the seed (1234), `limit` and whether the run is marked "not for report" (any `--limit`).

---

### User Story 3 - A dirty tree is visible, not hidden (Priority: P2)

When a run starts with uncommitted changes, the manifest says so and lists the changed paths, so a
reviewer can tell whether the change could matter (spec 001's candidates were trained at
`6860cc1…-dirty`; only a rebuild showed the change did not touch training).

**Independent Test**: a property test on a temporary git repository.

**Acceptance Scenarios**:

1. **Given** a clean tree, **Then** `git.dirty` is false and `git.changed` empty; **given** a modified
   tracked file and an untracked file, **then** `dirty` is true and both paths are listed.
2. **Given** a directory outside git, **Then** `git.commit` is `"unknown"` and the run still completes.

### Edge Cases

- No `uv.lock` (run outside the repository root): `uv_lock_sha256` is `null`, not an error.
- A package in the list is not installed (the `eval` or `train` extra absent): its version is `null`.
- A stage reruns on existing output (datatrove skips completed tasks): the manifest is rewritten with
  the new time and kept fields, and `previous` holds the sha256 of the manifest it replaced.
- Paths: recorded relative to the repository root when inside it, absolute otherwise, so manifests
  from one checkout compare across machines.
- Large inputs: hashing streams in 1 MiB blocks; hashes of pipeline-stage outputs are not recomputed
  downstream: the next stage references the upstream manifest instead.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: `src/rai/manifest.py` MUST provide `file_sha256`, `git_state` (commit, dirty flag,
  changed paths), `environment` (Python version, platform, `uv.lock` sha256, versions of the
  packages that shape results), `config_record` (path, sha256, resolved copy), `upstream_record`
  (path and sha256 of another manifest, or missing), `run_record` (all of the above plus argv, seed and
  UTC time) and `write_manifest` (atomic write, keeping the sha256 of a replaced file).
- **FR-002**: `git_commit` and `file_sha256` MUST move to `rai.manifest`; `rai.tokenizer_sample`
  keeps importing them, so existing callers and tests are unchanged. `git_commit` keeps its
  `"<sha>[-dirty]"` format, which spec 001's manifests use.
- **FR-003**: `data/pipeline.py` MUST write `<output_dir>/manifests/<stage>.json` after each stage
  succeeds, with `stage`, the run record, the stage's inputs (file hashes for local sources, dataset id,
  options and resolved revision for Hub sources) and `upstream` (the previous stage's manifest).
- **FR-004**: `tokenizer/train.py`, `tokenizer/heldout.py`, `tokenizer/chars_per_token.py` and
  `data/fetch_other.py` MUST add a `run` field holding the run record to what they already write, and
  keep every existing field.
- **FR-005**: `eval/run.py` MUST write `<out>/<model>/manifest.json` before running any task, with the
  run record, model, kind, suites and their file's sha256, tasks run and skipped, seed, batch size,
  `limit` and `for_report: false` when `--limit` is set (ADR 0003).
- **FR-006**: Writing provenance MUST NOT need the network to succeed: a failed Hub lookup records
  `null` and the error message.
- **FR-007**: The list of packages recorded MUST be one constant in `rai.manifest`, covering at least
  datatrove, tokenizers, transformers, huggingface-hub, pyarrow, numpy, lm-eval, torch and nanotron.

### Invariants

- **INV-001**: For every byte string, `file_sha256` of a file holding it equals `hashlib.sha256` of the
  bytes.
- **INV-002**: For every JSON-serialisable mapping, `write_manifest` then reading the file gives the same
  mapping back (plus `previous` when a file was replaced).
- **INV-003**: `config_record` of a file gives the same `sha256` and `resolved` for every read of an
  unchanged file, and a different `sha256` when any byte changes.
- **INV-004**: `git_state().dirty` is true exactly when `git status --porcelain` is non-empty.

### Key Entities

- **Run record**: `schema` (1), `created_at` (UTC, ISO 8601), `argv`, `git` {`commit`, `dirty`,
  `changed`}, `environment` {`python`, `platform`, `uv_lock_sha256`, `packages`}, `config`
  {`path`, `sha256`, `resolved`} or null, `seed` (or null with the reason in the caller's fields).
- **Stage manifest**: `stage`, `run`, `inputs`, `upstream` {`path`, `sha256`} or {`path`, `missing`},
  `outputs` (the stage's output directory), `previous`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The smoke pipeline, the tokenizer scripts' tests and `eval/run.py --dry-run` all produce
  manifests with the run record, offline.
- **SC-002**: Every existing test passes unchanged, and spec 001's gate still reads candidate
  manifests (its tests pass).
- **SC-003**: Writing a manifest adds under one second to a run that does not hash large inputs.

## Assumptions

- Hashing every local input of `prepare` is affordable (the full run's inputs are Hub streams; local
  sources are fixtures or institutional files of a few GB).
- The dirty-tree policy here is to record, not refuse; refusing a dirty tree for training is M3's.
- Pinning Hub revisions for evaluation models is E1's; this spec records the model id as given.
