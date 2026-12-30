---
name: sync-blueprint
description: >-
  Keep Rai's roadmap, Mermaid diagrams, interactive blueprint HTML, Hugging Face
  rai-blueprint Space, README status table, and spec/release checklists in sync
  whenever code, experiments, costs, or model shapes change. Use when the user
  says "sync docs", "update diagrams", "update blueprint", "sync blueprint", or
  after landing new features/experiments.
---

# Sync Blueprint, Diagrams & Docs

Keep every architectural/status view of the Rai repository consistent with the
actual codebase and enforced by `tests/test_docs_sync.py`.

## Source-of-Truth Hierarchy

Always update from top to bottom so downstream artifacts never drift:

1. **Code & generated CSVs:** `src/rai/model_shapes.py`, `tools/costs.py` → `docs/inventory/cost-estimates.csv`
2. **Roadmap (authoritative status):** `docs/roadmap.md` (`Where things stand` table + per-ID phase tables `F0`–`U4`)
3. **Diagrams:** `docs/diagrams.md` (`STAGE 0 · DONE BASELINE` executive box + granular per-ID Mermaid graph labels & `class ... done` / `class ... prog` lines)
4. **Interactive Blueprint & HF Space:** `docs/blueprint.html` (`<script id="blueprint-data" type="application/json">`) → `spaces/rai-blueprint/index.html` (exact copy)
5. **Supporting docs & checklists:** `README.md` (Status table & architecture Mermaid), `docs/plan/public-release-demo.md`, and active `specs/*/tasks.md`

## Step-by-Step Procedure

### 1. Audit what changed
Inspect recent work and compare against `docs/roadmap.md`:
```bash
git status -sb
git log -n 10 --stat --oneline
```
Classify each affected roadmap ID honestly:
- **`done`**: Scope and offline tests are complete (or GPU experiment & report are finished).
- **`partial`**: Code/configs/scaffolds exist and pass offline tests, but live crawls, external datasets, manual licence checks, or GPU runs remain.
- **`in progress`**: Currently executing (e.g., active GPU runs).

> [!IMPORTANT]
> Only mark an ID `done` in `docs/roadmap.md` when its deliverable is genuinely complete; `tests/test_docs_sync.py` treats any row starting with `done` (without `planned` or `provisional`) as fully done across all three files.

### 2. Regenerate costs if needed
If `tools/costs.py` or `src/rai/model_shapes.py` changed:
```bash
uv run --offline --no-sync python tools/costs.py
```

### 3. Update `docs/roadmap.md`
- Update the `Where things stand` summary table at the top (and the date if appropriate).
- Update the status column for every changed ID (`F*`, `D*`, `S*`, `T*`, `E*`, `M*`, `X*`, `R*`, `U*`).

### 4. Auto-sync `docs/blueprint.html` & `spaces/rai-blueprint/index.html` (and check drift)
Run the bundled helper script to inspect drift or sync `docs/blueprint.html` (`granular_items` done statuses + `cost_rows` + `updated` date) and copy to `spaces/rai-blueprint/index.html`:
```bash
uv run --offline --no-sync python .agents/skills/sync-blueprint/scripts/sync_blueprint.py --check
uv run --offline --no-sync python .agents/skills/sync-blueprint/scripts/sync_blueprint.py --apply
```
Then update the human-written narrative text in:
- `docs/diagrams.md`:
  - `STAGE 0 · DONE BASELINE` executive Mermaid node
  - Granular Mermaid node labels (`(done)`) and `class ... done` / `class ... prog` lines
- `docs/blueprint.html` (`exec_stages[0].cards[0]` `ids`, `metrics`, `desc`, `tests`) → re-run `--apply` to mirror to `spaces/rai-blueprint/index.html`.
- `README.md` (Status table & architecture Mermaid) and `docs/plan/public-release-demo.md` / `specs/*/tasks.md` if applicable.

### 5. Verify with automated sync guards
Every sync must pass before committing:
```bash
uv run --offline --no-sync ruff check
uv run --offline --no-sync pytest tests/test_docs_sync.py tests/test_costs.py -q
```

### 6. Commit, push, and deploy HF Space (when requested)
```bash
git add docs/roadmap.md docs/diagrams.md docs/blueprint.html spaces/rai-blueprint/index.html
git commit -m "Sync roadmap, diagrams, and interactive blueprint"
git push origin main
uv run --offline --no-sync python tools/publish.py space spaces/rai-blueprint --target blueprint
```
Note: pushing changes to `docs/blueprint.html` or `spaces/**` on `main` also triggers `.github/workflows/sync-spaces.yml`.
