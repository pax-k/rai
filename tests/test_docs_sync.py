"""Offline sync-guard tests ensuring roadmap, diagrams, interactive blueprint, costs, and model shapes stay in sync.

Whenever an item changes status in `docs/roadmap.md`, or a cost/shape changes in `tools/costs.py` /
`src/rai/model_shapes.py`, these tests fail until `docs/diagrams.md`, `docs/blueprint.html`, and
`docs/architecture-benchmark.md` are updated in the same commit.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from rai.model_shapes import SCALE_CANDIDATES, SHAPES

ROOT = Path(__file__).resolve().parents[1]
ROADMAP_MD = ROOT / "docs/roadmap.md"
DIAGRAMS_MD = ROOT / "docs/diagrams.md"
BLUEPRINT_HTML = ROOT / "docs/blueprint.html"
SPACE_HTML = ROOT / "spaces/rai-blueprint/index.html"
ARCH_BENCH_MD = ROOT / "docs/architecture-benchmark.md"
COSTS_CSV = ROOT / "docs/inventory/cost-estimates.csv"

_ID_ROW_RE = re.compile(r"^\|\s*(?P<id>[FDSTEMXRU]\d+)\s*\|.*\|\s*(?P<status>[^|]+?)\s*\|$")


def _parse_roadmap_statuses() -> dict[str, str]:
    items: dict[str, str] = {}
    for line in ROADMAP_MD.read_text(encoding="utf-8").splitlines():
        m = _ID_ROW_RE.match(line.strip())
        if m:
            items[m.group("id")] = m.group("status").strip()
    assert items, "failed to parse any roadmap IDs from docs/roadmap.md"
    return items


def _is_fully_done(status_text: str) -> bool:
    s = status_text.lower()
    return s.startswith("done") and "planned" not in s and "provisional" not in s


def _load_blueprint_data() -> dict:
    html = BLUEPRINT_HTML.read_text(encoding="utf-8")
    m = re.search(
        r'<script\s+id="blueprint-data"\s+type="application/json">\s*(?P<json>\{.*?\})\s*</script>',
        html,
        flags=re.DOTALL,
    )
    assert m is not None, "missing <script id='blueprint-data' type='application/json'> in docs/blueprint.html"
    return json.loads(m.group("json"))


def _granular_mermaid_block() -> str:
    text = DIAGRAMS_MD.read_text(encoding="utf-8")
    marker = "## End-to-end dependency graph (granular per-ID view)"
    assert marker in text, f"missing section {marker!r} in docs/diagrams.md"
    after = text.split(marker, 1)[1]
    m = re.search(r"```mermaid\n(.*?)```", after, flags=re.DOTALL)
    assert m is not None, "missing mermaid block under granular per-ID section"
    return m.group(1)


def test_every_roadmap_id_is_present_and_status_synced_in_blueprint_and_diagrams():
    roadmap = _parse_roadmap_statuses()
    bp = _load_blueprint_data()
    bp_by_id = {item["id"]: item for item in bp["granular_items"]}
    gran_mermaid = _granular_mermaid_block()

    # 1. Every roadmap ID must exist in docs/blueprint.html
    missing_bp = sorted(set(roadmap) - set(bp_by_id))
    assert not missing_bp, f"roadmap IDs missing from docs/blueprint.html: {missing_bp}"

    # 2. Every roadmap ID must appear in docs/diagrams.md granular Mermaid graph
    #    (X1 is combined with S4 as `S4 / X1`, and U2 is split into `U2_3B` + `U2_8B`).
    missing_diag = [
        rid
        for rid in sorted(roadmap)
        if not re.search(rf"\b{re.escape(rid)}(?:_3B|_8B)?\b", gran_mermaid)
    ]
    assert not missing_diag, f"roadmap IDs missing from docs/diagrams.md granular graph: {missing_diag}"

    # 3. Done-status parity between docs/roadmap.md, docs/blueprint.html, and docs/diagrams.md
    roadmap_done = {rid for rid, st in roadmap.items() if _is_fully_done(st)}
    bp_done = {rid for rid in roadmap if bp_by_id[rid]["status"] == "done"}
    assert bp_done == roadmap_done, (
        f"done-status drift between docs/roadmap.md and docs/blueprint.html: "
        f"only_in_roadmap={sorted(roadmap_done - bp_done)}, only_in_blueprint={sorted(bp_done - roadmap_done)}"
    )

    m_done = re.search(r"^\s*class\s+([A-Za-z0-9_,]+)\s+done\s*$", gran_mermaid, flags=re.MULTILINE)
    assert m_done is not None, "missing `class ... done` line in docs/diagrams.md granular graph"
    diag_done_all = set(m_done.group(1).split(","))
    diag_done_roadmap = diag_done_all & set(roadmap)
    assert diag_done_roadmap == roadmap_done, (
        f"done-status drift between docs/roadmap.md and docs/diagrams.md: "
        f"only_in_roadmap={sorted(roadmap_done - diag_done_roadmap)}, "
        f"only_in_diagrams={sorted(diag_done_roadmap - roadmap_done)}"
    )


def test_blueprint_dependencies_have_no_dangling_refs_or_self_loops():
    bp = _load_blueprint_data()
    items = bp["granular_items"]
    all_ids = {i["id"] for i in items}
    for item in items:
        for dep in item["deps"]:
            assert dep in all_ids, f"docs/blueprint.html item {item['id']!r} references unknown dep {dep!r}"
            assert dep != item["id"], f"docs/blueprint.html item {item['id']!r} depends on itself"


def test_blueprint_cost_rows_match_canonical_cost_estimates_csv():
    bp = _load_blueprint_data()
    bp_costs = {row["csv_model"]: int(row["hours"]) for row in bp["cost_rows"] if row.get("csv_model")}

    csv_costs: dict[str, int] = {}
    with open(COSTS_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            csv_costs[row["model"]] = int(row["h100_hours_rounded"])

    assert bp_costs == csv_costs, (
        f"H100-hour drift between docs/inventory/cost-estimates.csv and docs/blueprint.html: "
        f"csv={csv_costs} vs blueprint={bp_costs}"
    )


def test_all_model_shapes_and_scale_candidates_are_documented():
    arch_text = ARCH_BENCH_MD.read_text(encoding="utf-8")
    diag_text = DIAGRAMS_MD.read_text(encoding="utf-8")
    bp_text = BLUEPRINT_HTML.read_text(encoding="utf-8")

    for name in ("150m", "500m", "1b"):
        assert name in SHAPES
        assert name in arch_text, f"prototype shape {name!r} missing from docs/architecture-benchmark.md"

    for name in SCALE_CANDIDATES:
        assert name in arch_text, f"scale candidate {name!r} missing from docs/architecture-benchmark.md"
        assert name in diag_text, f"scale candidate {name!r} missing from docs/diagrams.md"
        assert name in bp_text, f"scale candidate {name!r} missing from docs/blueprint.html"


def test_diagrams_mermaid_blocks_are_well_formed():
    text = DIAGRAMS_MD.read_text(encoding="utf-8")
    blocks = text.split("```mermaid")[1:]
    assert len(blocks) >= 10, f"expected at least 10 mermaid blocks in docs/diagrams.md, found {len(blocks)}"
    for idx, raw in enumerate(blocks, start=1):
        body = raw.split("```", 1)[0]
        opens = body.count("subgraph ")
        ends = sum(1 for line in body.splitlines() if line.strip() == "end")
        quotes = body.count('"')
        assert opens == ends, f"docs/diagrams.md mermaid block {idx}: unbalanced subgraphs ({opens} vs {ends})"
        assert quotes % 2 == 0, f"docs/diagrams.md mermaid block {idx}: unbalanced double quotes ({quotes})"


def test_blueprint_html_and_hf_space_are_identical():
    assert SPACE_HTML.is_file(), f"missing HF Space blueprint mirror: {SPACE_HTML}"
    assert SPACE_HTML.read_text(encoding="utf-8") == BLUEPRINT_HTML.read_text(encoding="utf-8"), (
        "spaces/rai-blueprint/index.html differs from docs/blueprint.html; "
        "run .agents/skills/sync-blueprint/scripts/sync_blueprint.py --apply"
    )
