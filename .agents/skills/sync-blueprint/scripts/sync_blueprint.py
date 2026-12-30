"""Check or apply roadmap -> blueprint.html -> spaces/rai-blueprint/index.html sync.

Usage:
    uv run --offline --no-sync python .agents/skills/sync-blueprint/scripts/sync_blueprint.py --check
    uv run --offline --no-sync python .agents/skills/sync-blueprint/scripts/sync_blueprint.py --apply
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ROADMAP_MD = ROOT / "docs/roadmap.md"
DIAGRAMS_MD = ROOT / "docs/diagrams.md"
BLUEPRINT_HTML = ROOT / "docs/blueprint.html"
SPACE_HTML = ROOT / "spaces/rai-blueprint/index.html"
COSTS_CSV = ROOT / "docs/inventory/cost-estimates.csv"

_ID_ROW_RE = re.compile(r"^\|\s*(?P<id>[FDSTEMXRU]\d+)\s*\|.*\|\s*(?P<status>[^|]+?)\s*\|$")
_BP_SCRIPT_RE = re.compile(
    r'(<script\s+id="blueprint-data"\s+type="application/json">\s*)(\{.*?\})(\s*</script>)',
    re.DOTALL,
)


def parse_roadmap_done() -> tuple[dict[str, str], set[str]]:
    statuses: dict[str, str] = {}
    for line in ROADMAP_MD.read_text(encoding="utf-8").splitlines():
        m = _ID_ROW_RE.match(line.strip())
        if m:
            statuses[m.group("id")] = m.group("status").strip()
    done = {
        rid
        for rid, st in statuses.items()
        if st.lower().startswith("done") and "planned" not in st.lower() and "provisional" not in st.lower()
    }
    return statuses, done


def parse_diagrams_done(roadmap_ids: set[str]) -> set[str]:
    text = DIAGRAMS_MD.read_text(encoding="utf-8")
    marker = "## End-to-end dependency graph (granular per-ID view)"
    after = text.split(marker, 1)[1]
    mermaid = re.search(r"```mermaid\n(.*?)```", after, re.DOTALL)
    assert mermaid is not None
    m_done = re.search(r"^\s*class\s+([A-Za-z0-9_,]+)\s+done\s*$", mermaid.group(1), re.MULTILINE)
    assert m_done is not None
    return set(m_done.group(1).split(",")) & roadmap_ids


def load_costs() -> dict[str, int]:
    out: dict[str, int] = {}
    with open(COSTS_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["model"]] = int(row["h100_hours_rounded"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Report any drift without modifying files")
    mode.add_argument("--apply", action="store_true", help="Sync blueprint.html statuses/costs & copy to Space")
    args = ap.parse_args(argv)

    roadmap_statuses, roadmap_done = parse_roadmap_done()
    diagrams_done = parse_diagrams_done(set(roadmap_statuses))
    csv_costs = load_costs()

    html = BLUEPRINT_HTML.read_text(encoding="utf-8")
    m = _BP_SCRIPT_RE.search(html)
    if not m:
        print("error: blueprint-data JSON block not found in docs/blueprint.html", file=sys.stderr)
        return 2
    bp = json.loads(m.group(2))
    roadmap_ids = set(roadmap_statuses)
    bp_done = {item["id"] for item in bp["granular_items"] if item["id"] in roadmap_ids and item["status"] == "done"}

    drift: list[str] = []
    if bp_done != roadmap_done:
        drift.append(
            f"blueprint.html done-set drift: only_in_roadmap={sorted(roadmap_done - bp_done)}, "
            f"only_in_blueprint={sorted(bp_done - roadmap_done)}"
        )
    if diagrams_done != roadmap_done:
        drift.append(
            f"diagrams.md done-set drift: only_in_roadmap={sorted(roadmap_done - diagrams_done)}, "
            f"only_in_diagrams={sorted(diagrams_done - roadmap_done)}"
        )
    for row in bp["cost_rows"]:
        cm = row.get("csv_model")
        if cm and cm in csv_costs and int(row["hours"]) != csv_costs[cm]:
            drift.append(f"cost_rows[{cm}]: blueprint={row['hours']} vs csv={csv_costs[cm]}")
    if not SPACE_HTML.is_file() or SPACE_HTML.read_text(encoding="utf-8") != html:
        drift.append("spaces/rai-blueprint/index.html differs from docs/blueprint.html")

    if args.check:
        if drift:
            print("DRIFT DETECTED:")
            for d in drift:
                print(f"  - {d}")
            return 1
        print(f"OK: roadmap ({len(roadmap_done)} done), diagrams, blueprint.html, costs, and Space HTML are in sync.")
        return 0

    # --apply: sync blueprint.html granular_items done-status + cost_rows + mirror to Space HTML
    for item in bp["granular_items"]:
        rid = item["id"]
        if rid not in roadmap_ids:
            continue
        if rid in roadmap_done:
            item["status"] = "done"
        elif item["status"] == "done":
            item["status"] = "planned"

    for row in bp["cost_rows"]:
        cm = row.get("csv_model")
        if cm and cm in csv_costs:
            row["hours"] = csv_costs[cm]

    new_html = html[: m.start(2)] + json.dumps(bp, indent=2, ensure_ascii=False) + html[m.end(2) :]
    BLUEPRINT_HTML.write_text(new_html, encoding="utf-8")
    SPACE_HTML.parent.mkdir(parents=True, exist_ok=True)
    SPACE_HTML.write_text(new_html, encoding="utf-8")
    print(f"Synced docs/blueprint.html and spaces/rai-blueprint/index.html ({len(roadmap_done)} done IDs).")
    if diagrams_done != roadmap_done:
        print(
            "NOTE: docs/diagrams.md granular Mermaid `class ... done` line still needs manual update: "
            f"only_in_roadmap={sorted(roadmap_done - diagrams_done)}, "
            f"only_in_diagrams={sorted(diagrams_done - roadmap_done)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
