import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "docs" / "inventory" / "cost-estimates.csv"

_spec = importlib.util.spec_from_file_location("costs", ROOT / "tools" / "costs.py")
assert _spec and _spec.loader
costs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(costs)

# Rounded H100-hours from the resource inventory's Cost estimates sheet (27 December 2026);
# 150M raised from 2 to 6 for its 12% MFU (Neurograf, Table 10).
SHEET_HOURS = {
    "150M": 6,
    "500M": 21,
    "1B": 84,
    "3B, minimum": 760,
    "3B, trained longer": 3800,
    "8B, minimum": 5400,
    "8B, mid-length": 12600,
    "8B, modern practice": 34000,
    "Whole prototype phase, low": 500,
    "Whole prototype phase, high": 1000,
}


def test_rounded_hours_match_sheet():
    got = {row[0]: int(row[5]) for row in costs.rows()}
    assert got == SHEET_HOURS


def test_costs_use_rounded_hours():
    for row in costs.rows():
        hours = int(row[5])
        assert float(row[6]) == hours * costs.RATE_CHEAP
        assert float(row[7]) == hours * costs.RATE_TYPICAL
        assert float(row[8]) == hours * costs.RATE_BIG_CLUSTER


def test_committed_csv_is_up_to_date():
    assert CSV.read_text(encoding="utf-8") == costs.render(), "run: uv run python tools/costs.py"


def test_model_widths_match_model_shapes():
    costs.validate_model_widths()
