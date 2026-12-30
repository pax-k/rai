"""Offline unit & property tests for Wave 3 (E4, E5, E7, E9, M5, M6, D1, D2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from datatrove.data import Document

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.calibrate import evaluate_line_filter
from eval.export_decontam import export_decontam
from rai.eval_fresh import load_fresh_questions, resolve_private_path
from rai.eval_native import WwtbmItem, compare_numeric_answer, normalize_ro_number, wwtbm_breakdown
from rai.gate_stats import interpolate_log_linear, paired_bootstrap_gate, render_gate_table
from rai.scaling import ScalingPoint, fit_scaling_curve, plan_cooldown_branch
from rai.steps import Decontaminator, LegalBoilerplateStripper, ParagraphDeduplicator


def test_e4_e6_romanian_numeric_normalisation_and_wwtbm() -> None:
    assert normalize_ro_number("1.234,50 lei") == "1234.50"
    assert normalize_ro_number("12,5 km") == "12.5"
    res = compare_numeric_answer("Răspuns final: 1.234,5 lei", "#### 1234.50")
    assert res["strict"] is False
    assert res["format_normalized"] is True

    bd = wwtbm_breakdown(
        [
            WwtbmItem("1", "istorie", True, True),
            WwtbmItem("2", "istorie", True, False),
            WwtbmItem("3", "stiinta", False, True),
        ]
    )
    assert bd["global_acc"] == pytest.approx(2 / 3)
    assert bd["romanian_context_acc"] == pytest.approx(0.5)
    assert bd["non_romanian_context_acc"] == pytest.approx(1.0)


def test_e5_private_fresh_loader_refuses_hub_and_validates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="never remote URLs"):
        resolve_private_path("hf://rai-llm/private-fresh")
    with pytest.raises(ValueError, match="never remote URLs"):
        resolve_private_path("https://huggingface.co/datasets/foo/bar")

    p = tmp_path / "ro_fresh.jsonl"
    p.write_text(
        json.dumps(
            {
                "id": "f1",
                "domain": "geografie",
                "question": "Care este capitala României?",
                "choices": ["București", "Cluj-Napoca", "Iași", "Timișoara"],
                "answer_idx": 0,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    qs = load_fresh_questions(p)
    assert len(qs) == 1
    assert qs[0].choices[qs[0].answer_idx] == "București"


def test_e7_diacritic_folded_decontamination_and_export(tmp_path: Path) -> None:
    eval_item = "Care este capitala României și pe ce râu este situată aceasta în prezent?"
    decontam = Decontaminator([eval_item], n=13, min_words=6, diacritic_folded=True)
    # Exact match
    assert decontam.contaminated(eval_item) is True
    # Stripped ASCII web copy of the same Romanian eval item must also be caught!
    assert decontam.contaminated("Care este capitala Romaniei si pe ce rau este situata aceasta in prezent?") is True
    assert decontam.contaminated("Un text complet diferit despre astronomie și planete.") is False

    src = tmp_path / "sample.jsonl"
    src.write_text(json.dumps({"id": "q1", "question": eval_item, "answer": "București"}) + "\n", encoding="utf-8")
    mf = export_decontam({"sample": src}, tmp_path / "decontam")
    assert mf.is_file()
    exported = json.loads((tmp_path / "decontam" / "sample.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert exported["question"] == eval_item
    assert exported["answer"] == "București"


def test_e9_paired_bootstrap_gate_and_interpolation() -> None:
    mid = interpolate_log_linear(50.0, 60.0, target_params=1_200_000_000)
    assert 55.0 < mid < 60.0
    res = paired_bootstrap_gate([62.0] * 40, [50.0] * 40, [60.0] * 40, target_params=1_200_000_000, n_resamples=500)
    assert res.passed is True
    md = render_gate_table([("native_suite", res)])
    assert "**PASS**" in md


def test_m5_cooldown_plan_and_scaling_fit() -> None:
    spec = plan_cooldown_branch(parent_step=10_000, decay_fraction=0.15)
    assert spec.decay_steps == 1500
    assert spec.total_steps == 11_500

    # Synthetic power-law points bpb = 2.0 * C^(-0.05), plus one non-decayed outlier ignored
    pts = [
        ScalingPoint(1e18, 2.0 * (1e18 ** -0.05), decayed=True),
        ScalingPoint(1e19, 2.0 * (1e19 ** -0.05), decayed=True),
        ScalingPoint(1e20, 2.0 * (1e20 ** -0.05), decayed=True),
        ScalingPoint(5e19, 9.99, decayed=False),
    ]
    fit = fit_scaling_curve(pts)
    assert fit.n_points == 3
    assert fit.alpha == pytest.approx(0.05, rel=1e-4)
    assert fit.r_squared > 0.999


def test_d1_calibration_and_d2_para_dedup_legal_stripper() -> None:
    rep = evaluate_line_filter(
        [
            {"text": "Acesta este un articol normal în limba română despre știință.", "keep": True, "slice": "wiki"},
            {"text": "Acceptă cookie-uri pentru a continua", "keep": False, "slice": "web"},
        ]
    )
    assert rep["overall"]["precision"] == 1.0
    assert rep["overall"]["recall"] == 1.0

    para = "Acesta este un paragraf repetat destul de lung pentru a depăși pragul minim de caractere."
    d1 = Document(text=f"{para}\n\nUn al doilea paragraf unic cu suficient text în limba română.", id="1")
    d2 = Document(text=f"{para}\n\nUn al treilea paragraf unic cu suficient text în limba română.", id="2")
    out = list(ParagraphDeduplicator(min_paragraph_chars=40, min_doc_chars=20).run([d1, d2]))
    assert len(out) == 2
    assert para in out[0].text
    assert para not in out[1].text

    leg = Document(
        text="MONITORUL OFICIAL AL ROMÂNIEI, PARTEA I\nArticolul 1. Prezenta lege reglementează.",
        id="l1",
        metadata={"source": "institutional"},
    )
    stripped = list(LegalBoilerplateStripper().run([leg]))
    assert "MONITORUL OFICIAL" not in stripped[0].text
    assert "Articolul 1." in stripped[0].text
