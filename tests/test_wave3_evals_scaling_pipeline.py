"""Offline unit & property tests for Wave 3 (E4, E5, E7, E9, M5, M6, D1, D2)."""

from __future__ import annotations

import json
import math
import subprocess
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


def test_m5_cooldown_plan_and_scaling_fit(tmp_path: Path) -> None:
    spec = plan_cooldown_branch(parent_step=10_000, decay_fraction=0.15)
    assert spec.decay_steps == 1500
    assert spec.total_steps == 11_500

    # Validation guards on plan_cooldown_branch
    with pytest.raises(ValueError, match="lr_decay_style"):
        plan_cooldown_branch(parent_step=1000, lr_decay_style="exp")
    with pytest.raises(ValueError, match="min_decay_lr_ratio"):
        plan_cooldown_branch(parent_step=1000, min_decay_lr_ratio=-0.1)
    with pytest.raises(ValueError, match="min_decay_lr_ratio"):
        plan_cooldown_branch(parent_step=1000, min_decay_lr_ratio=float("nan"))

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

    # Non-finite / non-positive guards on fit_scaling_curve and PowerLawFit.predict
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            fit_scaling_curve(pts, c0=bad_val)
        with pytest.raises(ValueError, match="finite"):
            fit_scaling_curve([ScalingPoint(bad_val, 0.9), ScalingPoint(1e19, 0.8)])
        with pytest.raises(ValueError, match="finite"):
            fit_scaling_curve([ScalingPoint(1e18, bad_val), ScalingPoint(1e19, 0.8)])
        with pytest.raises(ValueError, match="finite"):
            fit.predict(bad_val)
    for bad_c in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            fit.predict(bad_c)

    # CLI subprocess check: avoids train/tokenize.py shadow, writes plan manifest, supports fit --c0
    plan_out = tmp_path / "cooldown_plan.json"
    res_plan = subprocess.run(
        [sys.executable, str(ROOT / "train/cooldown.py"), "plan", "--parent-step", "1000", "--out", str(plan_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_plan.returncode == 0, res_plan.stderr
    assert plan_out.is_file()
    assert plan_out.with_suffix(".manifest.json").is_file()

    c0 = 0.2
    pts_c0 = [
        {"compute_flop": 1e18, "bpb": c0 + 2.0 * (1e18 ** -0.05), "decayed": True},
        {"compute_flop": 1e19, "bpb": c0 + 2.0 * (1e19 ** -0.05), "decayed": True},
        {"compute_flop": 1e20, "bpb": c0 + 2.0 * (1e20 ** -0.05), "decayed": True},
    ]
    pts_path = tmp_path / "pts.json"
    pts_path.write_text(json.dumps(pts_c0), encoding="utf-8")
    fit_out = tmp_path / "fit.json"
    res_fit = subprocess.run(
        [
            sys.executable,
            str(ROOT / "train/cooldown.py"),
            "fit",
            "--points",
            str(pts_path),
            "--c0",
            str(c0),
            "--predict-flop",
            "1e21",
            "--out",
            str(fit_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fit.returncode == 0, res_fit.stderr
    fit_data = json.loads(fit_out.read_text(encoding="utf-8"))
    assert fit_data["fit"]["c0"] == pytest.approx(c0)
    assert fit_data["fit"]["alpha"] == pytest.approx(0.05, rel=1e-4)
    assert math.isfinite(fit_data["predictions"]["1.000e+21"])
    assert fit_out.with_suffix(".manifest.json").is_file()


def test_d1_calibration_and_d2_para_dedup_legal_stripper() -> None:
    clean_ro = (
        "Acesta este un articol enciclopedic amplu în limba română despre istoria științei, "
        "cercetarea modernă și dezvoltarea tehnologiilor de procesare a limbajului natural. "
        "Textul conține suficiente caractere pentru a trece filtrul implicit de lungime minimă."
    )
    rep = evaluate_line_filter(
        [
            {"text": clean_ro, "keep": True, "slice": "wiki"},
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
