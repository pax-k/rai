import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rai.manifest import file_sha256

spec = importlib.util.spec_from_file_location("eval_run", Path("eval/run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_base_plan_skips_todo_and_instruct_only():
    tasks, skipped = run.plan(["romanian", "english_base", "english_instruct"], "base")
    names = {t["name"] for t in tasks}
    assert {"ro_bpb", "mmlu_pro", "gsm8k", "humaneval"} <= names
    assert "ifeval" not in names and any(s.startswith("ifeval") for s in skipped)
    assert not any(t["status"] != "ready" for t in tasks)


def test_instruct_command_uses_chat_template_and_logs_samples():
    tasks, _ = run.plan(["english_instruct"], "instruct")
    cmd = run.command(tasks[0], "m", Path("o"), "auto", "instruct")
    assert "--apply_chat_template" in cmd
    assert "--log_samples" in cmd
    assert "ifeval" in cmd


def test_lm_eval_command_always_logs_samples():
    tasks, _ = run.plan(["english_base"], "base")
    for task in tasks:
        cmd = run.command(task, "org/model", Path("out"), "auto", "base")
        assert "--log_samples" in cmd


def test_rai_bpb_command_dispatch_and_limit_forwarding():
    tasks, _ = run.plan(["romanian"], "base")
    bpb_task = next(t for t in tasks if t["name"] == "ro_bpb")
    assert bpb_task.get("runner") == "rai_bpb"

    cmd = run.command(bpb_task, "artifacts/models/m", Path("outputs/eval/m"), "auto", "base")
    assert cmd == [
        sys.executable,
        "eval/bpb.py",
        "--model",
        "artifacts/models/m",
        "--out",
        str(Path("outputs/eval/m") / "ro_bpb"),
    ]
    assert "--log_samples" not in cmd

    cmd_int = run.command(bpb_task, "org/m", Path("o"), "auto", "base", limit=50.0)
    assert cmd_int[-2:] == ["--limit", "50"]

    cmd_frac = run.command(bpb_task, "org/m", Path("o"), "auto", "base", limit=0.1)
    assert cmd_frac[-2:] == ["--limit", "0.1"]


def test_model_revision_local_dir(tmp_path):
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    cfg = model_dir / "config.json"
    w1 = model_dir / "model-00001.safetensors"
    w2 = model_dir / "model-00002.safetensors"
    other = model_dir / "notes.txt"
    cfg.write_text('{"vocab_size": 64000}\n')
    w1.write_bytes(b"weights-1")
    w2.write_bytes(b"weights-2")
    other.write_text("ignored")

    rev = run.model_revision(str(model_dir))
    assert rev["path"] == model_dir.resolve().as_posix()
    files = rev["files"]
    assert len(files) == 3
    assert files[cfg.resolve().as_posix()] == file_sha256(cfg)
    assert files[w1.resolve().as_posix()] == file_sha256(w1)
    assert files[w2.resolve().as_posix()] == file_sha256(w2)
    assert other.resolve().as_posix() not in files


def test_model_revision_hub_success_and_error(monkeypatch):
    import huggingface_hub

    class FakeOkApi:
        def model_info(self, repo_id, timeout=10.0):
            assert repo_id == "org/model"
            return SimpleNamespace(sha="deadbeef123456")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeOkApi)
    assert run.model_revision("org/model") == {"sha": "deadbeef123456", "error": None}

    class FakeFailApi:
        def model_info(self, repo_id, timeout=10.0):
            raise RuntimeError("offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeFailApi)
    err = run.model_revision("org/model")
    assert err["sha"] is None
    assert "RuntimeError: offline" in err["error"]


def test_dry_run_writes_manifest(tmp_path, monkeypatch):
    """Spec 002 FR-005 & E1: manifest is written before any task runs with model_revision."""
    import huggingface_hub

    class FakeApi:
        def model_info(self, repo_id, timeout=10.0):
            return SimpleNamespace(sha="abc123")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    run.main([
        "--model", "org/m",
        "--suite", "romanian", "english_base",
        "--out", str(tmp_path),
        "--dry-run",
        "--limit", "5",
    ])
    m = json.loads((tmp_path / "org__m" / "manifest.json").read_text())
    assert m["model"] == "org/m"
    assert m["model_revision"] == {"sha": "abc123", "error": None}
    assert "ro_bpb" in m["tasks"]
    assert m["for_report"] is False and m["limit"] == 5
    assert m["run"]["seed"] == run.SEED and m["suites_file"]["sha256"] and m["dry_run"] is True


def test_dry_run_local_model_records_files(tmp_path):
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}\n")
    (model_dir / "model.safetensors").write_bytes(b"abc")
    out_root = tmp_path / "eval_out"
    run.main(["--model", str(model_dir), "--suite", "romanian", "--out", str(out_root), "--dry-run"])
    mangled = str(model_dir).strip("/").replace("/", "__")
    m = json.loads((out_root / mangled / "manifest.json").read_text())
    assert m["for_report"] is True
    assert "files" in m["model_revision"]
    assert len(m["model_revision"]["files"]) == 2
    assert m["tasks"] == ["ro_bpb", "ro_grammar_pairs"]


@pytest.mark.parametrize("limit,expected", [(5.0, "5"), (50.0, "50"), (0.25, "0.25"), (1000000.0, "1000000")])
def test_format_limit(limit, expected):
    assert run._format_limit(limit) == expected


def test_gate_stats_scale_guard_and_resamples_validation(tmp_path):
    from rai.gate_stats import paired_bootstrap_gate

    # Auto-reject [0, 1] scores when scale='pct' (default)
    with pytest.raises(ValueError, match="unit scale"):
        paired_bootstrap_gate([0.6] * 10, [0.5] * 10, [0.7] * 10, target_params=1_000_000_000, n_resamples=100)

    # Explicit scale='unit' converts to percentage points
    res = paired_bootstrap_gate(
        [0.62] * 20, [0.50] * 20, [0.60] * 20, target_params=1_200_000_000, n_resamples=200, scale="unit"
    )
    assert res.ours_mean == pytest.approx(62.0)
    assert res.passed is True

    # n_resamples < 1 rejected
    with pytest.raises(ValueError, match="n_resamples"):
        paired_bootstrap_gate([60.0] * 5, [50.0] * 5, [60.0] * 5, target_params=1_000_000_000, n_resamples=0)

    # eval/gate_report.py records rel_path + file_sha256
    spec_gr = importlib.util.spec_from_file_location("gate_report", Path("eval/gate_report.py"))
    gr = importlib.util.module_from_spec(spec_gr)
    spec_gr.loader.exec_module(gr)
    in_file = tmp_path / "scores.json"
    in_file.write_text(
        json.dumps(
            {
                "target_params": 1_200_000_000,
                "tasks": {"t1": {"ours": [62.0] * 10, "ref_small": [50.0] * 10, "ref_large": [60.0] * 10}},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "gate_out"
    gr.main(["--input", str(in_file), "--out", str(out_dir), "--resamples", "50"])
    mf = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert mf["input"]["sha256"] == file_sha256(in_file)
    assert "path" in mf["input"]


def test_eval_native_percent_fallback_and_mc_byte_norm():
    from rai.eval_native import (
        compare_numeric_answer,
        normalize_ro_number,
        process_mc_results,
        process_numeric_results,
        score_mc_dataset,
    )

    assert normalize_ro_number("50%") == "50"
    assert normalize_ro_number("12,5 %") == "12.5"
    # _NUMBER_RE fallback extraction from prose
    cmp = compare_numeric_answer("Deci rezultatul final este 1.234,50 lei în total", "#### 1234.5")
    assert cmp["format_normalized"] is True
    assert cmp["strict"] is False

    pr = process_numeric_results({"answer": "#### 50%"}, ["Răspuns final: 50%"])
    assert pr == {"exact_match_strict": 1.0, "exact_match_normalized": 1.0}

    # MC byte-normalised scoring + preference flip rate
    doc = {"choices": ["O propoziție mult mai lungă cu diacritice.", "Scurt."], "answer_idx": 0}
    mc = process_mc_results(doc, [(-12.0, False), (-10.0, False)])
    assert mc == {"acc": 0.0, "acc_norm_bytes": 1.0, "preference_flip_rate": 1.0}

    agg = score_mc_dataset([doc], [[-12.0, -10.0]])
    assert agg["acc_norm_bytes"] == 1.0
    assert agg["preference_flip_rate"] == 1.0


def test_eval_fresh_blocks_tracked_eval_tasks_dir():
    from rai.eval_fresh import resolve_private_path

    with pytest.raises(ValueError, match="eval/tasks"):
        resolve_private_path("eval/tasks/ro_grammar_pairs/data.jsonl")


def test_export_decontam_preserves_answer_and_choices(tmp_path):
    spec_ed = importlib.util.spec_from_file_location("export_decontam", Path("eval/export_decontam.py"))
    ed = importlib.util.module_from_spec(spec_ed)
    spec_ed.loader.exec_module(ed)

    src = tmp_path / "mc.jsonl"
    src.write_text(
        json.dumps({"id": "1", "question": "Care?", "answer": "București", "choices": ["Iași", "București"]}) + "\n",
        encoding="utf-8",
    )
    recs = ed.extract_decontam_records(src, "mc")
    assert recs[0]["answer"] == "București"
    assert recs[0]["choices"] == ["Iași", "București"]


def test_export_leaderboard_gates_for_report_window_stride_and_ro40_dedup(tmp_path):
    spec_lb = importlib.util.spec_from_file_location("export_leaderboard", Path("eval/export_leaderboard.py"))
    lb = importlib.util.module_from_spec(spec_lb)
    spec_lb.loader.exec_module(lb)

    bad_report = {"for_report": False, "arms": {}, "models": {}}
    with pytest.raises(ValueError, match="for_report=false"):
        lb.rows_from_exp2(bad_report)

    exp3 = {
        "for_report": True,
        "window": 2048,
        "stride": 1024,
        "decision_domains": ["web", "wiki", "legal_ws_collapsed"],
        "choice": {"candidate": "ro50-bpe-96k-ro70"},
        "arms": {
            "ro40-bpe-96k-ro70": {"vocab_size": 96000, "num_seeds": 1, "bpb": {"web": 0.96, "wiki": 1.09, "legal_ws_collapsed": 0.73}},
            "ro50-bpe-96k-ro70": {"vocab_size": 96000, "num_seeds": 1, "bpb": {"web": 0.95, "wiki": 1.08, "legal_ws_collapsed": 0.72}},
        },
    }
    # Without --exp2 (dedup_exp2=False), ro40 is preserved and window/stride come from report
    rows_no_exp2 = lb.rows_from_exp3(exp3, dedup_exp2=False)
    assert len(rows_no_exp2) == 2
    assert all(r["window"] == 2048 and r["stride"] == 1024 for r in rows_no_exp2)
    # With --exp2 (dedup_exp2=True), ro40 is deduplicated
    rows_with_exp2 = lb.rows_from_exp3(exp3, dedup_exp2=True)
    assert len(rows_with_exp2) == 1
    assert "ro50" in rows_with_exp2[0]["model"]

    html = Path("spaces/ro-leaderboard/index.html").read_text(encoding="utf-8")
    assert 'value="romanian"' in html
    assert "Number.isFinite" in html
    assert "Window / Stride" in html
