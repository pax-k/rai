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
