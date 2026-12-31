"""Run provenance (spec 002): rai.manifest and the pipeline's stage manifests."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from rai import manifest as mf

ROOT = Path(__file__).resolve().parents[1]


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@example.invalid")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "a.txt").write_text("a")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-qm", "init")
    return tmp_path


def test_git_state_clean_dirty_and_outside_git(repo, tmp_path_factory):
    s = mf.git_state(repo)
    assert len(s["commit"]) == 40 and s["dirty"] is False and s["changed"] == []
    assert mf.git_commit(repo) == s["commit"]
    (repo / "a.txt").write_text("b")
    (repo / "new.txt").write_text("n")
    s = mf.git_state(repo)
    assert s["dirty"] is True and s["changed"] == ["a.txt", "new.txt"]
    assert mf.git_commit(repo).endswith("-dirty")
    outside = tmp_path_factory.mktemp("nogit")
    assert mf.git_state(outside) == {"commit": "unknown", "dirty": None, "changed": []}


def test_environment_without_uv_lock_and_missing_package(tmp_path):
    env = mf.environment(tmp_path)
    assert env["uv_lock_sha256"] is None and env["python"]
    assert mf.package_versions(("no-such-package-xyz",)) == {"no-such-package-xyz": None}
    assert mf.environment()["uv_lock_sha256"] == mf.file_sha256(ROOT / "uv.lock")


def test_config_and_upstream_records(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\nb: [x, y]\n")
    r = mf.config_record(cfg)
    assert r["resolved"] == {"a": 1, "b": ["x", "y"]} and r["sha256"] == mf.file_sha256(cfg)
    assert mf.upstream_record(tmp_path / "none.json") == {"path": mf.rel_path(tmp_path / "none.json"), "missing": True}
    up = tmp_path / "up.json"
    up.write_text("{}")
    assert mf.upstream_record(up)["sha256"] == mf.file_sha256(up)


def test_write_manifest_is_atomic_and_keeps_previous(tmp_path):
    p = tmp_path / "m" / "x.json"
    first = mf.write_manifest(p, {"a": 1})
    assert first == {"a": 1} and not list(p.parent.glob("*.tmp"))
    old = mf.file_sha256(p)
    second = mf.write_manifest(p, {"a": 2})
    assert second["previous"] == old and json.loads(p.read_text()) == second


def test_run_record_fields(repo):
    r = mf.run_record(config=None, seed=3, argv=["x", "--y"], root=repo)
    assert r["schema"] == mf.SCHEMA and r["seed"] == 3 and r["argv"] == ["x", "--y"]
    assert r["git"]["commit"] == mf.git_state(repo)["commit"] and r["created_at"].endswith("+00:00")


def test_hub_revision_never_raises(monkeypatch):
    import huggingface_hub

    def boom(self, *a, **k):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", boom)
    assert mf.hub_dataset_revision("x/y") == {"revision": None, "error": "OSError: offline"}


def load_pipeline():
    spec = importlib.util.spec_from_file_location("data_pipeline", ROOT / "data" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage_manifests_chain_and_hash_local_inputs(tmp_path):
    pipeline = load_pipeline()
    cfg_path = ROOT / "configs" / "smoke.yaml"
    import yaml

    cfg = {**yaml.safe_load(cfg_path.read_text()), "output_dir": str(tmp_path)}
    config = mf.config_record(cfg_path)
    prep = pipeline.stage_manifest("prepare", cfg, config, tmp_path)
    files = prep["inputs"]["src_a"]["files"]
    assert files == {"tests/fixtures/src_a/docs.jsonl": mf.file_sha256(ROOT / "tests/fixtures/src_a/docs.jsonl")}
    dedup = pipeline.stage_manifest("dedup", cfg, config, tmp_path)
    assert dedup["upstream"]["missing"] is True  # prepare.json not written yet: recorded, not fatal
    mf.write_manifest(tmp_path / "manifests" / "prepare.json", prep)
    dedup = pipeline.stage_manifest("dedup", cfg, config, tmp_path)
    assert dedup["upstream"]["sha256"] == mf.file_sha256(tmp_path / "manifests" / "prepare.json")
    assert dedup["run"]["config"]["sha256"] == prep["run"]["config"]["sha256"]
    assert [pipeline.STAGE_INPUT[s][0] for s in ("dedup", "filter", "cap", "overlap")] == ["prepare", "dedup", "filter", "cap"]
