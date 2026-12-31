"""Offline unit tests for Hub config, card generation, bucket sync, and guarded publishing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from rai.cards import render_dataset_card, render_model_card, render_tokenizer_card
from rai.hub import (
    DEFAULT_HUB_CONFIG,
    ROOT,
    UPLOAD_IGNORE_PATTERNS,
    HubGuardError,
    assert_paths_safe_for_public,
    assert_release_allowed,
    build_bucket_uri,
    collect_upload_files,
    find_unverified_sources,
    load_hub_config,
    resolve_target,
    validate_hub_config,
)


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


publish_mod = _load_tool("publish")
sync_mod = _load_tool("sync_hub")


class FakeHfApi:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def create_repo(self, **kwargs):
        self.calls.append(("create_repo", kwargs))

    def create_branch(self, **kwargs):
        self.calls.append(("create_branch", kwargs))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))

    def upload_file(self, **kwargs):
        # Capture file content before temp file is removed
        content = Path(kwargs["path_or_fileobj"]).read_text(encoding="utf-8")
        self.calls.append(("upload_file", {**kwargs, "content": content}))


def _verified_manifest() -> dict:
    return {
        "name": "bpe-96k-ro70",
        "vocab_size": 96000,
        "ro_share": 0.7,
        "commit": "abc1234",
        "seed": 42,
        "sources": {
            "ro": {"ro.parquet": {"licence": "ODC-By 1.0", "verified": True}},
            "other": {"en.parquet": {"licence": "ODC-By 1.0", "verified": True}},
        },
    }


def _unverified_manifest() -> dict:
    m = _verified_manifest()
    m["sources"]["ro"]["ro.parquet"]["verified"] = False
    return m


def test_default_hub_config_validates():
    cfg = load_hub_config(DEFAULT_HUB_CONFIG)
    assert cfg["org"] == "rai-llm"
    assert cfg["repos"]["eval_fresh"]["visibility"] == "private"
    assert cfg["buckets"]["runs"]["private"] is True


def test_hub_config_rejects_secret_keys():
    cfg = load_hub_config(DEFAULT_HUB_CONFIG)
    cfg["hf_token"] = "hf_fake"
    with pytest.raises(HubGuardError, match="forbidden secret-like keys"):
        validate_hub_config(cfg)


def test_eval_fresh_cannot_be_forced_public():
    cfg = load_hub_config(DEFAULT_HUB_CONFIG)
    with pytest.raises(HubGuardError, match="permanently private"):
        resolve_target(cfg, "eval_fresh", force_public=True)


def test_cards_block_unverified_when_public_and_allow_draft_when_private():
    with pytest.raises(HubGuardError, match="unverified"):
        render_tokenizer_card(_unverified_manifest(), repo_id="rai-llm/rai-tokenizer", public=True)

    draft = render_tokenizer_card(_unverified_manifest(), repo_id="rai-llm/rai-tokenizer", public=False)
    assert "Private / Draft preview" in draft
    assert "abc1234" in draft

    pub = render_tokenizer_card(_verified_manifest(), repo_id="rai-llm/rai-tokenizer", public=True)
    assert "license: apache-2.0" in pub
    assert "Private / Draft preview" not in pub

    ds = render_dataset_card(_verified_manifest(), repo_id="rai-llm/rai-corpus-ro", public=True)
    assert "rai-llm/rai-corpus-ro" in ds

    mc = render_model_card(
        _verified_manifest(),
        repo_id="rai-llm/rai-1b-base",
        mix_cfg={"sources": {"ro_web": {"licence": "ODC-By 1.0", "verified": True}}},
        public=True,
    )
    assert "ro_web" in mc


def test_publish_blocks_unverified_public_and_private_paths(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tok_dir / "manifest.json").write_text(json.dumps(_unverified_manifest()), encoding="utf-8")

    # Public release blocked on unverified sources
    with pytest.raises(HubGuardError, match="unverified sources"):
        publish_mod.publish(kind="tokenizer", local_dir=tok_dir, target_name="tokenizer", dry_run=True)

    # Private preview allowed
    res = publish_mod.publish(
        kind="tokenizer", local_dir=tok_dir, target_name="tokenizer", force_private=True, dry_run=True
    )
    assert res["private"] is True
    assert res["dry_run"] is True

    # Now verify sources, but plant a heldout file -> must block public upload
    (tok_dir / "manifest.json").write_text(json.dumps(_verified_manifest()), encoding="utf-8")
    (tok_dir / "heldout_notes.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(HubGuardError, match="protected/private paths"):
        publish_mod.publish(kind="tokenizer", local_dir=tok_dir, target_name="tokenizer", dry_run=True)


def test_publish_model_checkpoint_branch_uses_fake_api(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "manifest.json").write_text(json.dumps(_verified_manifest()), encoding="utf-8")

    api = FakeHfApi()
    res = publish_mod.publish(
        kind="model",
        local_dir=ckpt,
        target_name="model_1b_base",
        revision="step-10000",
        api=api,
    )
    assert res["revision"] == "step-10000"
    call_names = [name for name, _ in api.calls]
    assert call_names == ["create_repo", "create_branch", "upload_folder", "upload_file"]
    assert api.calls[1][1]["branch"] == "step-10000"
    assert api.calls[3][1]["path_in_repo"] == "README.md"
    assert "abc1234" in api.calls[3][1]["content"]


def test_sync_hub_command_targets_private_bucket():
    cfg = load_hub_config(DEFAULT_HUB_CONFIG)
    uri = build_bucket_uri(cfg, "runs", "exp2/shards")
    assert uri == "hf://buckets/rai-llm/rai-runs/exp2/shards"

    cmd = sync_mod.build_sync_command(
        action="push",
        cfg=cfg,
        bucket="runs",
        local_dir="outputs/exp2",
        remote_prefix="exp2",
        dry_run=True,
        excludes=["*.tmp"],
    )
    assert "sync" in cmd
    assert "outputs/exp2" in cmd
    assert "hf://buckets/rai-llm/rai-runs/exp2" in cmd
    assert "--dry-run" in cmd
    assert "--exclude" in cmd


def test_export_leaderboard_from_neurograf_baseline(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("export_leaderboard", ROOT / "eval" / "export_leaderboard.py")
    assert spec and spec.loader
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)

    src = ROOT / "reports" / "baselines" / "neurograf_bpb.json"
    out_file = exp.export_eval_bundle(baselines_path=src, out_dir=tmp_path)
    rows = json.loads(out_file.read_text(encoding="utf-8"))
    assert [r["model"] for r in rows] == ["Neurograf-560M-Base", "Neurograf-1.5B-Base"]
    assert all(r["suite"] == "ro_bpb" and r["lower_is_better"] is True for r in rows)
    assert rows[1]["score"] < rows[0]["score"]
    assert (tmp_path / "baselines" / "neurograf_bpb.json").is_file()


@pytest.mark.parametrize(
    "bad_manifest",
    [
        {},
        {"commit": "abc1234"},
        {"commit": "abc1234", "sources": {}},
        {"commit": "abc1234", "sources": {"ro": {}}},
        {"commit": "abc1234", "sources": "not-a-dict"},
    ],
)
def test_zero_sources_fails_closed_for_public_release_and_cards(bad_manifest: dict):
    cfg = load_hub_config(DEFAULT_HUB_CONFIG)
    target = resolve_target(cfg, "model_1b_base")

    assert find_unverified_sources(manifest=bad_manifest) == ["<no training sources recorded>"]

    with pytest.raises(HubGuardError, match="unverified sources"):
        assert_release_allowed(
            target,
            files=["config.json"],
            private_patterns=cfg["private_path_patterns"],
            manifest=bad_manifest,
        )

    with pytest.raises(HubGuardError, match="unverified"):
        render_tokenizer_card(bad_manifest, repo_id="rai-llm/rai-tokenizer", public=True)

    with pytest.raises(HubGuardError, match="unverified"):
        render_model_card(bad_manifest, repo_id="rai-llm/rai-1b-base", public=True)

    with pytest.raises(HubGuardError, match="unverified"):
        render_dataset_card(bad_manifest, repo_id="rai-llm/rai-corpus-ro", public=True)


@pytest.mark.parametrize("dir_name", ["private", "eval_fresh", "heldout", "secret_dump"])
def test_private_directory_name_blocks_public_upload_even_with_innocent_files(tmp_path: Path, dir_name: str):
    cfg = load_hub_config(DEFAULT_HUB_CONFIG)
    sensitive_dir = tmp_path / dir_name
    sensitive_dir.mkdir()
    innocent = sensitive_dir / "data.json"
    innocent.write_text("{}", encoding="utf-8")

    with pytest.raises(HubGuardError, match="protected/private paths"):
        assert_paths_safe_for_public([innocent], cfg["private_path_patterns"], root=sensitive_dir)

    with pytest.raises(HubGuardError, match="protected/private paths"):
        publish_mod.publish(
            kind="dataset",
            local_dir=sensitive_dir,
            target_name="eval_results",
            dry_run=True,
        )


def test_repo_relative_private_parent_dir_blocks_public_upload():
    cfg = load_hub_config(DEFAULT_HUB_CONFIG)
    nested_private = ROOT / "eval" / "private" / "sub"
    innocent = nested_private / "data.json"
    with pytest.raises(HubGuardError, match="protected/private paths"):
        assert_paths_safe_for_public([innocent], cfg["private_path_patterns"], root=nested_private)


def test_shared_upload_ignore_patterns_exclude_venv_and_ruff_cache(tmp_path: Path):
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "config.json").write_text("{}", encoding="utf-8")
    (pkg_dir / "manifest.json").write_text(json.dumps(_verified_manifest()), encoding="utf-8")
    (pkg_dir / "mod.pyc").write_bytes(b"")
    for junk in (".venv/lib/x.py", ".ruff_cache/0.1/state", ".pytest_cache/v/cache", "__pycache__/a.pyc", ".git/HEAD"):
        p = pkg_dir / junk
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("junk", encoding="utf-8")

    collected = [p.relative_to(pkg_dir).as_posix() for p in collect_upload_files(pkg_dir)]
    assert collected == ["config.json", "manifest.json"]
    assert ".venv/**" in UPLOAD_IGNORE_PATTERNS
    assert ".ruff_cache/**" in UPLOAD_IGNORE_PATTERNS

    api = FakeHfApi()
    publish_mod.publish(kind="model", local_dir=pkg_dir, target_name="model_1b_base", api=api)
    upload_call = next(kwargs for name, kwargs in api.calls if name == "upload_folder")
    assert upload_call["ignore_patterns"] == list(UPLOAD_IGNORE_PATTERNS)
