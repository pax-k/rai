"""Guarded Hugging Face Hub publisher for Rai releases and Spaces (ADR 0007, roadmap R3).

Examples:
    uv run python tools/publish.py tokenizer artifacts/tokenizers/bpe-96k-ro70 --dry-run
    uv run python tools/publish.py tokenizer artifacts/tokenizers/bpe-96k-ro70 --private --dry-run
    uv run python tools/publish.py model outputs/1b --target model_1b_base --revision step-10000 --mix configs/mix/prototype.yaml --dry-run
    uv run python tools/publish.py dataset outputs/eval --target eval_results --dry-run
    uv run python tools/publish.py space spaces/tokenizer-demo --target tokenizer_demo --dry-run
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import huggingface_hub
import yaml

from rai.cards import (
    render_dataset_card,
    render_model_card,
    render_tokenizer_card,
    resolve_tokenizer_repo,
    tokenizer_card,
)
from rai.hub import (
    DEFAULT_HUB_CONFIG,
    HubGuardError,
    assert_release_allowed,
    collect_upload_files,
    load_hub_config,
    load_json_if_exists,
    resolve_target,
)
from rai.manifest import config_record, file_sha256, git_state, rel_path, run_record, upstream_record, write_manifest
from rai.mix import load_mix

FROZEN_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "manifest.json",
    "FROZEN.json",
)
STAGED_FILES = (*FROZEN_FILES, "README.md")


class PublishError(Exception):
    """Raised when a frozen tokenizer release safety gate or precondition fails."""


def _load_json_file(path: Path, label: str) -> dict:
    if not path.is_file():
        raise PublishError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise PublishError(f"could not read {label} ({path}): {e}") from e
    if not isinstance(data, dict):
        raise PublishError(f"{label} must be a JSON object: {path}")
    return data


def _load_raw_hub_yaml(path: Path) -> dict:
    if not path.is_file():
        raise PublishError(f"hub config not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise PublishError(f"could not read hub config ({path}): {e}") from e
    if not isinstance(data, dict):
        raise PublishError(f"hub config must be a YAML mapping: {path}")
    return data


def find_frozen_dir(frozen_root: Path) -> Path:
    if not frozen_root.is_dir():
        raise PublishError(f"frozen tokenizer directory not found: {frozen_root}")
    candidates = sorted(
        p for p in frozen_root.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / "FROZEN.json").is_file()
    )
    if not candidates:
        raise PublishError(f"no frozen tokenizer (containing FROZEN.json) found in {frozen_root}")
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise PublishError(f"multiple frozen tokenizers found in {frozen_root}: {names}")
    return candidates[0]


def unverified_sources(manifest: dict) -> list[str]:
    """Return paths of training sources in `manifest['sources']` lacking `verified: true`."""
    sources = manifest.get("sources")
    if not isinstance(sources, dict) or not sources:
        return ["<no training sources recorded>"]

    total = 0
    unverified: list[str] = []
    for key, val in sources.items():
        if not isinstance(val, dict):
            continue
        if "verified" in val:
            total += 1
            if val.get("verified") is not True:
                unverified.append(str(key))
        else:
            for src_path, meta in val.items():
                total += 1
                if not isinstance(meta, dict) or meta.get("verified") is not True:
                    unverified.append(str(src_path))
    if total == 0:
        return ["<no training sources recorded>"]
    return sorted(unverified)


def publish_tokenizer(
    *,
    dry_run: bool = False,
    public: bool = False,
    hub_config_path: Path = DEFAULT_HUB_CONFIG,
    frozen_root: Path = Path("tokenizer/frozen"),
    gate_path: Path = Path("reports/tokenizer/gate.json"),
    exp2_path: Path = Path("reports/exp2/bpb.json"),
    out_dir: Path = Path("outputs/release/tokenizer"),
    run_argv: list[str] | None = None,
) -> dict:
    """Validate frozen tokenizer release gates, stage files + card, and optionally upload to Hub."""
    frozen_dir = find_frozen_dir(frozen_root)
    missing = [name for name in FROZEN_FILES if not (frozen_dir / name).is_file()]
    if missing:
        raise PublishError(f"frozen tokenizer {frozen_dir} is missing required file(s): {', '.join(missing)}")

    frozen = _load_json_file(frozen_dir / "FROZEN.json", "FROZEN.json")
    manifest = _load_json_file(frozen_dir / "manifest.json", "frozen manifest.json")
    gate = _load_json_file(gate_path, "gate report")
    exp2 = _load_json_file(exp2_path, "exp2 report")
    hub_cfg = _load_raw_hub_yaml(hub_config_path)

    expected_sha = frozen.get("tokenizer_json_sha256")
    actual_sha = file_sha256(frozen_dir / "tokenizer.json")
    if not expected_sha or actual_sha != expected_sha:
        raise PublishError(
            f"tokenizer.json sha256 mismatch: got {actual_sha}, expected {expected_sha} from FROZEN.json"
        )
    for fname, expected in (frozen.get("files") or {}).items():
        fpath = frozen_dir / fname
        if fpath.is_file() and file_sha256(fpath) != expected:
            raise PublishError(f"{fname} sha256 mismatch against FROZEN.json")

    state = git_state()
    if state.get("dirty"):
        raise PublishError("working tree is dirty; commit or clean changes before publishing")

    status = str(frozen.get("status", ""))
    if public:
        if status != "final":
            raise PublishError(f"cannot publish publicly while tokenizer status is {status!r} (must be 'final')")
        bad_sources = unverified_sources(manifest)
        if bad_sources:
            raise PublishError(
                "cannot publish publicly with unverified training sources (ADR 0007): "
                + ", ".join(bad_sources)
            )
        patterns = hub_cfg.get("private_path_patterns") or []
        for fname in STAGED_FILES:
            for pat in patterns:
                if fnmatch.fnmatch(fname, str(pat)):
                    raise PublishError(f"staged file {fname!r} matches private_path_patterns ({pat!r})")

    org, repo = resolve_tokenizer_repo(hub_cfg)
    token = os.environ.get("HF_TOKEN")

    if not dry_run:
        if not org:
            raise PublishError("hub.yaml `org` is null; set an organisation before uploading (ADR 0007)")
        if not token:
            raise PublishError("HF_TOKEN environment variable is unset")

    card_text = tokenizer_card(frozen_dir, gate, exp2, hub_cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in FROZEN_FILES:
        shutil.copy2(frozen_dir / fname, out_dir / fname)
    (out_dir / "README.md").write_text(card_text, encoding="utf-8")

    staged_hashes = {fname: file_sha256(out_dir / fname) for fname in STAGED_FILES}
    for fname, sha in staged_hashes.items():
        print(f"{sha}  {fname}")

    repo_id = f"{org}/{repo}" if org else f"<org>/{repo}"
    visibility = "public" if public else "private"
    if dry_run:
        print(f"dry-run: staged {len(STAGED_FILES)} files in {out_dir} for {repo_id} ({visibility})")
        return {
            "dry_run": True,
            "repo_id": repo_id,
            "private": not public,
            "staged_files": staged_hashes,
        }

    commit_message = f"tokenizer {status} {actual_sha[:12]}"
    api = huggingface_hub.HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=not public, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        allow_patterns=list(STAGED_FILES),
    )
    commit_oid = getattr(commit_info, "oid", None)

    release_manifest = {
        "target": "tokenizer",
        "name": frozen["name"],
        "status": status,
        "repo_id": repo_id,
        "private": not public,
        "commit_message": commit_message,
        "hub_commit_oid": commit_oid,
        "tokenizer_json_sha256": actual_sha,
        "frozen_dir": rel_path(frozen_dir),
        "frozen_json_sha256": file_sha256(frozen_dir / "FROZEN.json"),
        "frozen_manifest": upstream_record(frozen_dir / "manifest.json"),
        "staged_files": staged_hashes,
        "run": run_record(config=config_record(hub_config_path), argv=run_argv),
    }
    write_manifest(out_dir / "manifest.json", release_manifest)
    print(f"published {repo_id} ({visibility}) commit={commit_oid}")
    return release_manifest


def _render_card_for_kind(
    kind: str,
    *,
    target_cfg: dict,
    github_repo: str,
    manifest: dict | None,
    mix_cfg: dict | None,
) -> str | None:
    if kind == "space":
        return None
    doc = manifest or {}
    public = not target_cfg["private"]
    if kind == "tokenizer":
        return render_tokenizer_card(
            doc,
            repo_id=target_cfg["id"],
            github_repo=github_repo,
            licence=target_cfg["licence"],
            public=public,
        )
    if kind == "model":
        return render_model_card(
            doc,
            repo_id=target_cfg["id"],
            mix_cfg=mix_cfg,
            github_repo=github_repo,
            licence=target_cfg["licence"],
            public=public,
        )
    if kind == "dataset":
        return render_dataset_card(
            doc,
            repo_id=target_cfg["id"],
            mix_cfg=mix_cfg,
            github_repo=github_repo,
            licence=target_cfg["licence"],
            public=public,
        )
    return None


def publish(
    *,
    kind: str,
    local_dir: Path,
    target_name: str,
    hub_config_path: Path = DEFAULT_HUB_CONFIG,
    manifest_path: Path | None = None,
    mix_path: Path | None = None,
    revision: str | None = None,
    force_private: bool = False,
    force_public: bool = False,
    commit_message: str | None = None,
    dry_run: bool = False,
    api=None,
) -> dict:
    """Validate ADR 0007 rules, render card if applicable, and upload to Hugging Face Hub."""
    cfg = load_hub_config(hub_config_path)
    target_cfg = resolve_target(cfg, target_name, force_private=force_private, force_public=force_public)

    expected_type = "model" if kind in ("tokenizer", "model") else kind
    if target_cfg["type"] != expected_type:
        raise HubGuardError(
            f"target {target_name!r} has type {target_cfg['type']!r}, expected {expected_type!r} for kind {kind!r}"
        )

    files = collect_upload_files(local_dir)
    if manifest_path is None and (local_dir / "manifest.json").is_file():
        manifest_path = local_dir / "manifest.json"
    manifest = load_json_if_exists(manifest_path)
    mix_cfg = load_mix(mix_path) if mix_path is not None else None

    assert_release_allowed(
        target_cfg,
        files=files,
        private_patterns=cfg["private_path_patterns"],
        manifest=manifest,
        mix_cfg=mix_cfg,
        root=local_dir,
    )

    card_text = _render_card_for_kind(
        kind,
        target_cfg=target_cfg,
        github_repo=cfg.get("github_repo", "pax-k/rai"),
        manifest=manifest,
        mix_cfg=mix_cfg,
    )

    summary = {
        "repo_id": target_cfg["id"],
        "repo_type": target_cfg["type"],
        "private": target_cfg["private"],
        "revision": revision or "main",
        "files_count": len(files),
        "generated_card": card_text is not None,
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()

    create_kwargs: dict = {
        "repo_id": target_cfg["id"],
        "repo_type": target_cfg["type"],
        "private": target_cfg["private"],
        "exist_ok": True,
    }
    if target_cfg["type"] == "space" and target_cfg.get("sdk"):
        create_kwargs["space_sdk"] = target_cfg["sdk"]
    api.create_repo(**create_kwargs)

    if revision and revision != "main":
        api.create_branch(
            repo_id=target_cfg["id"],
            repo_type=target_cfg["type"],
            branch=revision,
            exist_ok=True,
        )

    msg = commit_message or f"Publish {kind} ({target_cfg['id']})"
    api.upload_folder(
        repo_id=target_cfg["id"],
        repo_type=target_cfg["type"],
        folder_path=str(local_dir),
        revision=revision,
        commit_message=msg,
        ignore_patterns=[".git*", "**/__pycache__/**", "*.pyc", ".pytest_cache/**"],
    )

    if card_text is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as tmp:
            tmp.write(card_text)
            tmp_path = Path(tmp.name)
        try:
            api.upload_file(
                repo_id=target_cfg["id"],
                repo_type=target_cfg["type"],
                path_or_fileobj=str(tmp_path),
                path_in_repo="README.md",
                revision=revision,
                commit_message=f"Update README.md card for {target_cfg['id']}",
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Guarded Hugging Face Hub publisher for Rai (ADR 0007).")
    parser.add_argument("--config", type=Path, default=DEFAULT_HUB_CONFIG, help="Path to hub.yaml")
    sub = parser.add_subparsers(dest="kind", required=True)

    defaults = {
        "tokenizer": "tokenizer",
        "model": "model_1b_base",
        "dataset": "eval_results",
        "space": "tokenizer_demo",
    }
    for kind, default_target in defaults.items():
        p = sub.add_parser(kind, help=f"Publish a {kind} directory to Hugging Face Hub")
        if kind == "tokenizer":
            p.add_argument(
                "local_dir",
                type=Path,
                nargs="?",
                default=None,
                help="Local tokenizer directory (omit to stage and publish tokenizer/frozen/<name>)",
            )
            p.add_argument("--hub-config", type=Path, default=None, help="Path to hub.yaml (frozen mode)")
            p.add_argument("--frozen-root", type=Path, default=Path("tokenizer/frozen"))
            p.add_argument("--gate", type=Path, default=Path("reports/tokenizer/gate.json"))
            p.add_argument("--exp2", type=Path, default=Path("reports/exp2/bpb.json"))
            p.add_argument("--out", type=Path, default=Path("outputs/release/tokenizer"))
        else:
            p.add_argument("local_dir", type=Path, help=f"Local {kind} directory")
        p.add_argument("--target", default=default_target, help=f"Target key in hub.yaml (default: {default_target})")
        p.add_argument("--manifest", type=Path, default=None, help="Manifest JSON path (default: <local_dir>/manifest.json)")
        p.add_argument("--mix", type=Path, default=None, help="Training mix YAML path for licence verification")
        p.add_argument("--revision", default=None, help="Target branch (e.g. step-10000 for intermediate checkpoints)")
        vis = p.add_mutually_exclusive_group()
        vis.add_argument("--private", action="store_true", help="Force private visibility")
        vis.add_argument("--public", action="store_true", help="Force public visibility (blocked on always_private targets)")
        p.add_argument("--message", default=None, help="Hub commit message")
        p.add_argument("--dry-run", action="store_true", help="Run all guards and card generation without uploading")

    args = parser.parse_args(argv)
    run_argv = sys.argv if argv is None else [sys.argv[0], *argv]

    if args.kind == "tokenizer" and args.local_dir is None:
        hub_cfg_path = args.hub_config if args.hub_config is not None else args.config
        try:
            publish_tokenizer(
                dry_run=args.dry_run,
                public=args.public,
                hub_config_path=hub_cfg_path,
                frozen_root=args.frozen_root,
                gate_path=args.gate,
                exp2_path=args.exp2,
                out_dir=args.out,
                run_argv=run_argv,
            )
        except PublishError as exc:
            raise SystemExit(f"error: {exc}") from exc
        return 0

    try:
        result = publish(
            kind=args.kind,
            local_dir=args.local_dir,
            target_name=args.target,
            hub_config_path=args.config,
            manifest_path=args.manifest,
            mix_path=args.mix,
            revision=args.revision,
            force_private=args.private,
            force_public=args.public,
            commit_message=args.message,
            dry_run=args.dry_run,
        )
    except (HubGuardError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    mode = "DRY RUN" if result["dry_run"] else "PUBLISHED"
    vis_label = "private" if result["private"] else "public"
    print(
        f"[{mode}] {result['repo_type']} {result['repo_id']}@{result['revision']} "
        f"({vis_label}, {result['files_count']} files, card={result['generated_card']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
