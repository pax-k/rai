"""Run provenance: one record of code, config, data and environment for every run (spec 002).

Constitution principle VI: every pipeline, training and evaluation run records its config, seed,
data version and commit. Scripts call `run_record` and put the result under a `run` key next to
their own fields, then save with `write_manifest`:

    from rai.manifest import config_record, run_record, write_manifest
    manifest = {"stage": "dedup", "run": run_record(config=config_record(path), seed=None), ...}
    write_manifest(out / "manifests" / "dedup.json", manifest)

Nothing here needs the network to succeed; a failed Hub lookup records null and the reason.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import yaml

SCHEMA = 1
ROOT = Path(__file__).resolve().parents[2]

# Packages whose versions can change a result; null in the record when not installed.
RECORDED_PACKAGES = (
    "datatrove",
    "tokenizers",
    "transformers",
    "huggingface-hub",
    "pyarrow",
    "numpy",
    "fasttext-numpy2-wheel",  # GlotLID
    "lm-eval",
    "torch",
    "nanotron",
)


def rel_path(path: str | Path, root: Path = ROOT) -> str:
    """The path relative to `root` when it is inside it, else absolute; never cwd-dependent."""
    p = Path(path).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def git_state(cwd: str | Path = ROOT) -> dict:
    """{commit, dirty, changed}: HEAD, whether the tree has changes, and the changed paths.

    Outside git (or without git installed): commit "unknown", dirty null, changed empty.
    """
    cwd = Path(cwd)
    try:
        head = _git(["rev-parse", "HEAD"], cwd).strip()
        porcelain = _git(["status", "--porcelain", "--untracked-files=all"], cwd)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None, "changed": []}
    changed = sorted(line[3:] for line in porcelain.splitlines() if line.strip())
    return {"commit": head, "dirty": bool(changed), "changed": changed}


def git_commit(cwd: str | Path | None = None) -> str:
    """HEAD, with "-dirty" when the working tree has changes; "unknown" outside git (spec 001's format)."""
    s = git_state(Path.cwd() if cwd is None else cwd)
    return s["commit"] + ("-dirty" if s["dirty"] else "")


def package_versions(names: tuple[str, ...] = RECORDED_PACKAGES) -> dict[str, str | None]:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def environment(root: Path = ROOT) -> dict:
    lock = root / "uv.lock"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "uv_lock_sha256": file_sha256(lock) if lock.is_file() else None,
        "packages": package_versions(),
    }


def config_record(path: str | Path) -> dict:
    """{path, sha256, resolved}: the config file as read, so a later edit cannot rewrite history."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    resolved = yaml.safe_load(text) if p.suffix in (".yaml", ".yml") else json.loads(text)
    return {"path": rel_path(p), "sha256": file_sha256(p), "resolved": resolved}


def upstream_record(path: str | Path) -> dict:
    """{path, sha256} of another run's manifest, or {path, missing: true} when it does not exist."""
    p = Path(path)
    if not p.is_file():
        return {"path": rel_path(p), "missing": True}
    return {"path": rel_path(p), "sha256": file_sha256(p)}


def files_record(paths) -> dict[str, str]:
    """{relative path: sha256} for local input files, sorted by path."""
    return {rel_path(p): file_sha256(p) for p in sorted(str(p) for p in paths)}


def hub_dataset_revision(repo_id: str, timeout: float = 10.0) -> dict:
    """{revision, error}: the commit a Hub dataset resolves to now; revision null when unreachable."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(repo_id, timeout=timeout)
        return {"revision": info.sha, "error": None}
    except Exception as e:  # noqa: BLE001 - provenance must never fail the run (FR-006)
        return {"revision": None, "error": f"{type(e).__name__}: {e}"[:300]}


def run_record(*, config: dict | None = None, seed: int | None = None, argv: list[str] | None = None,
               root: Path = ROOT) -> dict:
    """The shared provenance of one run: schema, time, argv, git state, environment, config, seed."""
    return {
        "schema": SCHEMA,
        "created_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "argv": list(sys.argv if argv is None else argv),
        "git": git_state(root),
        "environment": environment(root),
        "config": config,
        "seed": seed,
    }


def write_manifest(path: str | Path, manifest: dict) -> dict:
    """Write `manifest` as JSON atomically; when replacing a file, record its sha256 as `previous`.

    Returns what was written.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = dict(manifest)
    if p.is_file():
        data["previous"] = file_sha256(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return data
