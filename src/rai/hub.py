"""Hugging Face Hub layout, privacy/licence release guards, and bucket sync helpers (ADR 0007)."""

from __future__ import annotations

import fnmatch
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HUB_CONFIG = ROOT / "configs" / "release" / "hub.yaml"

# Defense-in-depth: these targets can never be published publicly regardless of flags.
ALWAYS_PRIVATE_TARGETS = frozenset({"eval_fresh"})

# Keys that must never appear in a committed Hub config (Constitution Principle IV).
FORBIDDEN_CONFIG_KEYS = frozenset({"token", "hf_token", "api_key", "secret", "secrets", "password"})

VALID_REPO_TYPES = frozenset({"model", "dataset", "space"})
VALID_VISIBILITIES = frozenset({"public", "private"})

# Shared ignore patterns for local upload collection and HfApi.upload_folder().
UPLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    ".git/**",
    "**/__pycache__/**",
    "*.pyc",
    ".pytest_cache/**",
    ".ruff_cache/**",
    ".venv/**",
)


class HubGuardError(ValueError):
    """Raised when a Hub config, release card, or upload violates ADR 0007 rules."""


def _find_forbidden_keys(obj: object, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            full = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in FORBIDDEN_CONFIG_KEYS:
                found.append(full)
            found.extend(_find_forbidden_keys(v, full))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_find_forbidden_keys(item, f"{prefix}[{i}]"))
    return found


def validate_hub_config(cfg: dict) -> None:
    """Validate `configs/release/hub.yaml` against ADR 0007 and Constitution Principle IV."""
    errors: list[str] = []
    if not isinstance(cfg, dict):
        raise HubGuardError("hub config must be a YAML mapping")

    forbidden = _find_forbidden_keys(cfg)
    if forbidden:
        errors.append(f"forbidden secret-like keys in hub config: {sorted(forbidden)}")

    org = cfg.get("org")
    if not isinstance(org, str) or not org.strip():
        errors.append("missing non-empty 'org'")
        org = ""

    buckets = cfg.get("buckets") or {}
    if not isinstance(buckets, dict):
        errors.append("'buckets' must be a mapping")
    else:
        for name, b in buckets.items():
            bid = b.get("id", "") if isinstance(b, dict) else ""
            if org and not str(bid).startswith(f"{org}/"):
                errors.append(f"bucket {name}: id {bid!r} must start with '{org}/'")
            if not isinstance(b, dict) or b.get("private") is not True:
                errors.append(f"bucket {name}: working buckets must set private: true")

    repos = cfg.get("repos") or {}
    if not isinstance(repos, dict) or not repos:
        errors.append("'repos' must be a non-empty mapping")
    else:
        for name, r in repos.items():
            if not isinstance(r, dict):
                errors.append(f"repo {name}: must be a mapping")
                continue
            rid = r.get("id", "")
            if org and not str(rid).startswith(f"{org}/"):
                errors.append(f"repo {name}: id {rid!r} must start with '{org}/'")
            rtype = r.get("type")
            if rtype not in VALID_REPO_TYPES:
                errors.append(f"repo {name}: invalid type {rtype!r} (expected {sorted(VALID_REPO_TYPES)})")
            vis = r.get("visibility")
            if vis not in VALID_VISIBILITIES:
                errors.append(f"repo {name}: invalid visibility {vis!r}")
            if (name in ALWAYS_PRIVATE_TARGETS or r.get("always_private")) and vis != "private":
                errors.append(f"repo {name}: always-private target must have visibility: private")
            if rtype == "space" and not r.get("sdk"):
                errors.append(f"space {name}: missing 'sdk'")

    patterns = cfg.get("private_path_patterns")
    if not isinstance(patterns, list) or not patterns:
        errors.append("'private_path_patterns' must be a non-empty list")

    if errors:
        raise HubGuardError("invalid hub config:\n  " + "\n  ".join(errors))


def load_hub_config(path: str | Path = DEFAULT_HUB_CONFIG) -> dict:
    """Load and validate a Hub layout YAML file."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate_hub_config(cfg)
    return cfg


def resolve_target(
    cfg: dict,
    target: str,
    *,
    force_private: bool = False,
    force_public: bool = False,
) -> dict:
    """Resolve a named repo target from `cfg`, enforcing always-private rules."""
    if force_private and force_public:
        raise HubGuardError("cannot pass both force_private and force_public")
    repos = cfg.get("repos") or {}
    if target not in repos:
        raise HubGuardError(f"unknown hub target {target!r}; known targets: {sorted(repos)}")
    raw = dict(repos[target])
    always_private = bool(raw.get("always_private")) or (target in ALWAYS_PRIVATE_TARGETS)
    if always_private and force_public:
        raise HubGuardError(f"target {target!r} ({raw['id']}) is permanently private and cannot be published publicly")
    if always_private or force_private:
        private = True
    elif force_public:
        private = False
    else:
        private = raw["visibility"] == "private"
    return {
        "name": target,
        "id": raw["id"],
        "type": raw["type"],
        "private": private,
        "always_private": always_private,
        "licence": raw.get("licence", cfg.get("default_licence", "apache-2.0")),
        "require_verified_sources": bool(raw.get("require_verified_sources", False)),
        "sdk": raw.get("sdk"),
        "hardware": raw.get("hardware"),
        "local_dir": raw.get("local_dir"),
    }


def _norm_posix(path: str | Path, root: Path | None = None) -> str:
    p = Path(path)
    if root is not None:
        try:
            p = p.resolve().relative_to(root.resolve())
        except ValueError:
            pass
    posix = p.as_posix()
    while posix.startswith("./"):
        posix = posix[2:]
    return posix


def _root_check_path(root: Path, repo_root: Path = ROOT) -> str:
    """Return the repo-relative path of `root` if inside `repo_root`, else its relative path or basename."""
    resolved = root.resolve()
    try:
        rel = resolved.relative_to(repo_root.resolve())
        if rel.parts:
            return rel.as_posix()
    except ValueError:
        pass
    if not root.is_absolute():
        return _norm_posix(root)
    return root.name


def check_paths_safe_for_public(
    paths: Iterable[str | Path],
    patterns: Iterable[str],
    *,
    root: Path | None = None,
) -> list[str]:
    """Return sorted list of paths matching any private path pattern (case-insensitive)."""
    pat_list = [p.lower() for p in patterns]
    candidates: list[str] = []
    if root is not None:
        root_norm = _root_check_path(root)
        if root_norm:
            candidates.append(root_norm)
    candidates.extend(_norm_posix(raw, root=root) for raw in paths)

    blocked: list[str] = []
    for norm in candidates:
        lower_full = norm.lower()
        parts = [part.lower() for part in Path(norm).parts]
        matched = False
        for pat in pat_list:
            if fnmatch.fnmatch(lower_full, pat) or any(fnmatch.fnmatch(part, pat) for part in parts):
                matched = True
                break
        if matched:
            blocked.append(norm)
    return sorted(set(blocked))


def assert_paths_safe_for_public(
    paths: Iterable[str | Path],
    patterns: Iterable[str],
    *,
    root: Path | None = None,
) -> None:
    """Raise HubGuardError if any path matches a private path pattern."""
    blocked = check_paths_safe_for_public(paths, patterns, root=root)
    if blocked:
        raise HubGuardError(
            "refusing public upload containing protected/private paths:\n  " + "\n  ".join(blocked)
        )


def _iter_source_entries(sources: object, prefix: str = "") -> Iterable[tuple[str, dict]]:
    """Yield (label, entry_dict) for flat or nested `sources` mappings in manifests / mix configs."""
    if not isinstance(sources, dict):
        return
    for key, val in sources.items():
        label = f"{prefix}.{key}" if prefix else str(key)
        if not isinstance(val, dict):
            continue
        if "verified" in val or "licence" in val or "license" in val or "sha256" in val:
            yield label, val
        elif any(isinstance(v, dict) for v in val.values()):
            yield from _iter_source_entries(val, prefix=label)
        elif val:
            yield label, val


def find_unverified_sources(
    manifest: dict | None = None,
    mix_cfg: dict | None = None,
) -> list[str]:
    """Return sorted source labels whose licence is missing or `verified` is not True.

    Fails closed by returning `["<no training sources recorded>"]` when zero source
    entries are inspected across `manifest` and `mix_cfg`.
    """
    inspected = 0
    unverified: list[str] = []
    for kind, doc in (("manifest", manifest), ("mix", mix_cfg)):
        if not isinstance(doc, dict):
            continue
        sources = doc.get("sources")
        if not isinstance(sources, dict):
            continue
        for label, entry in _iter_source_entries(sources):
            inspected += 1
            licence = entry.get("licence") or entry.get("license")
            if entry.get("verified") is not True or not licence:
                unverified.append(f"{kind}:{label}")
    if inspected == 0:
        return ["<no training sources recorded>"]
    return sorted(set(unverified))


def assert_release_allowed(
    target_cfg: dict,
    *,
    files: Iterable[str | Path],
    private_patterns: Iterable[str],
    manifest: dict | None = None,
    mix_cfg: dict | None = None,
    root: Path | None = None,
) -> None:
    """Enforce all ADR 0007 privacy and licence guards before publishing."""
    if target_cfg["private"]:
        return

    if target_cfg.get("always_private") or target_cfg.get("name") in ALWAYS_PRIVATE_TARGETS:
        raise HubGuardError(f"target {target_cfg['name']!r} can never be published publicly")

    assert_paths_safe_for_public(files, private_patterns, root=root)

    if target_cfg.get("require_verified_sources"):
        if manifest is None and mix_cfg is None:
            raise HubGuardError(
                f"public upload to {target_cfg['id']} requires a manifest or mix config to verify source licences"
            )
        unverified = find_unverified_sources(manifest=manifest, mix_cfg=mix_cfg)
        if unverified:
            raise HubGuardError(
                f"refusing public release to {target_cfg['id']}: unverified sources:\n  "
                + "\n  ".join(unverified)
            )


def _is_ignored_upload_path(rel_posix: str, patterns: Iterable[str] = UPLOAD_IGNORE_PATTERNS) -> bool:
    parts = Path(rel_posix).parts
    for pat in patterns:
        if fnmatch.fnmatch(rel_posix, pat):
            return True
        if pat.endswith("/**"):
            base = pat.removeprefix("**/").removesuffix("/**")
            if any(fnmatch.fnmatch(part, base) for part in parts[:-1]):
                return True
    return False


def collect_upload_files(path: str | Path) -> list[Path]:
    """Collect all files under a local file or directory, excluding UPLOAD_IGNORE_PATTERNS."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"upload path does not exist: {p}")
    if p.is_file():
        return [p]
    files: list[Path] = []
    for item in sorted(p.rglob("*")):
        if item.is_file() and not _is_ignored_upload_path(item.relative_to(p).as_posix()):
            files.append(item)
    return files


def load_json_if_exists(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def build_bucket_uri(cfg: dict, bucket_name: str = "runs", remote_prefix: str = "") -> str:
    """Resolve a private bucket URI `hf://buckets/<org>/<bucket>[/<prefix>]`."""
    buckets = cfg.get("buckets") or {}
    if bucket_name not in buckets:
        raise HubGuardError(f"unknown bucket {bucket_name!r}; known buckets: {sorted(buckets)}")
    b = buckets[bucket_name]
    if b.get("private") is not True:
        raise HubGuardError(f"bucket {bucket_name!r} is not marked private")
    base = f"hf://buckets/{b['id'].strip('/')}"
    clean = remote_prefix.strip("/")
    return f"{base}/{clean}" if clean else base


def hf_cli_executable() -> list[str]:
    """Return command prefix invoking the `hf` CLI from the current Python environment."""
    hf_bin = Path(sys.executable).parent / "hf"
    if hf_bin.is_file():
        return [str(hf_bin)]
    return [sys.executable, "-m", "huggingface_hub.cli.hf"]
