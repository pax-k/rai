"""Coordinator-side Hugging Face Hub proxy & ADR 0007 privacy/path-traversal guards (ADR 0010).

Community workers NEVER receive `HF_WRITE_TOKEN`. Instead:
- Workers pull non-private streams using a scoped read-only token (guarded against `eval_fresh`,
  `heldout`, `team`, `removed`, `.env`, etc.).
- Workers upload artifacts to the Coordinator VPS, which validates paths and SHA-256 checksums
  before pushing to `hf://buckets/rai-llm/rai-runs/community/<job_id>/` or `rai-llm/rai-eval-results`.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from rai.hub import (
    DEFAULT_HUB_CONFIG,
    HubGuardError,
    assert_paths_safe_for_public,
    build_bucket_uri,
    hf_cli_executable,
    load_hub_config,
)

# Dedicated non-private bucket/repo for community worker stream pulls (ADR 0010).
# Workers NEVER receive read credentials for the private `rai-llm/rai-runs` bucket.
DEFAULT_STREAMS_BUCKET_ID = "rai-llm/rai-streams"

# Extra defense-in-depth patterns never allowed in community worker streams or uploads.
EXTRA_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "*.key",
    "*.pem",
    "*id_rsa*",
    "*id_ed25519*",
    "*wandb*",
    "*admin_token*",
    "*worker_token*",
)


class ComputePrivacyError(ValueError):
    """Raised when a worker stream prefix or uploaded artifact violates path or privacy rules."""


def all_forbidden_patterns(hub_cfg: dict | None = None) -> list[str]:
    """Combine ADR 0007 `private_path_patterns` with compute-network defense-in-depth patterns."""
    cfg = hub_cfg if hub_cfg is not None else load_hub_config(DEFAULT_HUB_CONFIG)
    base = list(cfg.get("private_path_patterns") or [])
    for pat in EXTRA_FORBIDDEN_PATTERNS:
        if pat not in base:
            base.append(pat)
    return base


def validate_safe_relpath(rel_path: str, forbidden_patterns: Iterable[str] | None = None) -> str:
    """Validate and normalize a relative POSIX path for artifact uploads or stream prefixes.

    Rejects:
    - empty paths, null bytes, backslashes, leading slashes, Windows drive prefixes
    - any `.` or `..` traversal segment
    - any path matching ADR 0007 `private_path_patterns`
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ComputePrivacyError("path must be a non-empty string")
    if "\x00" in rel_path or "\\" in rel_path:
        raise ComputePrivacyError(f"path contains illegal character: {rel_path!r}")
    if rel_path.startswith("/") or (len(rel_path) >= 2 and rel_path[1] == ":"):
        raise ComputePrivacyError(f"absolute paths are forbidden: {rel_path!r}")

    parts = [p for p in rel_path.split("/") if p != ""]
    if not parts:
        raise ComputePrivacyError(f"path resolves to empty: {rel_path!r}")
    for part in parts:
        if part in (".", ".."):
            raise ComputePrivacyError(f"path traversal segment forbidden: {rel_path!r}")

    norm = PurePosixPath(*parts).as_posix()
    patterns = list(forbidden_patterns) if forbidden_patterns is not None else all_forbidden_patterns()
    try:
        assert_paths_safe_for_public([norm], patterns)
    except HubGuardError as exc:
        raise ComputePrivacyError(f"path violates ADR 0007 privacy guard: {norm!r}") from exc
    return norm


def validate_stream_prefix_for_workers(
    prefix: str,
    hub_cfg: dict | None = None,
    *,
    streams_bucket_id: str | None = None,
) -> str:
    """Ensure a stream prefix distributed to community workers is scoped to the non-private streams bucket.

    Accepts either:
    - a relative prefix under `streams/...` (scoped inside `streams_bucket_id`), or
    - a full `hf://buckets/<streams_bucket_id>/streams/...` URI pointing exclusively at `streams_bucket_id`.

    Rejects any URI pointing at a different bucket/repo (such as the private `rai-llm/rai-runs` bucket),
    any relative path outside `streams/`, and any path matching ADR 0007 `private_path_patterns`.
    """
    if not isinstance(prefix, str) or not prefix.strip():
        raise ComputePrivacyError("stream prefix must be a non-empty string")

    target_bucket = (streams_bucket_id or os.environ.get("RAI_STREAMS_BUCKET") or DEFAULT_STREAMS_BUCKET_ID).strip("/")
    raw = prefix.strip()
    expected_uri_prefix = f"hf://buckets/{target_bucket}/"
    if raw.startswith("hf://"):
        if not raw.startswith(expected_uri_prefix):
            raise ComputePrivacyError(
                f"stream URI {raw!r} is outside dedicated worker streams bucket {expected_uri_prefix!r}"
            )
        raw = raw[len(expected_uri_prefix) :]

    patterns = all_forbidden_patterns(hub_cfg)
    norm = validate_safe_relpath(raw, patterns)
    parts = norm.split("/")
    if "rai-runs" in parts:
        raise ComputePrivacyError(f"stream prefix cannot reference private runs bucket: {norm!r}")
    if parts[0] != "streams" or len(parts) < 2:
        raise ComputePrivacyError(
            f"stream prefix must be scoped under 'streams/<name>' in {target_bucket!r}, got {norm!r}"
        )
    return norm


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HfUploadProxy:
    """Uploads validated worker artifacts from the Coordinator VPS to Rai's private HF bucket."""

    def __init__(
        self,
        *,
        hub_config_path: Path = DEFAULT_HUB_CONFIG,
        write_token: str | None = None,
        read_token: str | None = None,
        streams_bucket_id: str | None = None,
        dry_run: bool = False,
    ) -> None:
        self.hub_cfg = load_hub_config(hub_config_path)
        self.write_token = write_token or os.environ.get("HF_WRITE_TOKEN", "")
        self.read_token = read_token or os.environ.get("HF_READ_TOKEN", "")
        self.streams_bucket_id = (
            streams_bucket_id or os.environ.get("RAI_STREAMS_BUCKET") or DEFAULT_STREAMS_BUCKET_ID
        ).strip("/")
        private_runs_id = str((self.hub_cfg.get("buckets") or {}).get("runs", {}).get("id", "")).strip("/")
        if not self.streams_bucket_id or self.streams_bucket_id == private_runs_id:
            raise ComputePrivacyError(
                f"worker streams bucket ({self.streams_bucket_id!r}) must be separate from private runs bucket "
                f"({private_runs_id!r})"
            )
        self.dry_run = dry_run
        self.forbidden_patterns = all_forbidden_patterns(self.hub_cfg)

    def bucket_uri(self, remote_prefix: str = "") -> str:
        return build_bucket_uri(self.hub_cfg, bucket_name="runs", remote_prefix=remote_prefix)

    def streams_bucket_uri(self, remote_prefix: str = "") -> str:
        base = f"hf://buckets/{self.streams_bucket_id}"
        clean = remote_prefix.strip("/")
        return f"{base}/{clean}" if clean else base

    def build_push_command(self, local_dir: Path, remote_prefix: str) -> list[str]:
        safe_prefix = validate_safe_relpath(remote_prefix, self.forbidden_patterns)
        uri = self.bucket_uri(safe_prefix)
        cmd = [*hf_cli_executable(), "sync", str(local_dir), uri]
        if self.dry_run:
            cmd.append("--dry-run")
        return cmd

    def sync_job_artifacts(self, local_dir: Path, job_id: str, remote_prefix: str = "") -> tuple[bool, str]:
        """Push a job's validated artifact directory to `hf://buckets/rai-llm/rai-runs/...`."""
        prefix = remote_prefix.strip() or f"community/{job_id}"
        safe_prefix = validate_safe_relpath(prefix, self.forbidden_patterns)
        target_uri = self.bucket_uri(safe_prefix)

        if not local_dir.is_dir():
            raise FileNotFoundError(f"artifact directory not found: {local_dir}")

        # Re-check every file inside local_dir before syncing.
        for file_path in local_dir.rglob("*"):
            if file_path.is_file():
                rel = file_path.relative_to(local_dir).as_posix()
                validate_safe_relpath(rel, self.forbidden_patterns)

        if self.dry_run:
            return True, target_uri

        if not self.write_token:
            return False, "HF_WRITE_TOKEN is not configured on the coordinator"

        cmd = self.build_push_command(local_dir, safe_prefix)
        env = dict(os.environ)
        env["HF_TOKEN"] = self.write_token
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "hf sync failed").strip()
            return False, err[:500]
        return True, target_uri
