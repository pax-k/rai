"""SQLite (WAL) persistence for Rai's sole-operator community compute coordinator (ADR 0010)."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rai.compute.schema import (
    ArtifactRecord,
    GpuDevice,
    JobInfo,
    SwarmInfo,
    VolunteerInfo,
    WorkerInfo,
)


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def verify_token(raw_token: str, expected_sha256: str) -> bool:
    return hmac.compare_digest(hash_token(raw_token), expected_sha256)


def generate_token(prefix: str = "rai_w_") -> str:
    return prefix + secrets.token_urlsafe(24)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS volunteers (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    token_sha256 TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'active',
    tailscale_tag TEXT NOT NULL DEFAULT 'tag:rai-worker',
    created_at TEXT NOT NULL,
    revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS workers (
    id TEXT PRIMARY KEY,
    volunteer_id TEXT NOT NULL REFERENCES volunteers(id),
    hostname TEXT NOT NULL,
    tailscale_ip TEXT NOT NULL DEFAULT '',
    gpus_json TEXT NOT NULL DEFAULT '[]',
    gpu_count INTEGER NOT NULL DEFAULT 0,
    total_vram_gb REAL NOT NULL DEFAULT 0.0,
    max_gpu_vram_gb REAL NOT NULL DEFAULT 0.0,
    gpu_tier TEXT NOT NULL DEFAULT 'default',
    cache_free_gb REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'online',
    current_job_id TEXT,
    last_heartbeat TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS swarms (
    id TEXT PRIMARY KEY,
    shape TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    group_size INTEGER NOT NULL,
    min_replica_size INTEGER NOT NULL,
    sync_steps INTEGER NOT NULL,
    lighthouse_url TEXT NOT NULL,
    lighthouse_port INTEGER NOT NULL,
    hf_stream_prefix TEXT NOT NULL,
    hf_checkpoint_prefix TEXT NOT NULL,
    anchor_worker_id TEXT,
    config_toml TEXT NOT NULL,
    config_sha256 TEXT NOT NULL,
    git_commit TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    swarm_id TEXT REFERENCES swarms(id),
    replica_id INTEGER,
    payload_json TEXT NOT NULL,
    min_vram_gb INTEGER NOT NULL DEFAULT 0,
    min_gpus INTEGER NOT NULL DEFAULT 1,
    gpu_tier TEXT,
    pinned_worker_id TEXT,
    priority INTEGER NOT NULL DEFAULT 10,
    status TEXT NOT NULL DEFAULT 'queued',
    assigned_worker_id TEXT REFERENCES workers(id),
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    git_commit TEXT NOT NULL DEFAULT '',
    hf_upload_prefix TEXT NOT NULL DEFAULT '',
    result_summary_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    hf_synced INTEGER NOT NULL DEFAULT 0,
    hf_target TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_priority ON jobs(status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_swarm ON jobs(swarm_id);
CREATE INDEX IF NOT EXISTS idx_workers_status ON workers(status, last_heartbeat);
"""


class ComputeStore:
    """Thread-safe SQLite WAL state store for the compute coordinator."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Volunteers
    # ------------------------------------------------------------------

    def create_volunteer(
        self,
        *,
        display_name: str,
        note: str = "",
        tailscale_tag: str = "tag:rai-worker",
    ) -> tuple[VolunteerInfo, str]:
        vid = f"vol_{uuid.uuid4().hex[:10]}"
        raw_token = generate_token("rai_w_")
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO volunteers (id, display_name, note, token_sha256, status, tailscale_tag, created_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?)
                """,
                (vid, display_name, note, hash_token(raw_token), tailscale_tag, now),
            )
            row = self._conn.execute("SELECT * FROM volunteers WHERE id = ?", (vid,)).fetchone()
        return self._row_to_volunteer(row), raw_token

    def authenticate_volunteer(self, raw_token: str) -> VolunteerInfo | None:
        if not raw_token:
            return None
        digest = hash_token(raw_token)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM volunteers WHERE token_sha256 = ? AND status = 'active'",
                (digest,),
            ).fetchone()
        if row is None or not verify_token(raw_token, row["token_sha256"]):
            return None
        return self._row_to_volunteer(row)

    def list_volunteers(self) -> list[VolunteerInfo]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM volunteers ORDER BY created_at DESC").fetchall()
        return [self._row_to_volunteer(r) for r in rows]

    def revoke_volunteer(self, volunteer_id: str) -> VolunteerInfo | None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "UPDATE volunteers SET status = 'revoked', revoked_at = ? WHERE id = ?",
                    (now, volunteer_id),
                )
                if cur.rowcount == 0:
                    self._conn.execute("ROLLBACK")
                    return None
                # Mark any workers belonging to this volunteer offline and release their jobs.
                worker_rows = self._conn.execute(
                    "SELECT id FROM workers WHERE volunteer_id = ?",
                    (volunteer_id,),
                ).fetchall()
                for wr in worker_rows:
                    self._release_worker_jobs_locked(wr["id"], now, reason="volunteer revoked")
                    self._conn.execute(
                        "UPDATE workers SET status = 'offline', current_job_id = NULL WHERE id = ?",
                        (wr["id"],),
                    )
                row = self._conn.execute("SELECT * FROM volunteers WHERE id = ?", (volunteer_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self._row_to_volunteer(row)

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------

    def register_worker(
        self,
        *,
        volunteer_id: str,
        hostname: str,
        tailscale_ip: str,
        gpus: list[GpuDevice],
        gpu_tier: str = "default",
        cache_free_gb: float = 0.0,
        worker_id: str | None = None,
    ) -> WorkerInfo:
        now = utc_now_iso()
        wid = worker_id or f"wrk_{uuid.uuid4().hex[:10]}"
        gpus_json = json.dumps([g.model_dump() for g in gpus])
        gpu_count = len(gpus)
        total_vram_gb = round(sum(g.vram_mb for g in gpus) / 1024.0, 2)
        max_vram_gb = round(max((g.vram_mb for g in gpus), default=0) / 1024.0, 2)

        with self._lock:
            existing = self._conn.execute("SELECT * FROM workers WHERE id = ?", (wid,)).fetchone()
            if existing is not None:
                if existing["volunteer_id"] != volunteer_id:
                    raise PermissionError("worker_id belongs to a different volunteer")
                self._conn.execute(
                    """
                    UPDATE workers
                    SET hostname = ?, tailscale_ip = ?, gpus_json = ?, gpu_count = ?,
                        total_vram_gb = ?, max_gpu_vram_gb = ?, gpu_tier = ?, cache_free_gb = ?,
                        status = 'online', last_heartbeat = ?
                    WHERE id = ?
                    """,
                    (
                        hostname,
                        tailscale_ip,
                        gpus_json,
                        gpu_count,
                        total_vram_gb,
                        max_vram_gb,
                        gpu_tier,
                        cache_free_gb,
                        now,
                        wid,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO workers (
                        id, volunteer_id, hostname, tailscale_ip, gpus_json, gpu_count,
                        total_vram_gb, max_gpu_vram_gb, gpu_tier, cache_free_gb,
                        status, current_job_id, last_heartbeat, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'online', NULL, ?, ?)
                    """,
                    (
                        wid,
                        volunteer_id,
                        hostname,
                        tailscale_ip,
                        gpus_json,
                        gpu_count,
                        total_vram_gb,
                        max_vram_gb,
                        gpu_tier,
                        cache_free_gb,
                        now,
                        now,
                    ),
                )
            return self._get_worker_locked(wid)  # type: ignore[return-value]

    def heartbeat_worker(
        self,
        *,
        volunteer_id: str,
        worker_id: str,
        tailscale_ip: str = "",
        gpus: list[GpuDevice] | None = None,
        cache_free_gb: float | None = None,
        current_job_id: str | None = None,
        status: str | None = None,
    ) -> WorkerInfo | None:
        now = utc_now_iso()
        with self._lock:
            row = self._conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
            if row is None or row["volunteer_id"] != volunteer_id:
                return None

            updates: list[str] = ["last_heartbeat = ?"]
            params: list[Any] = [now]

            if tailscale_ip:
                updates.append("tailscale_ip = ?")
                params.append(tailscale_ip)
            if gpus is not None:
                updates.extend(
                    ["gpus_json = ?", "gpu_count = ?", "total_vram_gb = ?", "max_gpu_vram_gb = ?"]
                )
                params.extend(
                    [
                        json.dumps([g.model_dump() for g in gpus]),
                        len(gpus),
                        round(sum(g.vram_mb for g in gpus) / 1024.0, 2),
                        round(max((g.vram_mb for g in gpus), default=0) / 1024.0, 2),
                    ]
                )
            if cache_free_gb is not None:
                updates.append("cache_free_gb = ?")
                params.append(cache_free_gb)
            # Treat DB as authoritative for current_job_id (ignore worker-supplied current_job_id).
            _ = current_job_id
            db_has_job = bool(row["current_job_id"])
            if status is not None:
                effective_status = "busy" if (status == "online" and db_has_job) else status
                updates.append("status = ?")
                params.append(effective_status)
            elif row["status"] == "offline":
                updates.append("status = ?")
                params.append("busy" if db_has_job else "online")

            params.append(worker_id)
            self._conn.execute(f"UPDATE workers SET {', '.join(updates)} WHERE id = ?", params)
            return self._get_worker_locked(worker_id)

    def get_worker(self, worker_id: str) -> WorkerInfo | None:
        with self._lock:
            return self._get_worker_locked(worker_id)

    def list_workers(self) -> list[WorkerInfo]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT w.*, v.display_name AS volunteer_name
                FROM workers w
                JOIN volunteers v ON v.id = w.volunteer_id
                ORDER BY w.last_heartbeat DESC
                """
            ).fetchall()
        return [self._row_to_worker(r) for r in rows]

    def evict_stale_workers(self, *, ttl_seconds: int = 90) -> list[str]:
        """Mark silent workers offline and requeue/release their active standalone or DiLoCo slots."""
        cutoff = (datetime.now(UTC) - timedelta(seconds=ttl_seconds)).replace(microsecond=0).isoformat()
        now = utc_now_iso()
        evicted: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT id FROM workers WHERE status != 'offline' AND last_heartbeat < ?",
                    (cutoff,),
                ).fetchall()
                for row in rows:
                    wid = row["id"]
                    evicted.append(wid)
                    self._release_worker_jobs_locked(wid, now, reason="worker heartbeat timeout")
                    self._conn.execute(
                        "UPDATE workers SET status = 'offline', current_job_id = NULL WHERE id = ?",
                        (wid,),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return evicted

    def _release_worker_jobs_locked(self, worker_id: str, now: str, *, reason: str) -> None:
        active_jobs = self._conn.execute(
            "SELECT * FROM jobs WHERE assigned_worker_id = ? AND status IN ('leased', 'running')",
            (worker_id,),
        ).fetchall()
        for job in active_jobs:
            # DiLoCo replica slots are always released back to `queued` while the swarm is active,
            # so another volunteer can claim the `replica_id` and sync from the healthy quorum.
            if job["kind"] == "diloco_replica":
                swarm = self._conn.execute(
                    "SELECT status FROM swarms WHERE id = ?",
                    (job["swarm_id"],),
                ).fetchone()
                if swarm is not None and swarm["status"] in ("pending", "running"):
                    self._conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'queued', assigned_worker_id = NULL, error = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (reason, now, job["id"]),
                    )
                    continue
            if job["attempts"] < job["max_attempts"]:
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'queued', assigned_worker_id = NULL, error = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (reason, now, job["id"]),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed', assigned_worker_id = NULL, error = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (reason, now, job["id"]),
                )

    # ------------------------------------------------------------------
    # Jobs & Atomic Scheduling
    # ------------------------------------------------------------------

    def create_job(
        self,
        *,
        kind: str,
        payload: dict[str, Any],
        min_vram_gb: int = 0,
        min_gpus: int = 1,
        gpu_tier: str | None = None,
        pinned_worker_id: str | None = None,
        priority: int = 10,
        max_attempts: int = 3,
        git_commit: str = "",
        hf_upload_prefix: str = "",
        swarm_id: str | None = None,
        replica_id: int | None = None,
    ) -> JobInfo:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, kind, swarm_id, replica_id, payload_json, min_vram_gb, min_gpus,
                    gpu_tier, pinned_worker_id, priority, status, assigned_worker_id,
                    attempts, max_attempts, git_commit, hf_upload_prefix, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', NULL, 0, ?, ?, ?, ?, ?)
                """,
                (
                    jid,
                    kind,
                    swarm_id,
                    replica_id,
                    json.dumps(payload, sort_keys=True),
                    int(min_vram_gb),
                    int(min_gpus),
                    gpu_tier,
                    pinned_worker_id,
                    int(priority),
                    int(max_attempts),
                    git_commit,
                    hf_upload_prefix,
                    now,
                    now,
                ),
            )
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
        return self._row_to_job(row)

    def get_job(self, job_id: str) -> JobInfo | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self, *, status: str | None = None, swarm_id: str | None = None) -> list[JobInfo]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if swarm_id:
            clauses.append("swarm_id = ?")
            params.append(swarm_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM jobs {where} ORDER BY created_at DESC",
                params,
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def claim_next_job(self, *, volunteer_id: str, worker_id: str) -> JobInfo | None:
        """Atomically lease the highest-priority eligible queued job matching the worker's hardware."""
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                worker = self._conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
                if worker is None or worker["volunteer_id"] != volunteer_id:
                    self._conn.execute("ROLLBACK")
                    return None
                if worker["current_job_id"]:
                    self._conn.execute("ROLLBACK")
                    return None

                # For multi-GPU nodes running FSDP2, total_vram_gb can satisfy large shapes;
                # for single-GPU nodes max_gpu_vram_gb == total_vram_gb.
                candidates = self._conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status = 'queued'
                      AND min_gpus <= ?
                      AND min_vram_gb <= ?
                      AND (pinned_worker_id IS NULL OR pinned_worker_id = ?)
                      AND (gpu_tier IS NULL OR gpu_tier = ?)
                    ORDER BY
                      CASE WHEN pinned_worker_id = ? THEN 1 ELSE 0 END DESC,
                      priority DESC,
                      created_at ASC
                    LIMIT 1
                    """,
                    (
                        worker["gpu_count"],
                        worker["total_vram_gb"],
                        worker_id,
                        worker["gpu_tier"],
                        worker_id,
                    ),
                ).fetchone()

                if candidates is None:
                    self._conn.execute(
                        "UPDATE workers SET last_heartbeat = ?, status = 'online' WHERE id = ?",
                        (now, worker_id),
                    )
                    self._conn.execute("COMMIT")
                    return None

                jid = candidates["id"]
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'leased', assigned_worker_id = ?, attempts = attempts + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (worker_id, now, jid),
                )
                self._conn.execute(
                    """
                    UPDATE workers
                    SET status = 'busy', current_job_id = ?, last_heartbeat = ?
                    WHERE id = ?
                    """,
                    (jid, now, worker_id),
                )
                updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_job(updated)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def report_job(
        self,
        *,
        volunteer_id: str,
        worker_id: str,
        job_id: str,
        status: str,
        result_summary: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> JobInfo | None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                worker = self._conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
                job = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if worker is None or worker["volunteer_id"] != volunteer_id or job is None:
                    self._conn.execute("ROLLBACK")
                    return None
                if job["assigned_worker_id"] != worker_id:
                    self._conn.execute("ROLLBACK")
                    return None

                summary_json = json.dumps(result_summary) if result_summary is not None else job["result_summary_json"]
                final_status = status
                assigned_after: str | None = worker_id

                if status in ("completed", "failed", "cancelled"):
                    assigned_after = worker_id
                    # Requeue a cancelled DiLoCo replica if its swarm is still running.
                    if status == "cancelled" and job["kind"] == "diloco_replica":
                        swarm = self._conn.execute(
                            "SELECT status FROM swarms WHERE id = ?",
                            (job["swarm_id"],),
                        ).fetchone()
                        if swarm is not None and swarm["status"] in ("pending", "running"):
                            final_status = "queued"
                            assigned_after = None
                    # Requeue a standalone job cancelled due to volunteer timeout when attempts remain.
                    elif (
                        status == "cancelled"
                        and bool((result_summary or {}).get("timed_out"))
                        and job["attempts"] < job["max_attempts"]
                    ):
                        final_status = "queued"
                        assigned_after = None

                    self._conn.execute(
                        "UPDATE workers SET status = 'online', current_job_id = NULL, last_heartbeat = ? WHERE id = ?",
                        (now, worker_id),
                    )
                else:
                    self._conn.execute(
                        "UPDATE workers SET status = 'busy', last_heartbeat = ? WHERE id = ?",
                        (now, worker_id),
                    )

                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, assigned_worker_id = ?, result_summary_json = ?, error = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (final_status, assigned_after, summary_json, error, now, job_id),
                )
                row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_job(row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def cancel_job(self, job_id: str) -> JobInfo | None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK")
                    return None
                if row["assigned_worker_id"]:
                    self._conn.execute(
                        "UPDATE workers SET status = 'online', current_job_id = NULL WHERE id = ? AND current_job_id = ?",
                        (row["assigned_worker_id"], job_id),
                    )
                self._conn.execute(
                    "UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE id = ?",
                    (now, job_id),
                )
                updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self._row_to_job(updated)

    # ------------------------------------------------------------------
    # DiLoCo Swarms
    # ------------------------------------------------------------------

    def create_swarm(
        self,
        *,
        swarm_id: str,
        shape: str,
        group_size: int,
        min_replica_size: int,
        sync_steps: int,
        lighthouse_url: str,
        lighthouse_port: int,
        hf_stream_prefix: str,
        hf_checkpoint_prefix: str,
        anchor_worker_id: str | None,
        config_toml: str,
        config_sha256: str,
        git_commit: str = "",
    ) -> SwarmInfo:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO swarms (
                    id, shape, status, group_size, min_replica_size, sync_steps,
                    lighthouse_url, lighthouse_port, hf_stream_prefix, hf_checkpoint_prefix,
                    anchor_worker_id, config_toml, config_sha256, git_commit, created_at, updated_at
                ) VALUES (?, ?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    swarm_id,
                    shape,
                    int(group_size),
                    int(min_replica_size),
                    int(sync_steps),
                    lighthouse_url,
                    int(lighthouse_port),
                    hf_stream_prefix,
                    hf_checkpoint_prefix,
                    anchor_worker_id,
                    config_toml,
                    config_sha256,
                    git_commit,
                    now,
                    now,
                ),
            )
            return self._get_swarm_locked(swarm_id)  # type: ignore[return-value]

    def get_swarm(self, swarm_id: str) -> SwarmInfo | None:
        with self._lock:
            return self._get_swarm_locked(swarm_id)

    def list_swarms(self) -> list[SwarmInfo]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM swarms ORDER BY created_at DESC").fetchall()
            return [self._row_to_swarm_locked(r) for r in rows]

    def stop_swarm(self, swarm_id: str) -> SwarmInfo | None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM swarms WHERE id = ?", (swarm_id,)).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK")
                    return None
                self._conn.execute(
                    "UPDATE swarms SET status = 'stopped', updated_at = ? WHERE id = ?",
                    (now, swarm_id),
                )
                jobs = self._conn.execute(
                    "SELECT id, assigned_worker_id FROM jobs WHERE swarm_id = ? AND status IN ('queued', 'leased', 'running')",
                    (swarm_id,),
                ).fetchall()
                for j in jobs:
                    if j["assigned_worker_id"]:
                        self._conn.execute(
                            "UPDATE workers SET status = 'online', current_job_id = NULL WHERE id = ? AND current_job_id = ?",
                            (j["assigned_worker_id"], j["id"]),
                        )
                    self._conn.execute(
                        "UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE id = ?",
                        (now, j["id"]),
                    )
                swarm = self._get_swarm_locked(swarm_id)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return swarm

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    def record_artifact(
        self,
        *,
        job_id: str,
        rel_path: str,
        sha256: str,
        size_bytes: int,
        hf_synced: bool = False,
        hf_target: str = "",
    ) -> ArtifactRecord:
        aid = f"art_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO artifacts (id, job_id, rel_path, sha256, size_bytes, hf_synced, hf_target, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, job_id, rel_path, sha256, int(size_bytes), int(hf_synced), hf_target, now),
            )
            row = self._conn.execute("SELECT * FROM artifacts WHERE id = ?", (aid,)).fetchone()
        return self._row_to_artifact(row)

    def mark_artifact_synced(self, artifact_id: str, hf_target: str) -> ArtifactRecord | None:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE artifacts SET hf_synced = 1, hf_target = ? WHERE id = ?",
                (hf_target, artifact_id),
            )
            if cur.rowcount == 0:
                return None
            row = self._conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
        return self._row_to_artifact(row)

    def get_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
        return self._row_to_artifact(row) if row else None

    def list_artifacts(self, *, job_id: str | None = None) -> list[ArtifactRecord]:
        with self._lock:
            if job_id:
                rows = self._conn.execute(
                    "SELECT * FROM artifacts WHERE job_id = ? ORDER BY created_at DESC",
                    (job_id,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM artifacts ORDER BY created_at DESC").fetchall()
        return [self._row_to_artifact(r) for r in rows]

    # ------------------------------------------------------------------
    # Metrics Snapshot
    # ------------------------------------------------------------------

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            workers = self._conn.execute(
                "SELECT status, COUNT(*) AS n, COALESCE(SUM(gpu_count), 0) AS gpus, COALESCE(SUM(total_vram_gb), 0.0) AS vram FROM workers GROUP BY status"
            ).fetchall()
            jobs = self._conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
            swarms = self._conn.execute("SELECT status, COUNT(*) AS n FROM swarms GROUP BY status").fetchall()
        return {
            "workers": {r["status"]: {"count": r["n"], "gpus": r["gpus"], "vram_gb": r["vram"]} for r in workers},
            "jobs": {r["status"]: r["n"] for r in jobs},
            "swarms": {r["status"]: r["n"] for r in swarms},
        }

    # ------------------------------------------------------------------
    # Internal Row Converters
    # ------------------------------------------------------------------

    def _get_worker_locked(self, worker_id: str) -> WorkerInfo | None:
        row = self._conn.execute(
            """
            SELECT w.*, v.display_name AS volunteer_name
            FROM workers w
            JOIN volunteers v ON v.id = w.volunteer_id
            WHERE w.id = ?
            """,
            (worker_id,),
        ).fetchone()
        return self._row_to_worker(row) if row else None

    def _get_swarm_locked(self, swarm_id: str) -> SwarmInfo | None:
        row = self._conn.execute("SELECT * FROM swarms WHERE id = ?", (swarm_id,)).fetchone()
        return self._row_to_swarm_locked(row) if row else None

    def _row_to_swarm_locked(self, row: sqlite3.Row) -> SwarmInfo:
        active = self._conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE swarm_id = ? AND status IN ('leased', 'running')",
            (row["id"],),
        ).fetchone()["n"]
        return SwarmInfo(
            id=row["id"],
            shape=row["shape"],
            status=row["status"],
            group_size=row["group_size"],
            min_replica_size=row["min_replica_size"],
            sync_steps=row["sync_steps"],
            lighthouse_url=row["lighthouse_url"],
            lighthouse_port=row["lighthouse_port"],
            hf_stream_prefix=row["hf_stream_prefix"],
            hf_checkpoint_prefix=row["hf_checkpoint_prefix"],
            anchor_worker_id=row["anchor_worker_id"],
            config_sha256=row["config_sha256"],
            git_commit=row["git_commit"],
            active_replicas=int(active),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_volunteer(row: sqlite3.Row) -> VolunteerInfo:
        return VolunteerInfo(
            id=row["id"],
            display_name=row["display_name"],
            note=row["note"],
            status=row["status"],
            tailscale_tag=row["tailscale_tag"],
            created_at=row["created_at"],
            revoked_at=row["revoked_at"],
        )

    @staticmethod
    def _row_to_worker(row: sqlite3.Row) -> WorkerInfo:
        raw_gpus = json.loads(row["gpus_json"] or "[]")
        return WorkerInfo(
            id=row["id"],
            volunteer_id=row["volunteer_id"],
            volunteer_name=row["volunteer_name"] if "volunteer_name" in row.keys() else "",
            hostname=row["hostname"],
            tailscale_ip=row["tailscale_ip"],
            gpus=[GpuDevice(**g) for g in raw_gpus],
            gpu_count=int(row["gpu_count"]),
            total_vram_gb=float(row["total_vram_gb"]),
            max_gpu_vram_gb=float(row["max_gpu_vram_gb"]),
            gpu_tier=row["gpu_tier"],
            cache_free_gb=float(row["cache_free_gb"]),
            status=row["status"],
            current_job_id=row["current_job_id"],
            last_heartbeat=row["last_heartbeat"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobInfo:
        return JobInfo(
            id=row["id"],
            kind=row["kind"],
            swarm_id=row["swarm_id"],
            replica_id=row["replica_id"],
            payload=json.loads(row["payload_json"]),
            min_vram_gb=int(row["min_vram_gb"]),
            min_gpus=int(row["min_gpus"]),
            gpu_tier=row["gpu_tier"],
            pinned_worker_id=row["pinned_worker_id"],
            priority=int(row["priority"]),
            status=row["status"],
            assigned_worker_id=row["assigned_worker_id"],
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            git_commit=row["git_commit"],
            hf_upload_prefix=row["hf_upload_prefix"],
            result_summary=json.loads(row["result_summary_json"]) if row["result_summary_json"] else None,
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_artifact(row: sqlite3.Row) -> ArtifactRecord:
        return ArtifactRecord(
            id=row["id"],
            job_id=row["job_id"],
            rel_path=row["rel_path"],
            sha256=row["sha256"],
            size_bytes=int(row["size_bytes"]),
            hf_synced=bool(row["hf_synced"]),
            hf_target=row["hf_target"],
            created_at=row["created_at"],
        )
