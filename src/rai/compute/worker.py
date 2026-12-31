"""Pull-based community GPU worker daemon for Rai (ADR 0010).

Connects to the Coordinator VPS over HTTPS (and Tailscale for DiLoCo peers), registers local GPU
hardware, claims eligible standalone or `torchft` + `torchtitan` DiLoCo jobs, pulls non-private
streams into a persistent local cache using a read-only HF token, executes typed job commands, and
uploads SHA-256 verified results back to the Coordinator (never holding HF write keys).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from rai.compute.hf_proxy import sha256_file
from rai.compute.schema import GpuDevice, JobInfo
from rai.compute.torchtitan import build_torchrun_command
from rai.hub import hf_cli_executable

logger = logging.getLogger(__name__)

# Sensitive control-plane/volunteer secrets that must NEVER be passed to child job subprocesses.
STRIPPED_CHILD_ENV_VARS = frozenset(
    {
        "RAI_WORKER_TOKEN",
        "TS_AUTHKEY",
        "HF_WRITE_TOKEN",
        "WANDB_API_KEY",
        "RAI_ADMIN_TOKEN",
    }
)

_ARTIFACT_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv"})


def _sanitized_child_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in STRIPPED_CHILD_ENV_VARS}
    if extra_env:
        env.update(extra_env)
    return env


def _collect_artifact_files(paths: list[Path]) -> list[Path]:
    """Expand files and output directories into a deterministic deduplicated list of files."""
    seen: set[Path] = set()
    collected: list[Path] = []
    for path in paths:
        if path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(path)
        elif path.is_dir():
            for item in sorted(path.rglob("*")):
                if item.is_file() and not any(part in _ARTIFACT_SKIP_DIRS for part in item.parts):
                    resolved = item.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(item)
    return collected


def probe_gpus() -> list[GpuDevice]:
    """Discover local NVIDIA (CUDA) or AMD (ROCm) GPUs; returns empty list on CPU-only hosts."""
    devices: list[GpuDevice] = []
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    devices.append(
                        GpuDevice(
                            index=int(parts[0]),
                            name=parts[1],
                            vram_mb=int(float(parts[2])),
                            backend="cuda",
                        )
                    )
            if devices:
                return devices
    except OSError:
        pass

    try:
        res = subprocess.run(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            for idx, (_card, info) in enumerate(sorted(data.items())):
                if isinstance(info, dict):
                    name = str(info.get("Card Series") or info.get("Card model") or f"AMD GPU {idx}")
                    vram_bytes = int(info.get("VRAM Total Memory (B)", 0))
                    devices.append(
                        GpuDevice(index=idx, name=name, vram_mb=vram_bytes // (1024 * 1024), backend="rocm")
                    )
    except (OSError, ValueError, KeyError):
        pass
    return devices


def probe_tailscale_ip() -> str:
    """Return this node's Tailscale IPv4 address if available, else empty string."""
    if os.environ.get("RAI_TAILSCALE_IP"):
        return os.environ["RAI_TAILSCALE_IP"].strip()
    try:
        res = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            first = res.stdout.strip().splitlines()
            if first:
                return first[0].strip()
    except OSError:
        pass
    return ""


def parse_active_hours(window: str) -> tuple[int, int]:
    """Parse an `HH:MM-HH:MM` active window into `(start_minute, end_minute)` in `[0, 1439]`."""
    parts = window.strip().split("-")
    if len(parts) != 2:
        raise ValueError(f"active_hours must use 'HH:MM-HH:MM' format, got {window!r}")

    def _to_min(tok: str) -> int:
        hm = tok.strip().split(":")
        if len(hm) != 2:
            raise ValueError(f"invalid time {tok!r} in active_hours {window!r}")
        h, m = int(hm[0]), int(hm[1])
        if not (0 <= h <= 23 and 0 <= m <= 59):
            raise ValueError(f"time out of range in active_hours {window!r}")
        return h * 60 + m

    return _to_min(parts[0]), _to_min(parts[1])


def is_within_active_hours(window: str | None, now: datetime | None = None) -> bool:
    """Return True if `now` falls inside `window` (`HH:MM-HH:MM`), supporting overnight wrap-around."""
    if not window or not window.strip():
        return True
    start_m, end_m = parse_active_hours(window)
    current = now if now is not None else datetime.now(UTC)
    cur_m = current.hour * 60 + current.minute
    if start_m == end_m:
        return True
    if start_m < end_m:
        return start_m <= cur_m < end_m
    # Overnight window (e.g. 23:00-07:00)
    return cur_m >= start_m or cur_m < end_m


def probe_cache_free_gb(cache_dir: Path) -> float:
    cache_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(cache_dir)
    return round(usage.free / (1024**3), 2)


@dataclass
class ExecutionResult:
    ok: bool
    summary: dict[str, Any]
    artifact_paths: list[Path]
    error: str | None = None


JobExecutor = Callable[[JobInfo, Path, dict[str, Any]], ExecutionResult]


def build_job_execution_plan(
    job: JobInfo,
    *,
    work_dir: Path,
    cache_dir: Path,
    n_gpus: int,
    gloo_ifname: str = "tailscale0",
) -> tuple[list[str], dict[str, str], list[Path]]:
    """Build deterministic `(argv, env, expected_artifact_files)` for a claimed job."""
    work_dir.mkdir(parents=True, exist_ok=True)
    p = job.payload
    env: dict[str, str] = {}

    if job.kind == "smoke":
        out = work_dir / "smoke_result.json"
        script = (
            "import json, pathlib, platform; "
            f"pathlib.Path({str(out)!r}).write_text(json.dumps("
            f"{{'ok': True, 'job_id': {job.id!r}, 'message': {p.get('message', 'smoke')!r}, "
            "'python': platform.python_version()}), encoding='utf-8')"
        )
        return [sys.executable, "-c", script], env, [out]

    if job.kind == "eval":
        eval_out = work_dir / "eval_out"
        suites = str(p["suite"]).split()
        argv = [
            sys.executable,
            "eval/run.py",
            "--model",
            str(p["model"]),
            "--suite",
            *suites,
            "--kind",
            str(p.get("kind", "base")),
            "--out",
            str(eval_out),
        ]
        if p.get("limit") is not None:
            argv.extend(["--limit", str(p["limit"])])
        if p.get("revision"):
            env["RAI_MODEL_REVISION"] = str(p["revision"])
        return argv, env, [eval_out]

    if job.kind == "train_nanotron":
        stream_dir = cache_dir / "streams" / str(p["hf_stream_prefix"])
        run_out = work_dir / "nanotron_run"
        argv = [
            sys.executable,
            "train/launch.py",
            "--shape",
            str(p["shape"]),
            "--shards",
            str(stream_dir),
            "--seed",
            str(p.get("seed", 0)),
            "--gpus",
            str(max(1, n_gpus)),
            "--lr",
            str(p.get("lr", 1e-3)),
            "--lr-decay-style",
            str(p.get("lr_decay_style", "linear")),
            "--min-decay-lr-ratio",
            str(p.get("min_decay_lr_ratio", 0.05)),
            "--out-root",
            str(run_out),
            "--allow-dirty",
        ]
        if p.get("max_steps") is not None:
            argv.extend(["--max-steps", str(p["max_steps"])])
        if p.get("exclude_embed_weight_decay"):
            argv.append("--exclude-embed-wd")
        if p.get("z_loss_enabled"):
            argv.append("--z-loss")
        return argv, env, [run_out]

    if job.kind == "train_torchtitan":
        stream_dir = cache_dir / "streams" / str(p["hf_stream_prefix"])
        run_out = work_dir / "torchtitan_run"
        argv = [
            sys.executable,
            "compute/torchtitan_launch.py",
            "--shape",
            str(p["shape"]),
            "--shards",
            str(stream_dir),
            "--tokenizer",
            str(p.get("tokenizer_ref", "tokenizer/frozen/bpe-96k-ro70")),
            "--run-dir",
            str(run_out),
            "--steps",
            str(p.get("steps", 1000)),
            "--lr",
            str(p.get("lr", 3e-4)),
            "--local-batch-size",
            str(p.get("local_batch_size", 4)),
            "--grad-accum",
            str(p.get("grad_accum", 1)),
            "--seq-len",
            str(p.get("seq_len", 4096)),
            "--seed",
            str(p.get("seed", 0)),
            "--gpus",
            str(max(1, n_gpus)),
        ]
        if not p.get("activation_checkpointing", True):
            argv.append("--no-activation-checkpointing")
        if p.get("toml_overrides"):
            argv.extend(["--toml-overrides", json.dumps(p["toml_overrides"], sort_keys=True)])
        return argv, env, [run_out]

    if job.kind == "diloco_replica":
        cfg_path = work_dir / f"diloco_r{p['replica_id']}.toml"
        cache_str = str(cache_dir).rstrip("/")
        rendered_toml = str(p["config_toml"]).replace("{CACHE_DIR}", cache_str)
        if "{CACHE_DIR}" not in str(p["config_toml"]):
            rendered_toml = rendered_toml.replace('"/cache/', f'"{cache_str}/')
        cfg_path.write_text(rendered_toml, encoding="utf-8")
        argv, torch_env = build_torchrun_command(
            config_path=cfg_path,
            n_gpus=max(1, n_gpus),
            diloco=True,
            lighthouse_url=str(p["lighthouse_url"]),
            replica_id=int(p["replica_id"]),
            vocab_size=int(p["vocab_size"]) if p.get("vocab_size") else None,
            gloo_ifname=gloo_ifname,
        )
        env.update(torch_env)
        expected_paths: list[Path] = [cfg_path]
        if p.get("is_anchor"):
            anchor_ckpt_dir = cache_dir / "runs" / str(p["swarm_id"]) / f"r{p['replica_id']}" / "checkpoint"
            expected_paths.append(anchor_ckpt_dir)
        return argv, env, expected_paths

    if job.kind == "posttrain":
        stage = str(p.get("stage", "generate"))
        out_dir = work_dir / f"posttrain_{stage}"
        out_dir.mkdir(parents=True, exist_ok=True)
        shard_idx = int(p.get("shard_index", 0))
        num_shards = int(p.get("num_shards", 1))
        argv = [
            sys.executable,
            f"posttrain/{stage}.py",
            str(p["config_path"]),
        ]
        if stage == "generate":
            argv.extend(["--out", str(out_dir / f"shard_{shard_idx}.jsonl")])
        elif stage == "judge":
            if p.get("hf_input_prefix"):
                in_dir = cache_dir / "streams" / str(p["hf_input_prefix"])
                jsonl_candidates = sorted(in_dir.glob("*.jsonl")) if in_dir.is_dir() else []
                if jsonl_candidates:
                    argv.extend(["--input", str(jsonl_candidates[0])])
            argv.extend(["--out", str(out_dir / f"judged_shard_{shard_idx}.jsonl")])
        env["RAI_POSTTRAIN_OUT_DIR"] = str(out_dir)
        env["RAI_POSTTRAIN_SHARD_INDEX"] = str(shard_idx)
        env["RAI_POSTTRAIN_NUM_SHARDS"] = str(num_shards)
        return argv, env, [out_dir]

    raise ValueError(f"unsupported job kind: {job.kind!r}")


class WorkerAgent:
    """Pull-based community GPU worker loop."""

    def __init__(
        self,
        *,
        coordinator_url: str,
        worker_token: str,
        cache_dir: Path = Path("/cache"),
        gpu_tier: str = "default",
        poll_interval_seconds: float = 10.0,
        heartbeat_interval_seconds: float = 30.0,
        gloo_ifname: str = "tailscale0",
        active_hours: str | None = None,
        max_job_seconds: int | None = None,
        now_fn: Callable[[], datetime] | None = None,
        dry_run: bool = False,
        gpus: list[GpuDevice] | None = None,
        tailscale_ip: str | None = None,
        hostname: str | None = None,
        client: httpx.Client | None = None,
        executor: JobExecutor | None = None,
    ) -> None:
        self.coordinator_url = coordinator_url.rstrip("/")
        self.worker_token = worker_token
        self.cache_dir = Path(cache_dir)
        self.gpu_tier = gpu_tier
        self.poll_interval_seconds = poll_interval_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.gloo_ifname = gloo_ifname
        self.active_hours = active_hours.strip() if active_hours else None
        if self.active_hours:
            parse_active_hours(self.active_hours)
        if max_job_seconds is not None and max_job_seconds < 1:
            raise ValueError(f"max_job_seconds must be >= 1, got {max_job_seconds}")
        self.max_job_seconds = max_job_seconds
        self._now_fn = now_fn or (lambda: datetime.now(UTC))
        self.dry_run = dry_run
        self.hostname = hostname or socket.gethostname()
        self.gpus = gpus if gpus is not None else probe_gpus()
        self.tailscale_ip = tailscale_ip if tailscale_ip is not None else probe_tailscale_ip()
        self._client = client or httpx.Client(
            base_url=self.coordinator_url,
            headers={"Authorization": f"Bearer {self.worker_token}"},
            timeout=60.0,
        )
        self._owns_client = client is None
        self._executor = executor
        self.worker_id: str | None = None
        self._current_job_id: str | None = None
        self._stop_event = threading.Event()
        self._active_proc: subprocess.Popen[bytes] | None = None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.worker_token}"}

    def register(self) -> str:
        payload = {
            "worker_id": self.worker_id,
            "hostname": self.hostname,
            "tailscale_ip": self.tailscale_ip,
            "gpus": [g.model_dump() for g in self.gpus],
            "gpu_tier": self.gpu_tier,
            "cache_free_gb": probe_cache_free_gb(self.cache_dir),
        }
        resp = self._client.post("/v1/worker/register", json=payload, headers=self._headers())
        resp.raise_for_status()
        data = resp.json()
        self.worker_id = str(data["id"])
        return self.worker_id

    def heartbeat(self, *, status: str | None = None) -> None:
        if not self.worker_id:
            return
        payload: dict[str, Any] = {
            "worker_id": self.worker_id,
            "tailscale_ip": self.tailscale_ip,
            "cache_free_gb": probe_cache_free_gb(self.cache_dir),
            "current_job_id": self._current_job_id,
        }
        if status is not None:
            payload["status"] = status
        resp = self._client.post("/v1/worker/heartbeat", json=payload, headers=self._headers())
        resp.raise_for_status()

    def claim(self) -> JobInfo | None:
        if not self.worker_id:
            raise RuntimeError("worker must register before claiming jobs")
        resp = self._client.post(
            "/v1/worker/claim",
            json={"worker_id": self.worker_id},
            headers=self._headers(),
        )
        resp.raise_for_status()
        job_data = resp.json().get("job")
        return JobInfo.model_validate(job_data) if job_data else None

    def fetch_hf_read_config(self) -> dict[str, Any]:
        resp = self._client.get("/v1/worker/hf-read-config", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def pull_stream_if_needed(self, stream_prefix: str, hf_cfg: dict[str, Any]) -> Path:
        local_dir = self.cache_dir / "streams" / stream_prefix
        if local_dir.is_dir() and any(local_dir.iterdir()):
            return local_dir
        local_dir.mkdir(parents=True, exist_ok=True)
        if self.dry_run:
            return local_dir
        env = _sanitized_child_env()
        if hf_cfg.get("hf_read_token"):
            env["HF_TOKEN"] = str(hf_cfg["hf_read_token"])
        bucket_uri = str(hf_cfg.get("bucket_uri") or "").rstrip("/")
        if bucket_uri:
            remote_uri = f"{bucket_uri}/{stream_prefix.lstrip('/')}"
            cmd = [*hf_cli_executable(), "sync", remote_uri, str(local_dir)]
        else:
            cmd = [sys.executable, "tools/sync_hub.py", "pull", stream_prefix, str(local_dir)]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"failed to pull stream {stream_prefix!r}: {(res.stderr or res.stdout).strip()[:400]}")
        return local_dir

    def upload_artifact(self, job_id: str, file_path: Path, rel_path: str) -> dict[str, Any]:
        if not self.worker_id:
            raise RuntimeError("worker not registered")
        digest = sha256_file(file_path)
        with file_path.open("rb") as f:
            resp = self._client.post(
                f"/v1/worker/jobs/{job_id}/artifacts",
                headers=self._headers(),
                data={
                    "worker_id": self.worker_id,
                    "rel_path": rel_path,
                    "expected_sha256": digest,
                },
                files={"file": (file_path.name, f, "application/octet-stream")},
            )
        resp.raise_for_status()
        return resp.json()

    def report(
        self,
        job_id: str,
        *,
        status: str,
        result_summary: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if not self.worker_id:
            return
        resp = self._client.post(
            f"/v1/worker/jobs/{job_id}/report",
            headers=self._headers(),
            json={
                "worker_id": self.worker_id,
                "status": status,
                "result_summary": result_summary,
                "error": error,
            },
        )
        resp.raise_for_status()

    def _default_execute(self, job: JobInfo, work_dir: Path, hf_cfg: dict[str, Any]) -> ExecutionResult:
        work_dir.mkdir(parents=True, exist_ok=True)
        stream_prefix = job.payload.get("hf_stream_prefix") or job.payload.get("hf_input_prefix")
        if stream_prefix:
            self.pull_stream_if_needed(str(stream_prefix), hf_cfg)

        argv, extra_env, expected_files = build_job_execution_plan(
            job,
            work_dir=work_dir,
            cache_dir=self.cache_dir,
            n_gpus=max(1, len(self.gpus)),
            gloo_ifname=self.gloo_ifname,
        )

        if self.dry_run and job.kind != "smoke":
            manifest = work_dir / "dry_run_plan.json"
            manifest.write_text(
                json.dumps({"job_id": job.id, "kind": job.kind, "argv": argv, "env": extra_env}, indent=2),
                encoding="utf-8",
            )
            return ExecutionResult(
                ok=True,
                summary={"dry_run": True, "argv": argv, "env_keys": sorted(extra_env)},
                artifact_paths=_collect_artifact_files([manifest, *expected_files]),
            )

        env = _sanitized_child_env(extra_env)
        log_path = work_dir / "worker_job.log"
        timed_out = False
        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(argv, env=env, stdout=log_file, stderr=subprocess.STDOUT)
            self._active_proc = proc
            try:
                rc = proc.wait(timeout=self.max_job_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                rc = -1
            finally:
                self._active_proc = None

        artifacts = _collect_artifact_files([log_path, *expected_files])
        if timed_out:
            return ExecutionResult(
                ok=False,
                summary={"returncode": rc, "timed_out": True, "max_job_seconds": self.max_job_seconds},
                artifact_paths=artifacts,
                error=f"job exceeded volunteer max_job_seconds ({self.max_job_seconds}s)",
            )
        if rc != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            return ExecutionResult(ok=False, summary={"returncode": rc}, artifact_paths=artifacts, error=tail)
        return ExecutionResult(ok=True, summary={"returncode": 0}, artifact_paths=artifacts)

    def run_once(self) -> bool:
        """Claim and execute a single job if available and within `active_hours`. Returns True if a job ran."""
        if not self.worker_id:
            self.register()
        if not is_within_active_hours(self.active_hours, now=self._now_fn()):
            return False
        job = self.claim()
        if job is None:
            return False

        self._current_job_id = job.id
        work_dir = self.cache_dir / "jobs" / job.id
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.report(job.id, status="running")
            hf_cfg = self.fetch_hf_read_config()
            executor = self._executor or self._default_execute
            result = executor(job, work_dir, hf_cfg)

            uploaded: list[str] = []
            for path in result.artifact_paths:
                if path.is_file():
                    rel = path.relative_to(work_dir).as_posix() if work_dir in path.parents else path.name
                    self.upload_artifact(job.id, path, rel)
                    uploaded.append(rel)

            summary = {**result.summary, "uploaded_artifacts": uploaded}
            if result.ok:
                self.report(job.id, status="completed", result_summary=summary)
            elif result.summary.get("timed_out"):
                self.report(job.id, status="cancelled", result_summary=summary, error=result.error)
            else:
                self.report(job.id, status="failed", result_summary=summary, error=result.error or "job failed")
        except Exception as exc:
            self.report(job.id, status="failed", error=str(exc)[:3000])
        finally:
            self._current_job_id = None
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._active_proc is not None and self._active_proc.poll() is None:
            self._active_proc.terminate()

    def run_forever(self) -> None:
        """Main daemon loop with background heartbeats and clean SIGTERM handling."""
        self.register()

        def _handle_signal(_signum: int, _frame: Any) -> None:
            self.stop()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        def _heartbeat_loop() -> None:
            while not self._stop_event.wait(self.heartbeat_interval_seconds):
                try:
                    self.heartbeat()
                except Exception:
                    logger.exception("Worker heartbeat failed")

        hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        hb_thread.start()

        try:
            while not self._stop_event.is_set():
                did_work = False
                try:
                    did_work = self.run_once()
                except Exception:
                    logger.exception("Worker run_once iteration failed")
                if not did_work:
                    self._stop_event.wait(self.poll_interval_seconds)
        finally:
            if self._current_job_id:
                try:
                    self.report(self._current_job_id, status="cancelled", error="worker shutting down")
                except Exception:
                    logger.exception("Failed to report job %s cancelled during shutdown", self._current_job_id)
            try:
                self.heartbeat(status="offline")
            except Exception:
                logger.exception("Failed to send offline heartbeat during shutdown")
            if self._owns_client:
                self._client.close()
