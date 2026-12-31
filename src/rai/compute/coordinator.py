"""FastAPI sole-operator coordinator for Rai's community GPU compute network (ADR 0010)."""

import asyncio
import hashlib
import hmac
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from rai.compute.hf_proxy import (
    ComputePrivacyError,
    HfUploadProxy,
    validate_safe_relpath,
    validate_stream_prefix_for_workers,
)
from rai.compute.lighthouse import LighthouseError, LighthouseManager
from rai.compute.schema import (
    ArtifactRecord,
    DilocoReplicaPayload,
    EvalJobPayload,
    HfReadConfigResponse,
    JobClaimRequest,
    JobClaimResponse,
    JobCreateRequest,
    JobInfo,
    JobReportRequest,
    NanotronJobPayload,
    PosttrainJobPayload,
    SmokeJobPayload,
    SwarmCreateRequest,
    SwarmInfo,
    TorchTitanJobPayload,
    VolunteerCreatedResponse,
    VolunteerCreateRequest,
    VolunteerInfo,
    WorkerHeartbeatRequest,
    WorkerInfo,
    WorkerRegisterRequest,
)
from rai.compute.store import ComputeStore, hash_token
from rai.compute.torchtitan import (
    build_torchtitan_config,
    min_vram_gb_for_shape,
    render_torchtitan_toml,
    resolve_shape,
)

logger = logging.getLogger(__name__)

ARTIFACT_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks

PAYLOAD_VALIDATORS = {
    "smoke": SmokeJobPayload,
    "eval": EvalJobPayload,
    "train_nanotron": NanotronJobPayload,
    "train_torchtitan": TorchTitanJobPayload,
    "diloco_replica": DilocoReplicaPayload,
    "posttrain": PosttrainJobPayload,
}


@dataclass(frozen=True)
class CoordinatorSettings:
    admin_token: str
    public_url: str = "https://coord.rai-llm.ro"
    worker_image: str = "ghcr.io/rai-llm/rai-worker:latest"
    artifacts_dir: Path = Path("outputs/coordinator_artifacts")
    heartbeat_ttl_seconds: int = 90
    reaper_interval_seconds: int = 15
    max_artifact_bytes: int = 512 * 1024 * 1024  # 512 MiB per upload
    auto_sync_hf: bool = False
    enable_reaper: bool = True


def _extract_bearer(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(status_code=401, detail="missing Authorization header")
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(status_code=401, detail="expected Bearer token")
    return parts[1].strip()


def _render_onboarding_commands(public_url: str, worker_image: str, worker_token: str) -> tuple[str, str]:
    docker_cmd = (
        f"docker run -d --name rai-worker --restart unless-stopped "
        f"--gpus all --shm-size=16g "
        f"--cap-add=NET_ADMIN --device=/dev/net/tun "
        f"-v rai-cache:/cache "
        f'-e TS_AUTHKEY="<TAILSCALE_AUTH_KEY>" '
        f'-e RAI_WORKER_TOKEN="{worker_token}" '
        f'-e RAI_COORDINATOR="{public_url}" '
        f"{worker_image}"
    )
    join_cmd = (
        "curl -fsSL https://raw.githubusercontent.com/pax-k/rai/main/deploy/compute/join.sh | "
        f'TS_AUTHKEY="<TAILSCALE_AUTH_KEY>" '
        f'RAI_WORKER_TOKEN="{worker_token}" '
        f'RAI_COORDINATOR="{public_url}" bash'
    )
    return docker_cmd, join_cmd


def _format_prometheus_metrics(snapshot: dict[str, Any]) -> str:
    lines = [
        "# HELP rai_compute_workers Number of registered community workers by status",
        "# TYPE rai_compute_workers gauge",
    ]
    for st in ("online", "busy", "offline"):
        info = snapshot["workers"].get(st, {"count": 0, "gpus": 0, "vram_gb": 0.0})
        lines.append(f'rai_compute_workers{{status="{st}"}} {info["count"]}')
    lines.extend(
        [
            "# HELP rai_compute_gpus Total GPUs by worker status",
            "# TYPE rai_compute_gpus gauge",
        ]
    )
    for st in ("online", "busy", "offline"):
        info = snapshot["workers"].get(st, {"count": 0, "gpus": 0, "vram_gb": 0.0})
        lines.append(f'rai_compute_gpus{{status="{st}"}} {info["gpus"]}')
    lines.extend(
        [
            "# HELP rai_compute_vram_gb Total GPU VRAM (GB) by worker status",
            "# TYPE rai_compute_vram_gb gauge",
        ]
    )
    for st in ("online", "busy", "offline"):
        info = snapshot["workers"].get(st, {"count": 0, "gpus": 0, "vram_gb": 0.0})
        lines.append(f'rai_compute_vram_gb{{status="{st}"}} {info["vram_gb"]:.2f}')
    lines.extend(
        [
            "# HELP rai_compute_jobs Number of jobs by status",
            "# TYPE rai_compute_jobs gauge",
        ]
    )
    for st in ("queued", "leased", "running", "completed", "failed", "cancelled"):
        lines.append(f'rai_compute_jobs{{status="{st}"}} {snapshot["jobs"].get(st, 0)}')
    lines.extend(
        [
            "# HELP rai_compute_swarms Number of DiLoCo swarms by status",
            "# TYPE rai_compute_swarms gauge",
        ]
    )
    for st in ("pending", "running", "completed", "stopped", "failed"):
        lines.append(f'rai_compute_swarms{{status="{st}"}} {snapshot["swarms"].get(st, 0)}')
    return "\n".join(lines) + "\n"


def create_app(
    *,
    store: ComputeStore,
    lighthouse: LighthouseManager,
    hf_proxy: HfUploadProxy,
    settings: CoordinatorSettings,
) -> FastAPI:
    if not settings.admin_token or len(settings.admin_token) < 8:
        raise ValueError("RAI_ADMIN_TOKEN must be at least 8 characters")
    admin_digest = hash_token(settings.admin_token)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)

    async def _reaper_loop() -> None:
        while True:
            await asyncio.sleep(settings.reaper_interval_seconds)
            store.evict_stale_workers(ttl_seconds=settings.heartbeat_ttl_seconds)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Reconcile persisted `running` swarms after a coordinator restart.
        for swarm in store.list_swarms():
            if swarm.status == "running" and not lighthouse.is_alive(swarm.id):
                try:
                    lighthouse.start(
                        swarm.id,
                        min_replicas=swarm.min_replica_size,
                        port=swarm.lighthouse_port,
                    )
                    logger.info(
                        "Reconciled Lighthouse for running swarm %s on port %d",
                        swarm.id,
                        swarm.lighthouse_port,
                    )
                except LighthouseError:
                    logger.exception("Failed to reconcile Lighthouse for swarm %s; stopping swarm", swarm.id)
                    store.stop_swarm(swarm.id)

        reaper_task: asyncio.Task[None] | None = None
        if settings.enable_reaper:
            reaper_task = asyncio.create_task(_reaper_loop())
        try:
            yield
        finally:
            if reaper_task is not None:
                reaper_task.cancel()
            lighthouse.stop_all()

    app = FastAPI(title="Rai Community Compute Coordinator", version="0.1.0", lifespan=lifespan)

    def require_admin(authorization: str | None = Header(default=None)) -> None:
        token = _extract_bearer(authorization)
        if not hmac.compare_digest(hash_token(token), admin_digest):
            raise HTTPException(status_code=403, detail="invalid admin token")

    def require_volunteer(authorization: str | None = Header(default=None)) -> VolunteerInfo:
        token = _extract_bearer(authorization)
        vol = store.authenticate_volunteer(token)
        if vol is None:
            raise HTTPException(status_code=403, detail="invalid or revoked worker token")
        return vol

    # ------------------------------------------------------------------
    # Health & Metrics
    # ------------------------------------------------------------------

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "rai-compute-coordinator"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return _format_prometheus_metrics(store.metrics_snapshot())

    # ------------------------------------------------------------------
    # Admin: Volunteers & Workers
    # ------------------------------------------------------------------

    @app.post("/v1/admin/volunteers", response_model=VolunteerCreatedResponse, dependencies=[Depends(require_admin)])
    def create_volunteer(req: VolunteerCreateRequest) -> VolunteerCreatedResponse:
        vol, raw_token = store.create_volunteer(
            display_name=req.display_name,
            note=req.note,
            tailscale_tag=req.tailscale_tag,
        )
        docker_cmd, join_cmd = _render_onboarding_commands(settings.public_url, settings.worker_image, raw_token)
        return VolunteerCreatedResponse(
            volunteer=vol,
            worker_token=raw_token,
            docker_command=docker_cmd,
            join_command=join_cmd,
        )

    @app.get("/v1/admin/volunteers", response_model=list[VolunteerInfo], dependencies=[Depends(require_admin)])
    def list_volunteers() -> list[VolunteerInfo]:
        return store.list_volunteers()

    @app.post(
        "/v1/admin/volunteers/{volunteer_id}/revoke",
        response_model=VolunteerInfo,
        dependencies=[Depends(require_admin)],
    )
    def revoke_volunteer(volunteer_id: str) -> VolunteerInfo:
        vol = store.revoke_volunteer(volunteer_id)
        if vol is None:
            raise HTTPException(status_code=404, detail="volunteer not found")
        return vol

    @app.get("/v1/admin/workers", response_model=list[WorkerInfo], dependencies=[Depends(require_admin)])
    def list_workers() -> list[WorkerInfo]:
        store.evict_stale_workers(ttl_seconds=settings.heartbeat_ttl_seconds)
        return store.list_workers()

    # ------------------------------------------------------------------
    # Admin: Standalone Jobs
    # ------------------------------------------------------------------

    @app.post("/v1/admin/jobs", response_model=JobInfo, dependencies=[Depends(require_admin)])
    def create_job(req: JobCreateRequest) -> JobInfo:
        validator = PAYLOAD_VALIDATORS[req.kind]
        try:
            validated = validator.model_validate(req.payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"invalid payload for {req.kind}: {exc}") from exc

        # Enforce ADR 0007 stream & shape guards before enqueuing.
        payload_dict = validated.model_dump()
        for key in ("hf_stream_prefix", "hf_input_prefix"):
            val = payload_dict.get(key)
            if val:
                try:
                    payload_dict[key] = validate_stream_prefix_for_workers(
                        val,
                        hf_proxy.hub_cfg,
                        streams_bucket_id=hf_proxy.streams_bucket_id,
                    )
                except ComputePrivacyError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

        min_vram = req.min_vram_gb
        if "shape" in payload_dict and payload_dict["shape"]:
            try:
                resolve_shape(payload_dict["shape"])
                if min_vram == 0:
                    min_vram = min_vram_gb_for_shape(payload_dict["shape"])
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        upload_prefix = req.hf_upload_prefix
        if upload_prefix:
            try:
                upload_prefix = validate_safe_relpath(upload_prefix, hf_proxy.forbidden_patterns)
            except ComputePrivacyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return store.create_job(
            kind=req.kind,
            payload=payload_dict,
            min_vram_gb=min_vram,
            min_gpus=req.min_gpus,
            gpu_tier=req.gpu_tier,
            pinned_worker_id=req.pinned_worker_id,
            priority=req.priority,
            max_attempts=req.max_attempts,
            git_commit=req.git_commit,
            hf_upload_prefix=upload_prefix,
        )

    @app.get("/v1/admin/jobs", response_model=list[JobInfo], dependencies=[Depends(require_admin)])
    def list_jobs(status: str | None = None, swarm_id: str | None = None) -> list[JobInfo]:
        return store.list_jobs(status=status, swarm_id=swarm_id)

    @app.get("/v1/admin/jobs/{job_id}", response_model=JobInfo, dependencies=[Depends(require_admin)])
    def get_job(job_id: str) -> JobInfo:
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.post("/v1/admin/jobs/{job_id}/cancel", response_model=JobInfo, dependencies=[Depends(require_admin)])
    def cancel_job(job_id: str) -> JobInfo:
        job = store.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    # ------------------------------------------------------------------
    # Admin: DiLoCo Swarms (torchft + torchtitan)
    # ------------------------------------------------------------------

    @app.post("/v1/admin/swarms", response_model=SwarmInfo, dependencies=[Depends(require_admin)])
    def create_swarm(req: SwarmCreateRequest) -> SwarmInfo:
        if store.get_swarm(req.run_id) is not None:
            raise HTTPException(status_code=409, detail=f"swarm {req.run_id!r} already exists")
        try:
            resolve_shape(req.shape)
            safe_stream = validate_stream_prefix_for_workers(
                req.hf_stream_prefix,
                hf_proxy.hub_cfg,
                streams_bucket_id=hf_proxy.streams_bucket_id,
            )
        except (ValueError, ComputePrivacyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.anchor_worker_id and store.get_worker(req.anchor_worker_id) is None:
            raise HTTPException(status_code=404, detail=f"anchor worker {req.anchor_worker_id!r} not found")

        try:
            handle = lighthouse.start(req.run_id, min_replicas=req.min_replica_size)
        except LighthouseError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        ckpt_prefix = f"checkpoints/{req.run_id}"
        # Render canonical template TOML for replica 0 (anchor) and non-anchor replicas.
        # Workers substitute `{CACHE_DIR}` with their local `self.cache_dir` before launching.
        base_cfg = build_torchtitan_config(
            shape_name=req.shape,
            run_name=req.run_id,
            dump_folder=f"{{CACHE_DIR}}/runs/{req.run_id}",
            tokenizer_path=req.tokenizer_ref,
            dataset_path=f"{{CACHE_DIR}}/streams/{safe_stream}",
            steps=req.steps,
            lr=req.lr,
            warmup_steps=req.warmup_steps,
            local_batch_size=req.local_batch_size,
            grad_accum=req.grad_accum,
            seq_len=req.seq_len,
            seed=req.seed,
            vocab_size=req.vocab_size,
            activation_checkpointing=req.activation_checkpointing,
            diloco=True,
            group_size=req.group_size,
            min_replica_size=req.min_replica_size,
            replica_id=0,
            sync_steps=req.sync_steps,
            process_group=req.process_group,
            process_group_timeout_ms=req.process_group_timeout_ms,
            enable_checkpoint=True,
        )
        base_toml, base_sha = render_torchtitan_toml(base_cfg)

        swarm = store.create_swarm(
            swarm_id=req.run_id,
            shape=req.shape,
            group_size=req.group_size,
            min_replica_size=req.min_replica_size,
            sync_steps=req.sync_steps,
            lighthouse_url=handle.url,
            lighthouse_port=handle.port,
            hf_stream_prefix=safe_stream,
            hf_checkpoint_prefix=ckpt_prefix,
            anchor_worker_id=req.anchor_worker_id,
            config_toml=base_toml,
            config_sha256=base_sha,
            git_commit=req.git_commit,
        )

        vram_floor = (
            req.min_vram_gb
            if req.min_vram_gb is not None
            else min_vram_gb_for_shape(req.shape, activation_checkpointing=req.activation_checkpointing)
        )

        for replica_id in range(req.group_size):
            is_anchor = replica_id == 0
            rep_cfg = build_torchtitan_config(
                shape_name=req.shape,
                run_name=f"{req.run_id}-r{replica_id}",
                dump_folder=f"{{CACHE_DIR}}/runs/{req.run_id}/r{replica_id}",
                tokenizer_path=req.tokenizer_ref,
                dataset_path=f"{{CACHE_DIR}}/streams/{safe_stream}",
                steps=req.steps,
                lr=req.lr,
                warmup_steps=req.warmup_steps,
                local_batch_size=req.local_batch_size,
                grad_accum=req.grad_accum,
                seq_len=req.seq_len,
                seed=req.seed,
                vocab_size=req.vocab_size,
                activation_checkpointing=req.activation_checkpointing,
                diloco=True,
                group_size=req.group_size,
                min_replica_size=req.min_replica_size,
                replica_id=replica_id,
                sync_steps=req.sync_steps,
                process_group=req.process_group,
                process_group_timeout_ms=req.process_group_timeout_ms,
                enable_checkpoint=is_anchor,
            )
            rep_toml, rep_sha = render_torchtitan_toml(rep_cfg)
            payload = DilocoReplicaPayload(
                swarm_id=req.run_id,
                replica_id=replica_id,
                group_size=req.group_size,
                min_replica_size=req.min_replica_size,
                sync_steps=req.sync_steps,
                lighthouse_url=handle.url,
                shape=req.shape,
                hf_stream_prefix=safe_stream,
                tokenizer_ref=req.tokenizer_ref,
                config_toml=rep_toml,
                config_sha256=rep_sha,
                vocab_size=req.vocab_size,
                is_anchor=is_anchor,
                hf_checkpoint_prefix=ckpt_prefix if is_anchor else "",
            )
            store.create_job(
                kind="diloco_replica",
                payload=payload.model_dump(),
                min_vram_gb=vram_floor,
                min_gpus=req.min_gpus,
                gpu_tier=req.gpu_tier,
                pinned_worker_id=req.anchor_worker_id if is_anchor else None,
                priority=50 if is_anchor else 40,
                max_attempts=100,
                git_commit=req.git_commit,
                hf_upload_prefix=ckpt_prefix if is_anchor else f"swarms/{req.run_id}/r{replica_id}",
                swarm_id=req.run_id,
                replica_id=replica_id,
            )

        return swarm

    @app.get("/v1/admin/swarms", response_model=list[SwarmInfo], dependencies=[Depends(require_admin)])
    def list_swarms() -> list[SwarmInfo]:
        return store.list_swarms()

    @app.get("/v1/admin/swarms/{swarm_id}", response_model=SwarmInfo, dependencies=[Depends(require_admin)])
    def get_swarm(swarm_id: str) -> SwarmInfo:
        swarm = store.get_swarm(swarm_id)
        if swarm is None:
            raise HTTPException(status_code=404, detail="swarm not found")
        return swarm

    @app.post("/v1/admin/swarms/{swarm_id}/stop", response_model=SwarmInfo, dependencies=[Depends(require_admin)])
    def stop_swarm(swarm_id: str) -> SwarmInfo:
        swarm = store.stop_swarm(swarm_id)
        if swarm is None:
            raise HTTPException(status_code=404, detail="swarm not found")
        lighthouse.stop(swarm_id)
        return swarm

    @app.get("/v1/admin/artifacts", response_model=list[ArtifactRecord], dependencies=[Depends(require_admin)])
    def list_artifacts(job_id: str | None = None) -> list[ArtifactRecord]:
        return store.list_artifacts(job_id=job_id)

    @app.post(
        "/v1/admin/artifacts/{artifact_id}/sync-hf",
        response_model=ArtifactRecord,
        dependencies=[Depends(require_admin)],
    )
    async def sync_artifact_to_hf(artifact_id: str) -> ArtifactRecord:
        art = store.get_artifact(artifact_id)
        if art is None:
            raise HTTPException(status_code=404, detail="artifact not found")
        job = store.get_job(art.job_id)
        local_dir = settings.artifacts_dir / art.job_id
        prefix = (job.hf_upload_prefix if job and job.hf_upload_prefix else f"community/{art.job_id}")
        ok, target_or_err = await asyncio.to_thread(
            hf_proxy.sync_job_artifacts, local_dir, art.job_id, remote_prefix=prefix
        )
        if not ok:
            raise HTTPException(status_code=502, detail=f"HF sync failed: {target_or_err}")
        updated = store.mark_artifact_synced(artifact_id, target_or_err)
        return updated or art

    # ------------------------------------------------------------------
    # Worker Endpoints (Bearer RAI_WORKER_TOKEN)
    # ------------------------------------------------------------------

    @app.post("/v1/worker/register", response_model=WorkerInfo)
    def worker_register(
        req: WorkerRegisterRequest,
        volunteer: Annotated[VolunteerInfo, Depends(require_volunteer)],
    ) -> WorkerInfo:
        try:
            return store.register_worker(
                volunteer_id=volunteer.id,
                hostname=req.hostname,
                tailscale_ip=req.tailscale_ip,
                gpus=req.gpus,
                gpu_tier=req.gpu_tier,
                cache_free_gb=req.cache_free_gb,
                worker_id=req.worker_id,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/v1/worker/heartbeat", response_model=WorkerInfo)
    def worker_heartbeat(
        req: WorkerHeartbeatRequest,
        volunteer: Annotated[VolunteerInfo, Depends(require_volunteer)],
    ) -> WorkerInfo:
        worker = store.heartbeat_worker(
            volunteer_id=volunteer.id,
            worker_id=req.worker_id,
            tailscale_ip=req.tailscale_ip,
            gpus=req.gpus,
            cache_free_gb=req.cache_free_gb,
            current_job_id=req.current_job_id,
            status=req.status,
        )
        if worker is None:
            raise HTTPException(status_code=404, detail="worker not registered for this volunteer")
        return worker

    @app.post("/v1/worker/claim", response_model=JobClaimResponse)
    def worker_claim(
        req: JobClaimRequest,
        volunteer: Annotated[VolunteerInfo, Depends(require_volunteer)],
    ) -> JobClaimResponse:
        store.evict_stale_workers(ttl_seconds=settings.heartbeat_ttl_seconds)
        job = store.claim_next_job(volunteer_id=volunteer.id, worker_id=req.worker_id)
        return JobClaimResponse(job=job)

    @app.post("/v1/worker/jobs/{job_id}/report", response_model=JobInfo)
    def worker_report(
        job_id: str,
        req: JobReportRequest,
        volunteer: Annotated[VolunteerInfo, Depends(require_volunteer)],
    ) -> JobInfo:
        job = store.report_job(
            volunteer_id=volunteer.id,
            worker_id=req.worker_id,
            job_id=job_id,
            status=req.status,
            result_summary=req.result_summary,
            error=req.error,
        )
        if job is None:
            raise HTTPException(status_code=404, detail="job not assigned to this worker")
        return job

    @app.post("/v1/worker/jobs/{job_id}/artifacts", response_model=ArtifactRecord)
    async def worker_upload_artifact(
        job_id: str,
        worker_id: Annotated[str, Form()],
        rel_path: Annotated[str, Form()],
        expected_sha256: Annotated[str, Form()],
        file: Annotated[UploadFile, File()],
        volunteer: Annotated[VolunteerInfo, Depends(require_volunteer)],
    ) -> ArtifactRecord:
        worker = store.get_worker(worker_id)
        job = store.get_job(job_id)
        if worker is None or worker.volunteer_id != volunteer.id:
            raise HTTPException(status_code=403, detail="worker does not belong to this volunteer")
        if job is None or job.assigned_worker_id != worker_id:
            raise HTTPException(status_code=403, detail="job not assigned to this worker")
        if job.status not in ("leased", "running"):
            raise HTTPException(
                status_code=409,
                detail=f"cannot upload artifacts for job in inactive/terminal state {job.status!r}",
            )

        try:
            safe_rel = validate_safe_relpath(rel_path, hf_proxy.forbidden_patterns)
        except ComputePrivacyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job_dir = (settings.artifacts_dir / job_id).resolve()
        dest = (job_dir / safe_rel).resolve()
        if not str(dest).startswith(str(job_dir) + os.sep):
            raise HTTPException(status_code=400, detail="resolved path escapes job directory")
        dest.parent.mkdir(parents=True, exist_ok=True)

        hasher = hashlib.sha256()
        total_bytes = 0
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".upload_", delete=False) as tmp_file:
                tmp_path = Path(tmp_file.name)
                while True:
                    chunk = await file.read(ARTIFACT_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > settings.max_artifact_bytes:
                        raise HTTPException(status_code=413, detail="artifact exceeds max upload size")
                    hasher.update(chunk)
                    tmp_file.write(chunk)

            actual_sha = hasher.hexdigest()
            if not hmac.compare_digest(actual_sha, expected_sha256.lower().strip()):
                raise HTTPException(
                    status_code=400,
                    detail=f"sha256 mismatch: expected {expected_sha256}, got {actual_sha}",
                )
            os.replace(tmp_path, dest)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        hf_synced = False
        hf_target = ""
        if settings.auto_sync_hf:
            prefix = job.hf_upload_prefix or f"community/{job_id}"
            ok, target_or_err = await asyncio.to_thread(
                hf_proxy.sync_job_artifacts, job_dir, job_id, remote_prefix=prefix
            )
            if ok:
                hf_synced = True
                hf_target = target_or_err

        return store.record_artifact(
            job_id=job_id,
            rel_path=safe_rel,
            sha256=actual_sha,
            size_bytes=total_bytes,
            hf_synced=hf_synced,
            hf_target=hf_target,
        )

    @app.get("/v1/worker/hf-read-config", response_model=HfReadConfigResponse)
    def worker_hf_read_config(
        _volunteer: Annotated[VolunteerInfo, Depends(require_volunteer)],
    ) -> HfReadConfigResponse:
        return HfReadConfigResponse(
            bucket_uri=hf_proxy.streams_bucket_uri(),
            hf_read_token=hf_proxy.read_token or None,
            forbidden_patterns=hf_proxy.forbidden_patterns,
        )

    return app
