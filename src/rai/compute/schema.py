"""Typed Pydantic v2 schemas shared between Coordinator, Worker, and Operator CLI (ADR 0010)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

GpuBackend = Literal["cuda", "rocm", "cpu"]
WorkerStatus = Literal["online", "busy", "offline"]
VolunteerStatus = Literal["active", "revoked"]
JobKind = Literal["smoke", "eval", "train_nanotron", "train_torchtitan", "diloco_replica", "posttrain"]
JobStatus = Literal["queued", "leased", "running", "completed", "failed", "cancelled"]
SwarmStatus = Literal["pending", "running", "completed", "stopped", "failed"]


class GpuDevice(BaseModel):
    index: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=200)
    vram_mb: int = Field(ge=0)
    backend: GpuBackend = "cuda"


class VolunteerCreateRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=300)
    tailscale_tag: str = Field(default="tag:rai-worker", max_length=64)


class VolunteerInfo(BaseModel):
    id: str
    display_name: str
    note: str
    status: VolunteerStatus
    tailscale_tag: str
    created_at: str
    revoked_at: str | None = None


class VolunteerCreatedResponse(BaseModel):
    volunteer: VolunteerInfo
    worker_token: str
    docker_command: str
    join_command: str


class WorkerRegisterRequest(BaseModel):
    worker_id: str | None = Field(default=None, max_length=80)
    hostname: str = Field(min_length=1, max_length=128)
    tailscale_ip: str = Field(default="", max_length=64)
    gpus: list[GpuDevice] = Field(default_factory=list)
    gpu_tier: str = Field(default="default", max_length=40)
    cache_free_gb: float = Field(default=0.0, ge=0.0)
    worker_version: str = Field(default="0.1.0", max_length=40)


class WorkerHeartbeatRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=80)
    tailscale_ip: str = Field(default="", max_length=64)
    gpus: list[GpuDevice] | None = None
    cache_free_gb: float | None = Field(default=None, ge=0.0)
    current_job_id: str | None = None
    status: WorkerStatus | None = None


class WorkerInfo(BaseModel):
    id: str
    volunteer_id: str
    volunteer_name: str = ""
    hostname: str
    tailscale_ip: str
    gpus: list[GpuDevice]
    gpu_count: int
    total_vram_gb: float
    max_gpu_vram_gb: float
    gpu_tier: str
    cache_free_gb: float
    status: WorkerStatus
    current_job_id: str | None = None
    last_heartbeat: str
    created_at: str


# ---------------------------------------------------------------------------
# Structured Job Payloads (strictly typed; never raw shell command strings)
# ---------------------------------------------------------------------------


class SmokeJobPayload(BaseModel):
    message: str = Field(default="rai-compute-smoke", max_length=200)


class EvalJobPayload(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    suite: str = Field(default="english_base", max_length=80)
    kind: Literal["base", "instruct"] = "base"
    revision: str = Field(default="main", max_length=80)
    limit: int | None = Field(default=None, ge=1)


class NanotronJobPayload(BaseModel):
    shape: str = Field(min_length=1, max_length=32)
    hf_stream_prefix: str = Field(min_length=1, max_length=240)
    tokenizer_ref: str = Field(default="tokenizer/frozen/bpe-96k-ro70", max_length=240)
    seed: int = Field(default=0, ge=0)
    lr: float = Field(default=1e-3, gt=0.0)
    max_steps: int | None = Field(default=None, ge=1)
    lr_decay_style: Literal["linear", "cosine", "1-sqrt"] = "linear"
    min_decay_lr_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    exclude_embed_weight_decay: bool = False
    z_loss_enabled: bool = False


class TorchTitanJobPayload(BaseModel):
    shape: str = Field(min_length=1, max_length=32)
    hf_stream_prefix: str = Field(min_length=1, max_length=240)
    tokenizer_ref: str = Field(default="tokenizer/frozen/bpe-96k-ro70", max_length=240)
    seed: int = Field(default=0, ge=0)
    lr: float = Field(default=3e-4, gt=0.0)
    steps: int = Field(default=1000, ge=1)
    local_batch_size: int = Field(default=4, ge=1)
    grad_accum: int = Field(default=1, ge=1)
    seq_len: int = Field(default=4096, ge=128)
    activation_checkpointing: bool = True
    toml_overrides: dict[str, Any] = Field(default_factory=dict)


class DilocoReplicaPayload(BaseModel):
    swarm_id: str = Field(min_length=1, max_length=80)
    replica_id: int = Field(ge=0)
    group_size: int = Field(ge=1)
    min_replica_size: int = Field(ge=1)
    sync_steps: int = Field(default=100, ge=1)
    lighthouse_url: str = Field(min_length=1, max_length=240)
    shape: str = Field(min_length=1, max_length=32)
    hf_stream_prefix: str = Field(min_length=1, max_length=240)
    tokenizer_ref: str = Field(default="tokenizer/frozen/bpe-96k-ro70", max_length=240)
    config_toml: str = Field(min_length=1)
    config_sha256: str = Field(min_length=16, max_length=64)
    vocab_size: int = Field(default=96000, ge=256)
    is_anchor: bool = False
    hf_checkpoint_prefix: str = Field(default="", max_length=240)

    @field_validator("min_replica_size")
    @classmethod
    def _min_le_group(cls, v: int, info: Any) -> int:
        group_size = info.data.get("group_size")
        if group_size is not None and v > group_size:
            raise ValueError(f"min_replica_size ({v}) cannot exceed group_size ({group_size})")
        return v


class PosttrainJobPayload(BaseModel):
    stage: Literal["generate", "judge", "prepare", "train"] = "generate"
    config_path: str = Field(min_length=1, max_length=240)
    hf_input_prefix: str = Field(default="", max_length=240)
    shard_index: int = Field(default=0, ge=0)
    num_shards: int = Field(default=1, ge=1)


# ---------------------------------------------------------------------------
# Coordinator Request / Response Models
# ---------------------------------------------------------------------------


class JobCreateRequest(BaseModel):
    kind: JobKind
    payload: dict[str, Any]
    min_vram_gb: int = Field(default=0, ge=0)
    min_gpus: int = Field(default=1, ge=0)
    gpu_tier: str | None = Field(default=None, max_length=40)
    pinned_worker_id: str | None = Field(default=None, max_length=80)
    priority: int = Field(default=10, ge=0, le=100)
    max_attempts: int = Field(default=3, ge=1, le=20)
    git_commit: str = Field(default="", max_length=64)
    hf_upload_prefix: str = Field(default="", max_length=240)


class JobInfo(BaseModel):
    id: str
    kind: JobKind
    swarm_id: str | None = None
    replica_id: int | None = None
    payload: dict[str, Any]
    min_vram_gb: int
    min_gpus: int
    gpu_tier: str | None = None
    pinned_worker_id: str | None = None
    priority: int
    status: JobStatus
    assigned_worker_id: str | None = None
    attempts: int
    max_attempts: int
    git_commit: str
    hf_upload_prefix: str
    result_summary: dict[str, Any] | None = None
    error: str | None = None
    created_at: str
    updated_at: str


class JobClaimRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=80)


class JobClaimResponse(BaseModel):
    job: JobInfo | None = None


class JobReportRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=80)
    status: Literal["running", "completed", "failed", "cancelled"]
    result_summary: dict[str, Any] | None = None
    error: str | None = Field(default=None, max_length=4000)


class SwarmCreateRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    shape: str = Field(min_length=1, max_length=32)
    hf_stream_prefix: str = Field(min_length=1, max_length=240)
    tokenizer_ref: str = Field(default="tokenizer/frozen/bpe-96k-ro70", max_length=240)
    vocab_size: int = Field(default=96000, ge=256)
    group_size: int = Field(default=2, ge=1, le=256)
    min_replica_size: int = Field(default=1, ge=1, le=256)
    sync_steps: int = Field(default=100, ge=1, le=10000)
    steps: int = Field(default=5000, ge=1)
    lr: float = Field(default=3e-4, gt=0.0)
    warmup_steps: int = Field(default=200, ge=0)
    local_batch_size: int = Field(default=4, ge=1)
    grad_accum: int = Field(default=1, ge=1)
    seq_len: int = Field(default=4096, ge=128)
    seed: int = Field(default=0, ge=0)
    process_group: Literal["gloo", "nccl"] = "gloo"
    process_group_timeout_ms: int = Field(default=30000, ge=5000)
    activation_checkpointing: bool = True
    anchor_worker_id: str | None = Field(default=None, max_length=80)
    min_vram_gb: int | None = Field(default=None, ge=0)
    min_gpus: int = Field(default=1, ge=1)
    gpu_tier: str | None = Field(default=None, max_length=40)
    git_commit: str = Field(default="", max_length=64)

    @field_validator("min_replica_size")
    @classmethod
    def _validate_quorum(cls, v: int, info: Any) -> int:
        group_size = info.data.get("group_size")
        if group_size is not None and v > group_size:
            raise ValueError(f"min_replica_size ({v}) cannot exceed group_size ({group_size})")
        return v


class SwarmInfo(BaseModel):
    id: str
    shape: str
    status: SwarmStatus
    group_size: int
    min_replica_size: int
    sync_steps: int
    lighthouse_url: str
    lighthouse_port: int
    hf_stream_prefix: str
    hf_checkpoint_prefix: str
    anchor_worker_id: str | None = None
    config_sha256: str
    git_commit: str
    active_replicas: int = 0
    created_at: str
    updated_at: str


class ArtifactRecord(BaseModel):
    id: str
    job_id: str
    rel_path: str
    sha256: str
    size_bytes: int
    hf_synced: bool = False
    hf_target: str = ""
    created_at: str


class HfReadConfigResponse(BaseModel):
    bucket_uri: str
    hf_read_token: str | None = None
    forbidden_patterns: list[str]
