"""TorchTitan (`qwen3`) + TorchFT (`diloco`) config generator for Rai (ADR 0004, ADR 0005, ADR 0010).

Maps Rai's canonical shapes (`src/rai/model_shapes.py`) to TorchTitan's native `qwen3` model
arguments and generates validated TOML job configs for both standalone runs and semi-synchronous
DiLoCo community GPU swarms.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import tomli_w

from rai.model_shapes import SCALE_CANDIDATES, SHAPES, Shape, total_params

ALL_SHAPES: dict[str, Shape] = {**SHAPES, **SCALE_CANDIDATES}

VALID_SEMI_SYNC_METHODS = frozenset({"diloco", "local_sgd"})
VALID_PROCESS_GROUPS = frozenset({"gloo", "nccl"})
VALID_DECAY_TYPES = frozenset({"linear", "cosine", "sqrt"})

# Conservative per-replica VRAM floors (GB) assuming bf16 + AdamW + activation checkpointing.
_VRAM_FLOOR_AC_GB: dict[str, int] = {
    "tiny": 2,
    "150m": 8,
    "500m": 12,
    "1b": 16,
    "3b-deep": 24,
    "3b-balanced": 24,
    "8b": 48,
    "8b-deep": 48,
}


def resolve_shape(shape_name: str) -> Shape:
    """Resolve a Rai shape from prototype `SHAPES` or post-April `SCALE_CANDIDATES`."""
    if shape_name not in ALL_SHAPES:
        raise ValueError(f"unknown Rai shape {shape_name!r}; expected one of {sorted(ALL_SHAPES)}")
    return ALL_SHAPES[shape_name]


def flavor_name(shape_name: str) -> str:
    """Canonical TorchTitan flavor name registered by `compute/rai_torchtitan_models.py`."""
    return "rai_" + shape_name.replace("-", "_")


def min_vram_gb_for_shape(shape_name: str, *, activation_checkpointing: bool = True) -> int:
    """Return conservative minimum GPU VRAM (GB) required for one replica of `shape_name`."""
    shape = resolve_shape(shape_name)
    base = _VRAM_FLOOR_AC_GB.get(shape.name)
    if base is None:
        # Rough fallback: ~16 bytes/param (bf16 weights + fp32 AdamW + grads) * 1.4 overhead
        params = total_params(shape, vocab_size=96_000)
        base = max(4, math.ceil(params * 16 * 1.4 / (1024**3)))
    if not activation_checkpointing:
        return math.ceil(base * 1.5)
    return base


def qwen3_model_args(shape: Shape, vocab_size: int = 96_000) -> dict[str, Any]:
    """Build TorchTitan `Qwen3ModelArgs`-compatible fields for a Rai `Shape` (ADR 0005)."""
    if shape.width != shape.n_heads * shape.head_dim:
        raise ValueError(
            f"shape {shape.name!r}: width ({shape.width}) != n_heads * head_dim "
            f"({shape.n_heads} * {shape.head_dim})"
        )
    if shape.n_heads % shape.n_kv_heads != 0:
        raise ValueError(
            f"shape {shape.name!r}: n_heads ({shape.n_heads}) must be divisible by n_kv_heads ({shape.n_kv_heads})"
        )
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")

    return {
        "dim": shape.width,
        "n_layers": shape.depth,
        "n_heads": shape.n_heads,
        "n_kv_heads": shape.n_kv_heads,
        "head_dim": shape.head_dim,
        "hidden_dim": shape.intermediate,
        "vocab_size": int(vocab_size),
        "max_seq_len": shape.context,
        "rope_theta": float(shape.rope_theta),
        "norm_eps": float(shape.rms_norm_eps),
        "qk_norm": True,
        "enable_weight_tying": bool(shape.tie_word_embeddings),
        "depth_init": True,
    }


def build_torchtitan_config(
    *,
    shape_name: str,
    run_name: str,
    dump_folder: str | Path,
    tokenizer_path: str | Path,
    dataset_path: str | Path,
    steps: int = 1000,
    lr: float = 3e-4,
    warmup_steps: int = 200,
    decay_type: str = "linear",
    local_batch_size: int = 4,
    grad_accum: int = 1,
    seq_len: int = 4096,
    seed: int = 0,
    vocab_size: int = 96_000,
    activation_checkpointing: bool = True,
    diloco: bool = False,
    group_size: int = 1,
    min_replica_size: int = 1,
    replica_id: int = 0,
    sync_steps: int = 100,
    semi_sync_method: str = "diloco",
    process_group: str = "gloo",
    process_group_timeout_ms: int = 30_000,
    enable_checkpoint: bool = True,
    checkpoint_interval: int = 500,
    data_parallel_shard_degree: int = -1,
    tensor_parallel_degree: int = 1,
    pipeline_parallel_degree: int = 1,
    extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a validated TorchTitan job config dict (TOML-serializable).

    Enforces `torchft` + `torchtitan` invariants:
    - When `diloco=True`, `parallelism.data_parallel_replicate_degree` MUST be `1` because
      `torchft` dynamically manages replica groups up to `fault_tolerance.group_size`.
    - `1 <= min_replica_size <= group_size` and `0 <= replica_id < group_size`.
    - `semi_sync_method` in `{"diloco", "local_sgd"}` and `process_group` in `{"gloo", "nccl"}`.
    """
    shape = resolve_shape(shape_name)
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if decay_type not in VALID_DECAY_TYPES:
        raise ValueError(f"decay_type must be one of {sorted(VALID_DECAY_TYPES)}, got {decay_type!r}")
    if local_batch_size < 1:
        raise ValueError(f"local_batch_size must be >= 1, got {local_batch_size}")
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if seq_len < 128 or seq_len > shape.context:
        raise ValueError(f"seq_len ({seq_len}) must be within [128, {shape.context}] for shape {shape.name!r}")
    if tensor_parallel_degree < 1 or shape.n_kv_heads % tensor_parallel_degree != 0:
        raise ValueError(
            f"tensor_parallel_degree ({tensor_parallel_degree}) must divide n_kv_heads ({shape.n_kv_heads})"
        )

    safe_warmup = min(warmup_steps, max(0, steps - 1))
    decay_ratio = 0.2 if steps >= 5 else 0.0

    cfg: dict[str, Any] = {
        "job": {
            "dump_folder": str(dump_folder),
            "description": f"Rai {shape.name} ({run_name})",
            "custom_config_module": "compute.rai_torchtitan_models",
        },
        "model": {
            "name": "qwen3",
            "flavor": flavor_name(shape.name),
            "tokenizer_path": str(tokenizer_path),
        },
        "optimizer": {
            "name": "AdamW",
            "lr": float(lr),
            "eps": 1e-8,
            "weight_decay": 0.1,
            "beta1": 0.9,
            "beta2": 0.95,
        },
        "lr_scheduler": {
            "warmup_steps": int(safe_warmup),
            "decay_ratio": float(decay_ratio),
            "decay_type": decay_type,
            "min_lr_factor": 0.05,
        },
        "training": {
            "local_batch_size": int(local_batch_size),
            "seq_len": int(seq_len),
            "max_norm": 1.0,
            "steps": int(steps),
            "seed": int(seed),
            "dataset": "rai_sharded",
            "dataset_path": str(dataset_path),
            "mixed_precision_param": "bfloat16",
            "mixed_precision_reduce": "float32",
        },
        "parallelism": {
            "data_parallel_replicate_degree": 1,
            "data_parallel_shard_degree": int(data_parallel_shard_degree),
            "tensor_parallel_degree": int(tensor_parallel_degree),
            "pipeline_parallel_degree": int(pipeline_parallel_degree),
        },
        "activation_checkpoint": {
            "mode": "full" if activation_checkpointing else "none",
        },
        "checkpoint": {
            "enable": bool(enable_checkpoint),
            "folder": "checkpoint",
            "interval": int(max(1, min(checkpoint_interval, steps))),
            "export_dtype": "bfloat16",
            "async_mode": "disabled",
        },
        "metrics": {
            "log_freq": max(1, min(10, steps)),
            "enable_tensorboard": False,
        },
    }

    if grad_accum > 1:
        cfg["training"]["gradient_accumulation_steps"] = int(grad_accum)

    if diloco:
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        if not (1 <= min_replica_size <= group_size):
            raise ValueError(f"min_replica_size ({min_replica_size}) must be in [1, {group_size}]")
        if not (0 <= replica_id < group_size):
            raise ValueError(f"replica_id ({replica_id}) must be in [0, {group_size - 1}]")
        if sync_steps < 1:
            raise ValueError(f"sync_steps must be >= 1, got {sync_steps}")
        if semi_sync_method not in VALID_SEMI_SYNC_METHODS:
            raise ValueError(
                f"semi_sync_method must be one of {sorted(VALID_SEMI_SYNC_METHODS)}, got {semi_sync_method!r}"
            )
        if process_group not in VALID_PROCESS_GROUPS:
            raise ValueError(
                f"process_group must be one of {sorted(VALID_PROCESS_GROUPS)}, got {process_group!r}"
            )
        if process_group_timeout_ms < 5000:
            raise ValueError(f"process_group_timeout_ms must be >= 5000 for WAN links, got {process_group_timeout_ms}")

        # TorchFT manages replication dynamically; static replicate degree must stay 1.
        cfg["parallelism"]["data_parallel_replicate_degree"] = 1
        cfg["fault_tolerance"] = {
            "enable": True,
            "semi_sync_method": semi_sync_method,
            "group_size": int(group_size),
            "min_replica_size": int(min_replica_size),
            "replica_id": int(replica_id),
            "sync_steps": int(sync_steps),
            "process_group": process_group,
            "process_group_timeout_ms": int(process_group_timeout_ms),
        }
    else:
        cfg["fault_tolerance"] = {
            "enable": False,
        }

    if extra_overrides:
        for section, values in extra_overrides.items():
            if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
        # Re-enforce TorchFT invariant even if overrides touched parallelism.
        if cfg.get("fault_tolerance", {}).get("enable"):
            cfg["parallelism"]["data_parallel_replicate_degree"] = 1

    return cfg


def render_torchtitan_toml(cfg: dict[str, Any]) -> tuple[str, str]:
    """Serialize a TorchTitan config dict to canonical TOML text and return `(toml_text, sha256)`."""
    text = tomli_w.dumps(cfg)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, digest


def build_torchrun_command(
    *,
    config_path: str | Path,
    n_gpus: int,
    diloco: bool = False,
    lighthouse_url: str | None = None,
    replica_id: int | None = None,
    vocab_size: int | None = None,
    gloo_ifname: str = "tailscale0",
    nccl_ifname: str = "lo",
    python_bin: str = "torchrun",
    train_module: str = "torchtitan.train",
) -> tuple[list[str], dict[str, str]]:
    """Build `(argv, env)` for launching TorchTitan locally or inside a community worker container."""
    if n_gpus < 1:
        raise ValueError(f"n_gpus must be >= 1, got {n_gpus}")

    argv = [
        python_bin,
        f"--nproc_per_node={n_gpus}",
        "--rdzv_backend=c10d",
        "--rdzv_endpoint=localhost:0",
        "-m",
        train_module,
        "--job.config_file",
        str(config_path),
    ]
    env: dict[str, str] = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NCCL_SOCKET_IFNAME": nccl_ifname,
    }
    if vocab_size is not None:
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        env["RAI_VOCAB_SIZE"] = str(int(vocab_size))

    if diloco:
        if not lighthouse_url:
            raise ValueError("lighthouse_url is required when diloco=True")
        if replica_id is None or replica_id < 0:
            raise ValueError(f"replica_id must be >= 0 when diloco=True, got {replica_id}")
        argv.extend(["--fault_tolerance.replica_id", str(replica_id)])
        env["TORCHFT_LIGHTHOUSE"] = lighthouse_url
        env["GLOO_SOCKET_IFNAME"] = gloo_ifname

    return argv, env


def shard_indices_for_replica(total_chunks: int, replica_id: int, group_size: int) -> range:
    """Deterministic, non-overlapping chunk indices assigned to a DiLoCo replica."""
    if total_chunks < 0:
        raise ValueError(f"total_chunks must be >= 0, got {total_chunks}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if not (0 <= replica_id < group_size):
        raise ValueError(f"replica_id ({replica_id}) must be in [0, {group_size - 1}]")
    return range(replica_id, total_chunks, group_size)
