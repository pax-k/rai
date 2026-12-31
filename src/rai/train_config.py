"""Nanotron training configuration generator for experiment 2 (roadmap M1/M3, spec 003).

Emits a YAML-serializable dict matching `huggingface/nanotron` at commit `a1d47c7` with
`train/nanotron-qk-norm.patch` applied (`Qwen2Config` with `qk_norm=True`, `log_attn_probs=False`,
`rope_interleaved=False`, `weight_decay_exclude_named_params=[".*norm.*"]`, `zero_stage=1`,
`micro_batch_size=4`, WSD linear warmup + 80% stable + 20% linear decay, and `TokenizedBytes`
data stage).

Scope notes:
- Parallelism is fixed to `tp=1, pp=1, dp=n_gpus` (prototype scope: shapes up to 1B). Multi-node
  TP/PP configs for post-April 3B/8B scale-up runs are out of scope for this generator.
- When `exclude_embed_weight_decay=True`, `EMBED_WD_EXCLUDE_PATTERN` (`".*token_embedding.*"`)
  excludes `token_embedding` (and its tied `lm_head` on prototype and 3B shapes). On untied 8B
  shapes (`tie_word_embeddings=False`), the separate `model.lm_head.pp_block.weight` tensor is
  NOT matched by `EMBED_WD_EXCLUDE_PATTERN` and therefore retains weight decay.
"""

from __future__ import annotations

import json
from pathlib import Path

from rai.model_shapes import Shape

GLOBAL_BATCH_SEQS = 128
MICRO_BATCH_SIZE = 4
DEFAULT_LR = 1e-3
DEFAULT_LR_DECAY_STYLE = "linear"
DEFAULT_MIN_DECAY_LR_RATIO = 0.05
DEFAULT_Z_LOSS_COEFFICIENT = 0.0001
VALID_LR_DECAY_STYLES = ("linear", "cosine", "1-sqrt")
EMBED_WD_EXCLUDE_PATTERN = ".*token_embedding.*"
PROJECT_NAME = "rai-exp2"


def nanotron_config(
    shape: Shape,
    shard_dir: Path,
    tokenizer_dir: Path,
    run_dir: Path,
    seed: int,
    n_gpus: int,
    lr: float = DEFAULT_LR,
    max_steps: int | None = None,
    *,
    project: str = PROJECT_NAME,
    lr_decay_style: str = DEFAULT_LR_DECAY_STYLE,
    min_decay_lr_ratio: float = DEFAULT_MIN_DECAY_LR_RATIO,
    exclude_embed_weight_decay: bool = False,
    z_loss_enabled: bool = False,
    z_loss_coefficient: float = DEFAULT_Z_LOSS_COEFFICIENT,
    no_rope_layer: int | None = None,
) -> dict:
    """Build a nanotron config dict for `shape` trained on `shard_dir`.

    Default recipe values match Experiment 2 (`linear` WSD decay to `0.05 * lr`, weight decay
    excluded on norms only, `z_loss_enabled=False`, `no_rope_layer=None`). Keyword arguments expose
    the Experiment 9 (`X9`) and scale-up (`U2`) recipe knobs without altering prototype defaults.

    Note: emits `tp=1, pp=1` (prototype scope). On untied shapes (`tie_word_embeddings=False`),
    `exclude_embed_weight_decay=True` excludes `token_embedding` only; the untied `lm_head` keeps
    standard weight decay.
    """
    shard_dir = Path(shard_dir)
    tokenizer_dir = Path(tokenizer_dir)
    run_dir = Path(run_dir)

    if not project or not project.strip():
        raise ValueError(f"project must be a non-empty string, got {project!r}")
    if shape.width != shape.n_heads * shape.head_dim:
        raise ValueError(
            f"shape {shape.name!r}: width ({shape.width}) != n_heads * head_dim ({shape.n_heads} * {shape.head_dim})"
        )
    if n_gpus < 1 or GLOBAL_BATCH_SEQS % (n_gpus * MICRO_BATCH_SIZE) != 0:
        raise ValueError(
            f"n_gpus * micro_batch_size ({n_gpus} * {MICRO_BATCH_SIZE} = {n_gpus * MICRO_BATCH_SIZE}) "
            f"must divide global batch size {GLOBAL_BATCH_SEQS}"
        )
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if lr_decay_style not in VALID_LR_DECAY_STYLES:
        raise ValueError(f"lr_decay_style must be one of {VALID_LR_DECAY_STYLES}, got {lr_decay_style!r}")
    if not (0.0 <= min_decay_lr_ratio <= 1.0):
        raise ValueError(f"min_decay_lr_ratio must be in [0.0, 1.0], got {min_decay_lr_ratio}")
    if z_loss_coefficient <= 0:
        raise ValueError(f"z_loss_coefficient must be positive, got {z_loss_coefficient}")
    if no_rope_layer is not None:
        if no_rope_layer < 2:
            raise ValueError(f"no_rope_layer must be None or >= 2, got {no_rope_layer}")
        if shape.depth % no_rope_layer != 0:
            raise ValueError(
                f"no_rope_layer ({no_rope_layer}) must divide shape.depth ({shape.depth}) for shape {shape.name!r}"
            )

    manifest_path = shard_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"shard manifest not found: {manifest_path}")
    shard_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    vocab_size = int(shard_manifest["vocab_size"])
    token_size_in_bytes = int(shard_manifest["token_size_in_bytes"])
    eos_token_id = int(shard_manifest.get("eos_token_id", 1))
    tokens = int(shard_manifest["tokens"])

    if vocab_size < 1:
        raise ValueError(f"invalid vocab_size in {manifest_path}: {vocab_size}")
    if token_size_in_bytes not in (2, 4):
        raise ValueError(f"token_size_in_bytes must be 2 or 4, got {token_size_in_bytes}")

    grad_acc = GLOBAL_BATCH_SEQS // (n_gpus * MICRO_BATCH_SIZE)
    tokens_per_step = GLOBAL_BATCH_SEQS * (shape.context + 1)

    if max_steps is not None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        train_steps = int(max_steps)
    else:
        train_steps = tokens // tokens_per_step
        if train_steps < 1:
            raise ValueError(
                f"shard has {tokens} tokens, fewer than one training step ({tokens_per_step})"
            )

    # WSD schedule: linear warmup -> stable -> linear decay over the last 20%.
    # Guard small `max_steps` (e.g. 1..10) so decay_steps >= 1 and warmup_steps < decay_starting_step.
    lr_decay_starting_step = round(0.8 * train_steps)
    if lr_decay_starting_step >= train_steps:
        lr_decay_starting_step = max(0, train_steps - 1)
    lr_decay_steps = max(1, train_steps - lr_decay_starting_step)
    lr_warmup_steps = min(1000, round(0.05 * train_steps))
    if lr_decay_starting_step > 0:
        lr_warmup_steps = min(lr_warmup_steps, lr_decay_starting_step - 1)
    else:
        lr_warmup_steps = 0
    lr_warmup_style = "linear" if lr_warmup_steps > 0 else None
    min_decay_lr = float(min_decay_lr_ratio) * float(lr)
    wd_exclude = [".*norm.*"]
    if exclude_embed_weight_decay:
        wd_exclude.append(EMBED_WD_EXCLUDE_PATTERN)

    checkpoint_interval = max(1, lr_decay_starting_step // 4)
    tok_str = str(tokenizer_dir)

    return {
        "general": {
            "project": project,
            "run": run_dir.name,
            "seed": int(seed),
            "step": None,
            "consumed_train_samples": None,
            "benchmark_csv_path": None,
            "ignore_sanity_checks": True,
        },
        "parallelism": {
            "dp": int(n_gpus),
            "pp": 1,
            "tp": 1,
            "context_parallel_size": 1,
            "expert_parallel_size": 1,
            "pp_engine": "1f1b",
            "tp_mode": "ALL_REDUCE",
            "tp_linear_async_communication": False,
            "recompute_layer": False,
            "tp_recompute_allgather": True,
        },
        "model": {
            "ddp_bucket_cap_mb": 25,
            "dtype": "bfloat16",
            "init_method": {
                "std": 0.02,
                "scaling_method": "NUM_LAYERS",
            },
            "make_vocab_size_divisible_by": 1,
            "model_config": {
                "is_qwen2_config": True,
                "bos_token_id": 0,
                "eos_token_id": eos_token_id,
                "pad_token_id": None,
                "hidden_act": "silu",
                "hidden_size": shape.width,
                "intermediate_size": shape.intermediate,
                "num_hidden_layers": shape.depth,
                "num_attention_heads": shape.n_heads,
                "num_key_value_heads": shape.n_kv_heads,
                "max_position_embeddings": shape.context,
                "rms_norm_eps": shape.rms_norm_eps,
                "rope_theta": shape.rope_theta,
                "rope_interleaved": False,
                "rope_scaling": None,
                "rope_seq_len_interpolation_factor": None,
                "tie_word_embeddings": bool(shape.tie_word_embeddings),
                "attention_bias": False,
                "qk_norm": True,
                "use_cache": True,
                "vocab_size": vocab_size,
                "initializer_range": 0.02,
                "pretraining_tp": 1,
                "_attn_implementation": "flash_attention_2",
                "_fused_rms_norm": True,
                "_fused_rotary_emb": True,
                "_use_qkv_packed": True,
                "_use_doc_masking": True,
                "log_attn_probs": False,
                "flex_attention_mask": None,
                "sliding_window_size": None,
                "z_loss_enabled": bool(z_loss_enabled),
                "z_loss_coefficient": float(z_loss_coefficient),
                "no_rope_layer": no_rope_layer,
                "ring_attn_heads_k_stride": None,
                "moe_config": None,
            },
        },
        "tokens": {
            "sequence_length": shape.context,
            "train_steps": train_steps,
            "micro_batch_size": MICRO_BATCH_SIZE,
            "batch_accumulation_per_replica": grad_acc,
            "val_check_interval": -1,
            "limit_val_batches": 0,
            "limit_test_batches": 0,
        },
        "optimizer": {
            "zero_stage": 1,
            "accumulate_grad_in_fp32": True,
            "clip_grad": 1.0,
            "weight_decay": 0.1,
            "weight_decay_exclude_named_params": wd_exclude,
            "optimizer_factory": {
                "name": "adamW",
                "adam_beta1": 0.9,
                "adam_beta2": 0.95,
                "adam_eps": 1e-8,
                "torch_adam_is_fused": True,
            },
            "learning_rate_scheduler": {
                "learning_rate": float(lr),
                "lr_warmup_steps": lr_warmup_steps,
                "lr_warmup_style": lr_warmup_style,
                "lr_decay_style": lr_decay_style,
                "lr_decay_starting_step": lr_decay_starting_step,
                "lr_decay_steps": lr_decay_steps,
                "min_decay_lr": min_decay_lr,
            },
        },
        "data_stages": [
            {
                "name": "stable",
                "start_training_step": 1,
                "sequence_length": shape.context,
                "data": {
                    "dataset": {
                        "dataset_folder": [str(shard_dir)],
                        "dataset_weights": None,
                        "dataset_read_path": None,
                        "dataset_max_tokens": None,
                        "tokenizer_name": tok_str,
                        "vocab_size": vocab_size,
                        "token_size_in_bytes": token_size_in_bytes,
                        "return_positions": True,
                        "skip_in_stream": False,
                        "pad_samples_to_global_batch_size": False,
                        "shuffle_files": False,
                        "use_old_brrr_dataloader": False,
                    },
                    "num_loading_workers": 1,
                    "seed": int(seed),
                },
            }
        ],
        "checkpoints": {
            "checkpoints_path": str(run_dir / "checkpoints"),
            "checkpoint_interval": checkpoint_interval,
            "save_initial_state": False,
            "save_final_state": True,
            "resume_checkpoint_path": None,
            "load_lr_scheduler": True,
            "load_optimizer": True,
            "checkpoints_path_is_shared_file_system": False,
        },
        "tokenizer": {
            "tokenizer_name_or_path": tok_str,
            "tokenizer_revision": None,
            "tokenizer_max_length": None,
        },
        "logging": {
            "log_level": "info",
            "log_level_replica": "info",
            "iteration_step_info_interval": 1,
        },
        "metrics_logging": None,
        "profiler": None,
        "lighteval": None,
        "s3_upload": None,
    }
