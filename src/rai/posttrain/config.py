"""YAML configuration loading and validation for post-training recipes.

No model IDs, endpoints, or dataset paths are hardcoded here; everything is declared in
`configs/posttrain/*.yaml` and validated before any stage runs.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import yaml

from rai.posttrain.schema import VALID_METHODS


class ConfigError(ValueError):
    """Raised when a post-training YAML recipe is missing required fields or has invalid values."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"config must be a YAML mapping: {p}")
    return data


def _require_str(cfg: dict[str, Any], key: str, ctx: str) -> str:
    val = cfg.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ConfigError(f"{ctx}.{key} must be a non-empty string")
    return val.strip()


def validate_endpoint_config(cfg: Any, ctx: str = "endpoint") -> dict[str, Any]:
    """Validate an OpenAI-compatible HTTP endpoint configuration."""
    if not isinstance(cfg, dict):
        raise ConfigError(f"{ctx} must be a mapping")
    base_url = _require_str(cfg, "base_url", ctx).rstrip("/")
    model = _require_str(cfg, "model", ctx)
    api_key_env = cfg.get("api_key_env")
    if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
        raise ConfigError(f"{ctx}.api_key_env must be a non-empty string or null")
    timeout = float(cfg.get("timeout_s", 120.0))
    if timeout <= 0:
        raise ConfigError(f"{ctx}.timeout_s must be > 0")
    max_retries = int(cfg.get("max_retries", 3))
    if max_retries < 0:
        raise ConfigError(f"{ctx}.max_retries must be >= 0")
    return {
        **cfg,
        "base_url": base_url,
        "model": model,
        "api_key_env": api_key_env,
        "timeout_s": timeout,
        "max_retries": max_retries,
    }


def validate_source_entry(entry: Any, idx: int) -> dict[str, Any]:
    """Validate one dataset source entry used by `ingest` or `prepare`."""
    ctx = f"sources[{idx}]"
    if not isinstance(entry, dict):
        raise ConfigError(f"{ctx} must be a mapping")
    name = _require_str(entry, "name", ctx)
    path = _require_str(entry, "path", ctx)
    licence = _require_str(entry, "licence", ctx)
    fmt = str(entry.get("format", "canonical")).strip().lower()
    verified = bool(entry.get("verified", False))
    repeat = int(entry.get("repeat", 1))
    if repeat < 1:
        raise ConfigError(f"{ctx}.repeat must be >= 1")
    max_rows = entry.get("max_rows")
    if max_rows is not None and int(max_rows) < 1:
        raise ConfigError(f"{ctx}.max_rows must be >= 1 when set")
    if "weight" in entry and entry["weight"] is not None:
        warnings.warn(
            f"{ctx}.weight is unused and ignored; use `{ctx}.repeat` for integer upsampling",
            UserWarning,
            stacklevel=2,
        )
    column_map = entry.get("column_map") or {}
    if not isinstance(column_map, dict):
        raise ConfigError(f"{ctx}.column_map must be a mapping when set")
    cleaned = {k: v for k, v in entry.items() if k != "weight"}
    return {
        **cleaned,
        "name": name,
        "path": path,
        "licence": licence,
        "format": fmt,
        "verified": verified,
        "repeat": repeat,
        "max_rows": int(max_rows) if max_rows is not None else None,
        "column_map": column_map,
    }


def validate_recipe(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate a unified post-training recipe YAML and apply safe defaults."""
    name = _require_str(cfg, "name", "recipe")
    method = _require_str(cfg, "method", "recipe").lower()
    if method not in VALID_METHODS:
        raise ConfigError(f"recipe.method must be one of {sorted(VALID_METHODS)}, got {method!r}")
    seed = int(cfg.get("seed", 42))
    output_dir = _require_str(cfg, "output_dir", "recipe")

    model_cfg = cfg.get("model") or {}
    if not isinstance(model_cfg, dict):
        raise ConfigError("recipe.model must be a mapping")
    max_seq_len = int(model_cfg.get("max_seq_len", 4096))
    if max_seq_len < 64:
        raise ConfigError("recipe.model.max_seq_len must be >= 64")

    raw_sources = cfg.get("sources") or []
    if not isinstance(raw_sources, list):
        raise ConfigError("recipe.sources must be a list")
    sources = [validate_source_entry(s, i) for i, s in enumerate(raw_sources)]

    prepare_cfg = cfg.get("prepare") or {}
    if not isinstance(prepare_cfg, dict):
        raise ConfigError("recipe.prepare must be a mapping")
    val_ratio = float(prepare_cfg.get("val_ratio", 0.05))
    if not (0.0 <= val_ratio < 0.5):
        raise ConfigError("recipe.prepare.val_ratio must be in [0.0, 0.5)")
    decontam_ngram = int(prepare_cfg.get("decontam_ngram", 13))
    if decontam_ngram < 3:
        raise ConfigError("recipe.prepare.decontam_ngram must be >= 3")
    decontam_min_words = int(prepare_cfg.get("decontam_min_words", min(6, decontam_ngram)))
    if not (1 <= decontam_min_words <= decontam_ngram):
        raise ConfigError(f"recipe.prepare.decontam_min_words must be in [1, {decontam_ngram}]")

    mask_pii_mode = str(prepare_cfg.get("mask_pii_mode", "all")).strip().lower()
    if mask_pii_mode not in {"all", "cnp_only", "off"}:
        raise ConfigError(f"recipe.prepare.mask_pii_mode must be 'all', 'cnp_only', or 'off', got {mask_pii_mode!r}")

    raw_near = prepare_cfg.get("near_dedup") or {}
    if not isinstance(raw_near, dict):
        raise ConfigError("recipe.prepare.near_dedup must be a mapping when set")
    near_action = str(raw_near.get("action", "warn")).strip().lower()
    if near_action not in {"warn", "drop"}:
        raise ConfigError(f"recipe.prepare.near_dedup.action must be 'warn' or 'drop', got {near_action!r}")
    near_threshold = float(raw_near.get("threshold", 0.8))
    if not (0.0 < near_threshold <= 1.0):
        raise ConfigError("recipe.prepare.near_dedup.threshold must be in (0, 1]")
    near_num_perm = int(raw_near.get("num_perm", 128))
    near_num_bands = int(raw_near.get("num_bands", 16))
    if near_num_perm < 1 or near_num_bands < 1 or near_num_perm % near_num_bands != 0:
        raise ConfigError("recipe.prepare.near_dedup.num_perm must be divisible by num_bands")
    near_shingle_n = int(raw_near.get("shingle_n", 5))
    if near_shingle_n < 1:
        raise ConfigError("recipe.prepare.near_dedup.shingle_n must be >= 1")

    pilot_rubric_cfg = prepare_cfg.get("pilot_rubric")
    if pilot_rubric_cfg is not None and not isinstance(pilot_rubric_cfg, dict):
        raise ConfigError("recipe.prepare.pilot_rubric must be a mapping when set")

    train_cfg = cfg.get("train") or {}
    if not isinstance(train_cfg, dict):
        raise ConfigError("recipe.train must be a mapping")
    tuning = str(train_cfg.get("tuning", "lora")).lower()
    if tuning not in {"lora", "full"}:
        raise ConfigError(f"recipe.train.tuning must be 'lora' or 'full', got {tuning!r}")

    out: dict[str, Any] = {
        **cfg,
        "name": name,
        "method": method,
        "seed": seed,
        "output_dir": output_dir,
        "model": {
            **model_cfg,
            "max_seq_len": max_seq_len,
        },
        "sources": sources,
        "prepare": {
            "decontam_paths": list(prepare_cfg.get("decontam_paths") or []),
            "decontam_text_keys": list(prepare_cfg.get("decontam_text_keys") or []),
            "decontam_ngram": decontam_ngram,
            "decontam_min_words": decontam_min_words,
            "blind_decontam_paths": list(prepare_cfg.get("blind_decontam_paths") or []),
            "blind_decontam_salt": str(prepare_cfg.get("blind_decontam_salt") or ""),
            "dedup_prompts": bool(prepare_cfg.get("dedup_prompts", True)),
            "near_dedup": {
                "enabled": bool(raw_near.get("enabled", False)),
                "action": near_action,
                "threshold": near_threshold,
                "shingle_n": near_shingle_n,
                "num_perm": near_num_perm,
                "num_bands": near_num_bands,
            },
            "mask_pii_mode": mask_pii_mode,
            "strict_json": bool(prepare_cfg.get("strict_json", False)),
            "validate_pilot_rubric": bool(prepare_cfg.get("validate_pilot_rubric", False)),
            "pilot_rubric": dict(pilot_rubric_cfg) if pilot_rubric_cfg else {},
            "drop_over_max_len": bool(prepare_cfg.get("drop_over_max_len", True)),
            "strict_release": bool(prepare_cfg.get("strict_release", False)),
            "val_ratio": val_ratio,
        },
        "train": {
            **train_cfg,
            "tuning": tuning,
            "merge_adapter": bool(train_cfg.get("merge_adapter", True)),
            "epochs": float(train_cfg.get("epochs", 2)),
            "learning_rate": float(train_cfg.get("learning_rate", 2e-5 if method == "sft" else 1e-6)),
            "batch_size": int(train_cfg.get("batch_size", 16)),
            "micro_batch_size": int(train_cfg.get("micro_batch_size", 2)),
            "beta": float(train_cfg.get("beta", 0.1)),
            "rpo_alpha": float(train_cfg.get("rpo_alpha", 0.5)) if method == "dpo" else 0.0,
        },
    }

    if "generate" in cfg and cfg["generate"] is not None:
        gen = cfg["generate"]
        if not isinstance(gen, dict):
            raise ConfigError("recipe.generate must be a mapping")
        if "endpoint" in gen and gen["endpoint"] is not None:
            gen = {**gen, "endpoint": validate_endpoint_config(gen["endpoint"], "generate.endpoint")}
        out["generate"] = gen

    if "judge" in cfg and cfg["judge"] is not None:
        jdg = cfg["judge"]
        if not isinstance(jdg, dict):
            raise ConfigError("recipe.judge must be a mapping")
        if "endpoint" in jdg and jdg["endpoint"] is not None:
            jdg = {**jdg, "endpoint": validate_endpoint_config(jdg["endpoint"], "judge.endpoint")}
        out["judge"] = jdg

    return out


def load_recipe(path: str | Path) -> dict[str, Any]:
    """Load and validate a post-training YAML recipe."""
    return validate_recipe(load_yaml(path))
