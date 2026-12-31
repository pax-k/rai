"""Offline unit tests for `src/rai/train_config.py` and `train/launch.py` (roadmap M1/M3, spec 003)."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rai.manifest import file_sha256, upstream_record
from rai.model_shapes import SCALE_CANDIDATES, SHAPES
from rai.train_config import EMBED_WD_EXCLUDE_PATTERN, GLOBAL_BATCH_SEQS, MICRO_BATCH_SIZE, nanotron_config

ROOT = Path(__file__).resolve().parents[1]


def _load_launch():
    spec = importlib.util.spec_from_file_location("train_launch", ROOT / "train/launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_fake_shards(
    shard_dir: Path,
    *,
    vocab_size: int = 64000,
    tokens: int = 3_000_000_000,
    tokenizer_dir: Path | None = None,
    eos_token_id: int = 1,
) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = tokenizer_dir or (shard_dir.parent / f"bpe-{vocab_size // 1000}k-ro70")
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_json = tok_dir / "tokenizer.json"
    if not tok_json.exists():
        tok_json.write_text('{"version": "1.0"}\n', encoding="utf-8")
    token_size = 2 if vocab_size <= 65536 else 4
    (shard_dir / "tokens.ds").write_bytes(b"\x00" * 16)
    manifest = {
        "tokenizer_dir": str(tok_dir),
        "tokenizer_sha256": file_sha256(tok_json),
        "vocab_size": vocab_size,
        "token_size_in_bytes": token_size,
        "eos_token_id": eos_token_id,
        "tokens": tokens,
        "docs": 1000,
        "max_docs": None,
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    return tok_dir


def test_train_config_2b_vs_4b_and_model_fields(tmp_path):
    s64 = tmp_path / "shards_64k"
    tok64 = _write_fake_shards(s64, vocab_size=64000, tokens=3_000_000_000)
    run64 = tmp_path / "150m-bpe-64k-ro70-s0"

    cfg64 = nanotron_config(SHAPES["150m"], s64, tok64, run64, seed=0, n_gpus=8)

    mc = cfg64["model"]["model_config"]
    shape = SHAPES["150m"]
    assert mc["is_qwen2_config"] is True
    assert mc["hidden_size"] == shape.width == 1024
    assert mc["num_hidden_layers"] == shape.depth == 12
    assert mc["num_attention_heads"] == shape.n_heads == 8
    assert mc["num_key_value_heads"] == shape.n_kv_heads == 4
    assert mc["intermediate_size"] == shape.intermediate == 2816
    assert mc["max_position_embeddings"] == shape.context == 4096
    assert mc["rope_theta"] == shape.rope_theta == 500_000.0
    assert mc["rms_norm_eps"] == shape.rms_norm_eps == 1e-6
    assert mc["hidden_act"] == "silu"
    assert mc["bos_token_id"] == 0
    assert mc["eos_token_id"] == 1
    assert mc["vocab_size"] == 64000
    assert mc["qk_norm"] is True
    assert mc["tie_word_embeddings"] is True
    assert mc["attention_bias"] is False
    assert mc["rope_interleaved"] is False
    assert mc["log_attn_probs"] is False
    assert mc["_use_doc_masking"] is True
    assert mc["_use_qkv_packed"] is True
    assert mc["_attn_implementation"] == "flash_attention_2"

    assert cfg64["model"]["dtype"] == "bfloat16"
    assert cfg64["model"]["init_method"] == {"std": 0.02, "scaling_method": "NUM_LAYERS"}
    assert cfg64["model"]["make_vocab_size_divisible_by"] == 1

    toks = cfg64["tokens"]
    assert toks["sequence_length"] == 4096
    assert toks["micro_batch_size"] == MICRO_BATCH_SIZE == 4
    assert toks["batch_accumulation_per_replica"] == GLOBAL_BATCH_SEQS // (8 * 4) == 4
    assert toks["train_steps"] == 3_000_000_000 // (128 * 4097)

    opt = cfg64["optimizer"]
    assert opt["zero_stage"] == 1
    assert opt["accumulate_grad_in_fp32"] is True
    assert opt["weight_decay"] == 0.1
    assert opt["weight_decay_exclude_named_params"] == [".*norm.*"]
    assert opt["clip_grad"] == 1.0
    assert opt["optimizer_factory"]["name"] == "adamW"
    assert opt["optimizer_factory"]["adam_beta1"] == 0.9
    assert opt["optimizer_factory"]["adam_beta2"] == 0.95
    assert opt["optimizer_factory"]["adam_eps"] == 1e-8

    lrs = opt["learning_rate_scheduler"]
    expected_steps = toks["train_steps"]
    expected_decay_start = round(0.8 * expected_steps)
    assert lrs["learning_rate"] == 1e-3
    assert lrs["lr_warmup_style"] == "linear"
    assert lrs["lr_decay_style"] == "linear"
    assert lrs["lr_warmup_steps"] == min(1000, round(0.05 * expected_steps))
    assert lrs["lr_decay_starting_step"] == expected_decay_start
    assert lrs["lr_decay_steps"] == expected_steps - expected_decay_start
    assert lrs["min_decay_lr"] == pytest.approx(5e-5)

    assert cfg64["checkpoints"]["checkpoint_interval"] == expected_decay_start // 4
    assert cfg64["checkpoints"]["save_final_state"] is True
    assert cfg64["checkpoints"]["checkpoints_path"] == str(run64 / "checkpoints")

    ds = cfg64["data_stages"][0]["data"]["dataset"]
    assert cfg64["data_stages"][0]["name"] == "stable"
    assert cfg64["data_stages"][0]["start_training_step"] == 1
    assert ds["token_size_in_bytes"] == 2
    assert ds["vocab_size"] == 64000
    assert ds["dataset_folder"] == [str(s64)]
    assert ds["tokenizer_name"] == cfg64["tokenizer"]["tokenizer_name_or_path"] == str(tok64)
    assert ds["return_positions"] is True
    assert ds["shuffle_files"] is False
    assert ds["skip_in_stream"] is False

    assert cfg64["general"]["project"] == "rai-exp2"
    assert cfg64["general"]["run"] == run64.name
    assert cfg64["general"]["seed"] == 0

    # 96k vocab -> 4 bytes per token
    s96 = tmp_path / "shards_96k"
    tok96 = _write_fake_shards(s96, vocab_size=96000, tokens=2_900_000_000)
    cfg96 = nanotron_config(SHAPES["150m"], s96, tok96, tmp_path / "run96", seed=1, n_gpus=8)
    assert cfg96["data_stages"][0]["data"]["dataset"]["token_size_in_bytes"] == 4
    assert cfg96["model"]["model_config"]["vocab_size"] == 96000


def test_train_config_guards_and_small_max_steps(tmp_path):
    s = tmp_path / "shards_small"
    tok = _write_fake_shards(s, vocab_size=64000, tokens=524_415)  # 1 token short of 1 step

    with pytest.raises(ValueError, match="fewer than one training step"):
        nanotron_config(SHAPES["150m"], s, tok, tmp_path / "r", seed=0, n_gpus=8)

    for bad_gpus in (0, 3, 5, 6, 64):
        with pytest.raises(ValueError, match="divide global batch size"):
            nanotron_config(SHAPES["150m"], s, tok, tmp_path / "r", seed=0, n_gpus=bad_gpus, max_steps=10)

    for small_steps in (1, 2, 5, 10):
        cfg = nanotron_config(SHAPES["tiny"], s, tok, tmp_path / "r", seed=0, n_gpus=8, max_steps=small_steps)
        lrs = cfg["optimizer"]["learning_rate_scheduler"]
        assert cfg["tokens"]["train_steps"] == small_steps
        assert lrs["lr_decay_steps"] >= 1
        assert lrs["lr_decay_starting_step"] < small_steps
        if lrs["lr_decay_starting_step"] > 0:
            assert lrs["lr_warmup_steps"] < lrs["lr_decay_starting_step"]
        else:
            assert lrs["lr_warmup_steps"] == 0
        if lrs["lr_warmup_steps"] == 0:
            assert lrs["lr_warmup_style"] is None
        else:
            assert lrs["lr_warmup_style"] == "linear"
        assert cfg["checkpoints"]["checkpoint_interval"] >= 1

    # Explicitly check max_steps=10 schedule numbers
    cfg10 = nanotron_config(SHAPES["tiny"], s, tok, tmp_path / "r", seed=0, n_gpus=8, max_steps=10)
    lrs10 = cfg10["optimizer"]["learning_rate_scheduler"]
    assert lrs10["lr_decay_starting_step"] == 8
    assert lrs10["lr_decay_steps"] == 2
    assert lrs10["lr_warmup_steps"] == 0
    assert cfg10["checkpoints"]["checkpoint_interval"] == 2


def test_emitted_keys_match_nanotron_dataclasses(tmp_path):
    """Cross-check every emitted config key against nanotron's actual config dataclasses at a1d47c7."""
    cfg_dir = ROOT / "train/.nanotron/src/nanotron/config"
    if not cfg_dir.is_dir():
        pytest.skip("train/.nanotron not cloned")

    def _class_fields(path: Path) -> dict[str, set[str]]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        out: dict[str, set[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                names = {
                    stmt.target.id
                    for stmt in node.body
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
                }
                out[node.name] = names
        return out

    cfg_classes = _class_fields(cfg_dir / "config.py")
    model_classes = _class_fields(cfg_dir / "models_config.py")
    par_classes = _class_fields(cfg_dir / "parallelism_config.py")
    # Patch adds `qk_norm: bool = False` to Qwen2Config even when train/.nanotron is untouched a1d47c7.
    qwen_fields = model_classes["Qwen2Config"] | {"qk_norm"}

    s = tmp_path / "shards"
    tok = _write_fake_shards(s, vocab_size=64000, tokens=10_000_000)
    cfg = nanotron_config(SHAPES["150m"], s, tok, tmp_path / "run", seed=0, n_gpus=8)

    assert set(cfg.keys()) <= cfg_classes["Config"]
    assert set(cfg["general"].keys()) <= cfg_classes["GeneralArgs"]
    assert set(cfg["parallelism"].keys()) <= par_classes["ParallelismArgs"]
    assert set(cfg["model"].keys()) <= cfg_classes["ModelArgs"]
    assert set(cfg["model"]["init_method"].keys()) <= model_classes["RandomInit"]
    assert set(cfg["model"]["model_config"].keys()) <= qwen_fields
    assert set(cfg["tokens"].keys()) <= cfg_classes["TokensArgs"]
    assert set(cfg["optimizer"].keys()) <= cfg_classes["OptimizerArgs"]
    assert set(cfg["optimizer"]["optimizer_factory"].keys()) <= cfg_classes["AdamWOptimizerArgs"]
    assert set(cfg["optimizer"]["learning_rate_scheduler"].keys()) <= cfg_classes["LRSchedulerArgs"]
    assert set(cfg["checkpoints"].keys()) <= cfg_classes["CheckpointsArgs"]
    assert set(cfg["tokenizer"].keys()) <= cfg_classes["TokenizerArgs"]
    assert set(cfg["logging"].keys()) <= cfg_classes["LoggingArgs"]
    stage = cfg["data_stages"][0]
    assert set(stage.keys()) <= cfg_classes["DatasetStageArgs"]
    assert set(stage["data"].keys()) <= cfg_classes["DataArgs"]
    assert set(stage["data"]["dataset"].keys()) <= cfg_classes["NanosetDatasetsArgs"]


def test_launch_dry_run_naming_refusals_and_provenance(tmp_path, monkeypatch):
    launch = _load_launch()
    shards = tmp_path / "shards"
    tok_dir = _write_fake_shards(shards, vocab_size=64000, tokens=10_000_000, tokenizer_dir=tmp_path / "bpe-64k-ro70")
    out_root = tmp_path / "runs"

    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    # Dirty tree refused without --allow-dirty
    monkeypatch.setattr(launch, "git_state", lambda _root=ROOT: {"commit": "abc123", "dirty": True, "changed": ["x"]})
    rc = launch.main([
        "--shape", "150m", "--shards", str(shards), "--seed", "0", "--gpus", "8",
        "--out-root", str(out_root), "--dry-run",
    ])
    assert rc == 1
    assert not out_root.exists()

    # Succeeds with --allow-dirty and records allow_dirty + provenance
    rc = launch.main([
        "--shape", "150m", "--shards", str(shards), "--seed", "0", "--gpus", "8",
        "--out-root", str(out_root), "--allow-dirty", "--dry-run",
    ])
    assert rc == 0
    run_dir = out_root / "150m-bpe-64k-ro70-s0"
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "manifest.json").is_file()

    cfg_disk = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert cfg_disk["general"]["run"] == "150m-bpe-64k-ro70-s0"
    assert cfg_disk["data_stages"][0]["data"]["dataset"]["token_size_in_bytes"] == 2

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["shape"] == "150m"
    assert manifest["allow_dirty"] is True
    assert manifest["shards"] == upstream_record(shards / "manifest.json")
    assert manifest["tokenizer_sha256"] == file_sha256(tok_dir / "tokenizer.json")
    assert manifest["config"]["sha256"] == file_sha256(run_dir / "config.yaml")
    assert manifest["tracker"] == {
        "wandb_project": "rai-runs",
        "wandb_run": "150m-bpe-64k-ro70-s0",
        "mode": "offline",
    }
    assert manifest["nanotron_patch_sha256"] == file_sha256(ROOT / "train/nanotron-qk-norm.patch")
    assert manifest["train_requirements_sha256"] == file_sha256(ROOT / "train/requirements.txt")
    assert isinstance(manifest["nanotron_commit"], str) and len(manifest["nanotron_commit"]) == 40

    # Non-empty run_dir refused without --overwrite
    rc_dup = launch.main([
        "--shape", "150m", "--shards", str(shards), "--seed", "0", "--gpus", "8",
        "--out-root", str(out_root), "--allow-dirty", "--dry-run",
    ])
    assert rc_dup == 1

    # Allowed with --overwrite
    rc_ow = launch.main([
        "--shape", "150m", "--shards", str(shards), "--seed", "0", "--gpus", "8",
        "--out-root", str(out_root), "--allow-dirty", "--overwrite", "--dry-run",
    ])
    assert rc_ow == 0

    # Non-default LR appends -lr6e-4 and online W&B mode when WANDB_API_KEY is set
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    rc_lr = launch.main([
        "--shape", "150m", "--shards", str(shards), "--seed", "0", "--gpus", "8",
        "--lr", "6e-4", "--out-root", str(out_root), "--allow-dirty", "--dry-run",
    ])
    assert rc_lr == 0
    lr_dir = out_root / "150m-bpe-64k-ro70-s0-lr6e-4"
    assert (lr_dir / "config.yaml").is_file()
    lr_manifest = json.loads((lr_dir / "manifest.json").read_text(encoding="utf-8"))
    assert lr_manifest["tracker"]["mode"] == "online"

    # Explicit --run-name and --project override default naming
    rc_named = launch.main([
        "--shape", "tiny", "--shards", str(shards), "--seed", "0", "--gpus", "8",
        "--max-steps", "10", "--run-name", "custom-smoke", "--project", "custom-proj",
        "--out-root", str(out_root), "--allow-dirty", "--dry-run",
    ])
    assert rc_named == 0
    assert (out_root / "custom-smoke" / "config.yaml").is_file()
    named_cfg = yaml.safe_load((out_root / "custom-smoke" / "config.yaml").read_text(encoding="utf-8"))
    assert named_cfg["general"]["project"] == "custom-proj"
    named_manifest = json.loads((out_root / "custom-smoke" / "manifest.json").read_text(encoding="utf-8"))
    assert named_manifest["tracker"]["wandb_project"] == "custom-proj"

    # --out-root basename derives rai-<name> project name (e.g. exp3 -> rai-exp3)
    exp3_root = tmp_path / "exp3"
    rc_exp3 = launch.main([
        "--shape", "tiny", "--shards", str(shards), "--seed", "0", "--gpus", "8",
        "--max-steps", "10", "--out-root", str(exp3_root), "--allow-dirty", "--dry-run",
    ])
    assert rc_exp3 == 0
    exp3_cfg = yaml.safe_load((exp3_root / "tiny-bpe-64k-ro70-s0" / "config.yaml").read_text(encoding="utf-8"))
    assert exp3_cfg["general"]["project"] == "rai-exp3"


def test_launch_subprocess_avoids_tokenize_shadow_and_propagates_exit_code(tmp_path, monkeypatch):
    shards = tmp_path / "shards"
    _write_fake_shards(shards, vocab_size=64000, tokens=10_000_000, tokenizer_dir=tmp_path / "bpe-64k-ro70")
    out_root = tmp_path / "runs"

    # Direct subprocess invocation exercises sys.path[0] == train/ (must not shadow stdlib `tokenize`).
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "train/launch.py"),
            "--shape", "tiny",
            "--shards", str(shards),
            "--seed", "0",
            "--gpus", "8",
            "--max-steps", "10",
            "--out-root", str(out_root),
            "--allow-dirty",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert (out_root / "tiny-bpe-64k-ro70-s0" / "manifest.json").is_file()

    # Verify _run_torchrun tees stdout+stderr to train.log and returns exact non-zero exit code.
    launch = _load_launch()
    log_path = tmp_path / "train.log"
    rc = launch._run_torchrun(
        [sys.executable, "-c", "import os, sys; print('CONN=' + os.environ['CUDA_DEVICE_MAX_CONNECTIONS']); print('err', file=sys.stderr); sys.exit(7)"],
        env={**dict(launch.os.environ), "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
        log_path=log_path,
        cwd=tmp_path,
    )
    assert rc == 7
    log_text = log_path.read_text(encoding="utf-8")
    assert "CONN=1" in log_text
    assert "err" in log_text


def test_x9_recipe_knobs_and_scale_candidate_tying(tmp_path, monkeypatch):
    """Verify X9 recipe knobs (WSD decay-to-0 / 1-sqrt, embedding WD exclusion) & U2 guards (z-loss, untied 8B)."""
    s = tmp_path / "shards_96k"
    tok = _write_fake_shards(s, vocab_size=96000, tokens=100_000_000)

    cfg = nanotron_config(
        SHAPES["150m"],
        s,
        tok,
        tmp_path / "x9",
        seed=0,
        n_gpus=8,
        lr_decay_style="1-sqrt",
        min_decay_lr_ratio=0.0,
        exclude_embed_weight_decay=True,
        z_loss_enabled=True,
        z_loss_coefficient=2e-4,
        no_rope_layer=4,
    )
    lrs = cfg["optimizer"]["learning_rate_scheduler"]
    assert lrs["lr_decay_style"] == "1-sqrt"
    assert lrs["min_decay_lr"] == 0.0
    assert cfg["optimizer"]["weight_decay_exclude_named_params"] == [".*norm.*", EMBED_WD_EXCLUDE_PATTERN]
    # Exact nanotron parameter name from Qwen2ForTraining.get_embeddings_lm_head_tied_names()
    assert re.match(
        EMBED_WD_EXCLUDE_PATTERN,
        "model.token_position_embeddings.pp_block.token_embedding.weight",
    )
    mc = cfg["model"]["model_config"]
    assert mc["z_loss_enabled"] is True
    assert mc["z_loss_coefficient"] == pytest.approx(2e-4)
    assert mc["no_rope_layer"] == 4
    assert mc["tie_word_embeddings"] is True

    # 8B scale candidate propagates untied embeddings
    cfg8 = nanotron_config(SCALE_CANDIDATES["8b"], s, tok, tmp_path / "run8b", seed=0, n_gpus=8, max_steps=10)
    assert cfg8["model"]["model_config"]["tie_word_embeddings"] is False
    assert cfg8["model"]["model_config"]["num_attention_heads"] == 32
    assert cfg8["model"]["model_config"]["num_key_value_heads"] == 8

    # Validation guards on invalid recipe parameters
    with pytest.raises(ValueError, match="lr_decay_style"):
        nanotron_config(SHAPES["150m"], s, tok, tmp_path / "bad1", seed=0, n_gpus=8, lr_decay_style="exp")
    with pytest.raises(ValueError, match="min_decay_lr_ratio"):
        nanotron_config(SHAPES["150m"], s, tok, tmp_path / "bad2", seed=0, n_gpus=8, min_decay_lr_ratio=-0.1)
    with pytest.raises(ValueError, match="z_loss_coefficient"):
        nanotron_config(SHAPES["150m"], s, tok, tmp_path / "bad3", seed=0, n_gpus=8, z_loss_coefficient=0.0)
    with pytest.raises(ValueError, match="no_rope_layer"):
        nanotron_config(SHAPES["150m"], s, tok, tmp_path / "bad4", seed=0, n_gpus=8, no_rope_layer=1)
    with pytest.raises(ValueError, match="must divide shape.depth"):
        nanotron_config(SHAPES["150m"], s, tok, tmp_path / "bad5", seed=0, n_gpus=8, no_rope_layer=5)
    with pytest.raises(ValueError, match="project"):
        nanotron_config(SHAPES["150m"], s, tok, tmp_path / "bad6", seed=0, n_gpus=8, project="  ")

    # CLI wiring via train/launch.py --dry-run produces distinct non-colliding run dir
    launch = _load_launch()
    out_root = tmp_path / "runs_x9"
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    rc = launch.main([
        "--shape", "150m",
        "--shards", str(s),
        "--seed", "0",
        "--gpus", "8",
        "--lr-decay-style", "1-sqrt",
        "--min-decay-lr-ratio", "0.0",
        "--exclude-embed-wd",
        "--z-loss",
        "--out-root", str(out_root),
        "--allow-dirty",
        "--dry-run",
    ])
    assert rc == 0
    x9_dir = out_root / "150m-bpe-96k-ro70-s0-decay-1-sqrt-minlr0-noembwd-zloss"
    assert (x9_dir / "config.yaml").is_file()
    cfg_disk = yaml.safe_load((x9_dir / "config.yaml").read_text(encoding="utf-8"))
    assert cfg_disk["optimizer"]["learning_rate_scheduler"]["lr_decay_style"] == "1-sqrt"
    assert cfg_disk["optimizer"]["learning_rate_scheduler"]["min_decay_lr"] == 0.0
    assert cfg_disk["optimizer"]["weight_decay_exclude_named_params"] == [".*norm.*", EMBED_WD_EXCLUDE_PATTERN]
    assert cfg_disk["model"]["model_config"]["z_loss_enabled"] is True
