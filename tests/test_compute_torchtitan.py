"""Offline unit & Hypothesis property tests for TorchTitan + TorchFT DiLoCo config generation (ADR 0010)."""

from __future__ import annotations

import json
import struct
import tomllib
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from compute.rai_torchtitan_models import RaiShardedTokenDataset, rai_qwen3_flavor_specs
from compute.torchtitan_launch import main as launch_main
from rai.compute.torchtitan import (
    ALL_SHAPES,
    build_torchrun_command,
    build_torchtitan_config,
    flavor_name,
    min_vram_gb_for_shape,
    qwen3_model_args,
    render_torchtitan_toml,
    shard_indices_for_replica,
)


def test_every_rai_shape_produces_valid_qwen3_args_and_toml():
    specs = rai_qwen3_flavor_specs(vocab_size=96_000)
    assert set(specs) == {flavor_name(k) for k in ALL_SHAPES}

    for name, shape in ALL_SHAPES.items():
        args = qwen3_model_args(shape, vocab_size=96_000)
        assert args["dim"] == shape.width
        assert args["n_layers"] == shape.depth
        assert args["n_heads"] * args["head_dim"] == args["dim"]
        assert args["n_heads"] % args["n_kv_heads"] == 0
        assert args["qk_norm"] is True
        assert args["enable_weight_tying"] is shape.tie_word_embeddings

        cfg = build_torchtitan_config(
            shape_name=name,
            run_name=f"test-{name}",
            dump_folder="/tmp/out",
            tokenizer_path="tokenizer/frozen/bpe-96k-ro70",
            dataset_path="/tmp/shards",
            diloco=True,
            group_size=4,
            min_replica_size=1,
            replica_id=0,
            sync_steps=50,
            enable_checkpoint=True,
        )
        toml_text, digest = render_torchtitan_toml(cfg)
        parsed = tomllib.loads(toml_text)
        assert len(digest) == 64
        assert parsed["model"]["name"] == "qwen3"
        assert parsed["model"]["flavor"] == flavor_name(name)
        assert "vocab_size" not in parsed["model"]
        assert parsed["checkpoint"]["enable"] is True
        assert "enable_checkpoint" not in parsed["checkpoint"]
        assert parsed["parallelism"]["data_parallel_replicate_degree"] == 1
        assert parsed["fault_tolerance"]["enable"] is True
        assert parsed["fault_tolerance"]["semi_sync_method"] == "diloco"


@settings(max_examples=60)
@given(
    shape_name=st.sampled_from(sorted(ALL_SHAPES)),
    group_size=st.integers(min_value=1, max_value=32),
    sync_steps=st.integers(min_value=1, max_value=1000),
    is_anchor=st.booleans(),
)
def test_property_diloco_toml_invariants(shape_name: str, group_size: int, sync_steps: int, is_anchor: bool):
    replica_id = 0 if is_anchor else (group_size - 1)
    min_rep = max(1, group_size // 2)
    cfg = build_torchtitan_config(
        shape_name=shape_name,
        run_name="prop-run",
        dump_folder="/cache/run",
        tokenizer_path="/cache/tok",
        dataset_path="/cache/data",
        steps=100,
        diloco=True,
        group_size=group_size,
        min_replica_size=min_rep,
        replica_id=replica_id,
        sync_steps=sync_steps,
        enable_checkpoint=is_anchor,
        # Even if overrides try to raise static replicate degree, TorchFT invariant forces 1.
        extra_overrides={"parallelism": {"data_parallel_replicate_degree": 4}},
    )
    toml_text, _ = render_torchtitan_toml(cfg)
    parsed = tomllib.loads(toml_text)
    assert parsed["parallelism"]["data_parallel_replicate_degree"] == 1
    assert parsed["fault_tolerance"]["enable"] is True
    assert parsed["fault_tolerance"]["group_size"] == group_size
    assert 1 <= parsed["fault_tolerance"]["min_replica_size"] <= group_size
    assert parsed["fault_tolerance"]["replica_id"] == replica_id
    assert parsed["checkpoint"]["enable"] is is_anchor


def test_vram_floors_scale_monotonically():
    assert min_vram_gb_for_shape("150m") <= min_vram_gb_for_shape("500m")
    assert min_vram_gb_for_shape("500m") <= min_vram_gb_for_shape("1b")
    assert min_vram_gb_for_shape("1b") <= min_vram_gb_for_shape("3b-balanced")
    assert min_vram_gb_for_shape("3b-balanced") <= min_vram_gb_for_shape("8b")
    assert min_vram_gb_for_shape("3b-balanced", activation_checkpointing=False) > min_vram_gb_for_shape("3b-balanced")


def test_torchrun_command_builder_sets_diloco_env_and_args():
    argv, env = build_torchrun_command(
        config_path="/cache/run/config.toml",
        n_gpus=2,
        diloco=True,
        lighthouse_url="http://100.64.0.1:29510",
        replica_id=3,
        gloo_ifname="tailscale0",
    )
    assert "--nproc_per_node=2" in argv
    assert "--fault_tolerance.replica_id" in argv
    assert "3" in argv
    assert env["TORCHFT_LIGHTHOUSE"] == "http://100.64.0.1:29510"
    assert env["GLOO_SOCKET_IFNAME"] == "tailscale0"

    with pytest.raises(ValueError, match="lighthouse_url"):
        build_torchrun_command(config_path="/tmp/c.toml", n_gpus=1, diloco=True, replica_id=0)


@settings(max_examples=80)
@given(
    total_chunks=st.integers(min_value=0, max_value=200),
    group_size=st.integers(min_value=1, max_value=16),
)
def test_property_replica_sharding_is_disjoint_and_exhaustive(total_chunks: int, group_size: int):
    seen: list[int] = []
    for rep in range(group_size):
        seen.extend(shard_indices_for_replica(total_chunks, rep, group_size))
    assert len(seen) == total_chunks
    assert sorted(seen) == list(range(total_chunks))


def test_rai_sharded_token_dataset_reads_disjoint_sequences(tmp_path: Path):
    seq_len = 8
    chunk = seq_len + 1
    n_chunks = 6
    tokens = list(range(1, n_chunks * chunk + 1))
    (tmp_path / "tokens.ds").write_bytes(struct.pack(f"<{len(tokens)}I", *tokens))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"tokens": len(tokens), "token_size_in_bytes": 4, "vocab_size": 96_000}),
        encoding="utf-8",
    )

    ds0 = RaiShardedTokenDataset(tmp_path, seq_len=seq_len, replica_id=0, group_size=2)
    ds1 = RaiShardedTokenDataset(tmp_path, seq_len=seq_len, replica_id=1, group_size=2)
    items0 = list(ds0)
    items1 = list(ds1)
    assert len(items0) == 3
    assert len(items1) == 3
    # Every sequence pair (x, y) is shifted by 1 token and disjoint across replicas.
    for x, y in items0 + items1:
        assert len(x) == seq_len
        assert y == [t + 1 for t in x]
    starts0 = {x[0] for x, _ in items0}
    starts1 = {x[0] for x, _ in items1}
    assert starts0.isdisjoint(starts1)


def test_torchtitan_launch_dry_run_writes_toml_and_manifest(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / "manifest.json").write_text(
        json.dumps({"tokens": 100_000, "token_size_in_bytes": 4, "vocab_size": 96_000}),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run_out"
    rc = launch_main(
        [
            "--shape",
            "150m",
            "--shards",
            str(shard_dir),
            "--tokenizer",
            "tokenizer/frozen/bpe-96k-ro70",
            "--run-dir",
            str(run_dir),
            "--steps",
            "20",
            "--diloco",
            "--lighthouse",
            "http://100.64.0.1:29510",
            "--replica-id",
            "0",
            "--group-size",
            "2",
            "--min-replica-size",
            "1",
            "--sync-steps",
            "10",
            "--anchor",
            "--dry-run",
        ]
    )
    assert rc == 0
    cfg_path = run_dir / "config.toml"
    manifest_path = run_dir / "manifest.json"
    assert cfg_path.is_file()
    assert manifest_path.is_file()
    parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert parsed["fault_tolerance"]["enable"] is True
    assert parsed["checkpoint"]["enable"] is True
    assert "vocab_size" not in parsed["model"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["shape"] == "150m"
    assert manifest["diloco"] is True


def test_torchtitan_plugin_auto_registers_flavors_and_dataset_on_import(monkeypatch):
    import importlib
    import sys
    import types
    from dataclasses import dataclass

    @dataclass
    class FakeQwen3ModelArgs:
        dim: int
        n_layers: int
        n_heads: int
        n_kv_heads: int
        head_dim: int
        hidden_dim: int
        vocab_size: int
        max_seq_len: int
        rope_theta: float
        norm_eps: float
        qk_norm: bool
        enable_weight_tying: bool
        depth_init: bool

    @dataclass
    class FakeDatasetConfig:
        path: str
        loader: object
        sample_processor: object = None

    fake_qwen3_configs: dict = {}
    fake_datasets: dict = {}

    mod_tt = types.ModuleType("torchtitan")
    mod_models = types.ModuleType("torchtitan.models")
    mod_qwen3 = types.ModuleType("torchtitan.models.qwen3")
    mod_qwen3.qwen3_configs = fake_qwen3_configs  # type: ignore[attr-defined]
    mod_qwen3_model = types.ModuleType("torchtitan.models.qwen3.model")
    mod_qwen3_args = types.ModuleType("torchtitan.models.qwen3.model.args")
    mod_qwen3_args.Qwen3ModelArgs = FakeQwen3ModelArgs  # type: ignore[attr-defined]
    mod_ds_pkg = types.ModuleType("torchtitan.datasets")
    mod_hf_ds = types.ModuleType("torchtitan.datasets.hf_datasets")
    mod_hf_ds.DATASETS = fake_datasets  # type: ignore[attr-defined]
    mod_hf_ds.DatasetConfig = FakeDatasetConfig  # type: ignore[attr-defined]

    for name, mod in {
        "torchtitan": mod_tt,
        "torchtitan.models": mod_models,
        "torchtitan.models.qwen3": mod_qwen3,
        "torchtitan.models.qwen3.model": mod_qwen3_model,
        "torchtitan.models.qwen3.model.args": mod_qwen3_args,
        "torchtitan.datasets": mod_ds_pkg,
        "torchtitan.datasets.hf_datasets": mod_hf_ds,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setenv("RAI_VOCAB_SIZE", "65536")
    import compute.rai_torchtitan_models as plugin_mod

    importlib.reload(plugin_mod)
    assert set(fake_qwen3_configs) == {flavor_name(k) for k in ALL_SHAPES}
    assert fake_qwen3_configs["rai_150m"].vocab_size == 65536
    assert "rai_sharded" in fake_datasets
    assert callable(fake_datasets["rai_sharded"].loader)
    assert plugin_mod.AUTO_REGISTRATION_STATUS["dataset_registered"] is True


def test_build_torchtitan_config_grad_accum():
    cfg = build_torchtitan_config(
        shape_name="150m",
        run_name="ga-test",
        dump_folder="/tmp/ga",
        tokenizer_path="tok",
        dataset_path="ds",
        grad_accum=4,
    )
    assert cfg["training"]["gradient_accumulation_steps"] == 4
    with pytest.raises(ValueError, match="grad_accum"):
        build_torchtitan_config(
            shape_name="150m",
            run_name="ga-bad",
            dump_folder="/tmp/ga",
            tokenizer_path="tok",
            dataset_path="ds",
            grad_accum=0,
        )
