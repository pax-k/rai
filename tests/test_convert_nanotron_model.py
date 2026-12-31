"""Offline CPU unit tests for `tools/convert_nanotron_model.py` (roadmap M4, spec 003)."""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from safetensors.torch import safe_open, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "convert_nanotron_model",
    ROOT / "tools/convert_nanotron_model.py",
)
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)


TINY_MCFG = {
    "is_qwen2_config": True,
    "vocab_size": 97,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 500_000.0,
    "rope_interleaved": False,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "qk_norm": True,
    "hidden_act": "silu",
    "bos_token_id": 0,
    "eos_token_id": 1,
}


def _make_random_hf_qwen3(mcfg: dict = TINY_MCFG, *, dtype=torch.float32, seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=mcfg["vocab_size"],
        hidden_size=mcfg["hidden_size"],
        intermediate_size=mcfg["intermediate_size"],
        num_hidden_layers=mcfg["num_hidden_layers"],
        num_attention_heads=mcfg["num_attention_heads"],
        num_key_value_heads=mcfg["num_key_value_heads"],
        head_dim=mcfg["hidden_size"] // mcfg["num_attention_heads"],
        rms_norm_eps=mcfg["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": mcfg["rope_theta"]},
        max_position_embeddings=mcfg["max_position_embeddings"],
        tie_word_embeddings=mcfg["tie_word_embeddings"],
        attention_bias=mcfg["attention_bias"],
        hidden_act=mcfg["hidden_act"],
        bos_token_id=mcfg["bos_token_id"],
        eos_token_id=mcfg["eos_token_id"],
        dtype="bfloat16",
    )
    model = Qwen3ForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for name, param in model.state_dict().items():
        if name == "lm_head.weight" and mcfg["tie_word_embeddings"]:
            continue
        if "norm" in name:
            sd[name] = (1.0 + 0.1 * torch.randn(param.shape, generator=g)).to(dtype)
        else:
            sd[name] = (0.05 * torch.randn(param.shape, generator=g)).to(dtype)
    if mcfg["tie_word_embeddings"]:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=True, assign=True)
    model.tie_weights()
    model.eval()
    return model


def _write_nanotron_checkpoint(
    ckpt_dir: Path,
    hf_model: Qwen3ForCausalLM,
    mcfg: dict = TINY_MCFG,
    *,
    include_lm_head: bool = False,
) -> None:
    """Write a Hugging Face Qwen3ForCausalLM into exact nanotron on-disk checkpoint layout.

    - Sharded params (`token_embedding`, `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, optional
      `lm_head`) -> `model_weight_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`
    - Unsharded params (`input_layernorm`, `post_attention_layernorm`, `final_layer_norm`, `q_norm`,
      `k_norm`) -> `model_weight.safetensors`
    """
    sd = hf_model.state_dict()
    model_root = ckpt_dir / "model"

    def _save(dotted: str, tensor: torch.Tensor, *, sharded: bool) -> None:
        parts = dotted.split(".")
        parent = model_root.joinpath(*parts[:-1])
        parent.mkdir(parents=True, exist_ok=True)
        leaf = parts[-1]
        if sharded:
            fname = f"model_{leaf}_pp-rank-0-of-1_tp-rank-0-of-1.safetensors"
        else:
            fname = f"model_{leaf}.safetensors"
        save_file({"data": tensor.detach().cpu().contiguous()}, parent / fname)

    _save(
        "model.token_position_embeddings.pp_block.token_embedding.weight",
        sd["model.embed_tokens.weight"],
        sharded=True,
    )
    _save("model.final_layer_norm.pp_block.weight", sd["model.norm.weight"], sharded=False)
    if include_lm_head:
        _save("model.lm_head.pp_block.weight", sd["lm_head.weight"], sharded=True)

    for i in range(mcfg["num_hidden_layers"]):
        hp = f"model.layers.{i}."
        npfx = f"model.decoder.{i}.pp_block."
        _save(npfx + "input_layernorm.weight", sd[hp + "input_layernorm.weight"], sharded=False)
        _save(npfx + "post_attention_layernorm.weight", sd[hp + "post_attention_layernorm.weight"], sharded=False)
        qkv = torch.cat(
            [sd[hp + "self_attn.q_proj.weight"], sd[hp + "self_attn.k_proj.weight"], sd[hp + "self_attn.v_proj.weight"]],
            dim=0,
        )
        _save(npfx + "attn.qkv_proj.weight", qkv, sharded=True)
        _save(npfx + "attn.o_proj.weight", sd[hp + "self_attn.o_proj.weight"], sharded=True)
        _save(npfx + "attn.q_norm.weight", sd[hp + "self_attn.q_norm.weight"], sharded=False)
        _save(npfx + "attn.k_norm.weight", sd[hp + "self_attn.k_norm.weight"], sharded=False)
        gate_up = torch.cat(
            [sd[hp + "mlp.gate_proj.weight"], sd[hp + "mlp.up_proj.weight"]],
            dim=0,
        )
        _save(npfx + "mlp.gate_up_proj.weight", gate_up, sharded=True)
        _save(npfx + "mlp.down_proj.weight", sd[hp + "mlp.down_proj.weight"], sharded=True)


def _write_run_files(run_dir: Path, tok_dir: Path, mcfg: dict = TINY_MCFG) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text('{"bos_token": "<|begin_of_text|>"}\n', encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")

    cfg = {
        "general": {"project": "rai-exp2", "run": run_dir.name, "seed": 0},
        "model": {"dtype": "bfloat16", "model_config": mcfg},
        "tokenizer": {"tokenizer_name_or_path": str(tok_dir)},
    }
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({"shape": "tiny"}) + "\n", encoding="utf-8")
    return cfg_path


@pytest.mark.parametrize("include_lm_head", [False, True])
def test_roundtrip_conversion_fp32_and_bf16_tied(tmp_path, include_lm_head):
    # 1. Exact fp32 logit agreement (< 1e-5)
    orig_fp32 = _make_random_hf_qwen3(dtype=torch.float32, seed=42)
    ckpt_fp32 = tmp_path / f"ckpt_fp32_{include_lm_head}"
    _write_nanotron_checkpoint(ckpt_fp32, orig_fp32, include_lm_head=include_lm_head)

    state = conv.load_nanotron_state(ckpt_fp32)
    rebuilt_fp32 = conv.build_hf_model(state, TINY_MCFG, dtype=torch.float32)
    probe = conv.make_probe_batch(TINY_MCFG["vocab_size"], batch_size=2, seq_len=24, seed=7)
    with torch.no_grad():
        logits_orig = orig_fp32(probe).logits
        logits_rebuilt = rebuilt_fp32(probe).logits
    assert (logits_orig - logits_rebuilt).abs().max().item() < 1e-5
    assert rebuilt_fp32.lm_head.weight.data_ptr() == rebuilt_fp32.model.embed_tokens.weight.data_ptr()

    # 2. Full on-disk bf16 conversion + reload + manifest + tokenizer copy + zero deprecation warnings
    orig_bf16 = _make_random_hf_qwen3(dtype=torch.bfloat16, seed=13)
    run_dir = tmp_path / f"run_{include_lm_head}"
    ckpt_bf16 = run_dir / "checkpoints" / "10"
    _write_nanotron_checkpoint(ckpt_bf16, orig_bf16, include_lm_head=include_lm_head)
    tok_dir = tmp_path / "tok"
    cfg_path = _write_run_files(run_dir, tok_dir)
    out_dir = tmp_path / f"hf_out_{include_lm_head}"

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
        rc = conv.main(["--checkpoint", str(ckpt_bf16), "--config", str(cfg_path), "--out", str(out_dir)])
    assert rc == 0

    # Verify saved safetensors are bfloat16
    sf_files = list(out_dir.glob("*.safetensors"))
    assert len(sf_files) >= 1
    for sf in sf_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            dtypes = {f.get_tensor(k).dtype for k in list(f.keys())}
            assert dtypes == {torch.bfloat16}

    # Verify config.json has non-deprecated rope_parameters and dtype
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["rope_parameters"]["rope_theta"] == 500_000.0
    assert saved_cfg["dtype"] == "bfloat16"
    assert saved_cfg["tie_word_embeddings"] is True

    # Reload and verify tied weights, fp32 rotary inv_freq, and bf16 logit parity (< 1e-2)
    reloaded = Qwen3ForCausalLM.from_pretrained(out_dir)
    reloaded.eval()
    assert reloaded.lm_head.weight.data_ptr() == reloaded.model.embed_tokens.weight.data_ptr()
    assert {p.dtype for p in reloaded.parameters()} == {torch.bfloat16}
    assert reloaded.model.rotary_emb.inv_freq.dtype == torch.float32
    with torch.no_grad():
        diff = (orig_bf16(probe).logits.float() - reloaded(probe).logits.float()).abs().max().item()
    assert diff < 1e-2

    # Tokenizer files copied & manifest written
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()
    assert (out_dir / "chat_template.jinja").is_file()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dtype"] == "bfloat16"
    assert manifest["upstream"]["sha256"]
    assert len(manifest["checkpoint_files"]) > 0
    assert manifest["parity"] is None


def test_unknown_missing_and_mismatched_tied_lm_head_raise(tmp_path):
    orig = _make_random_hf_qwen3(dtype=torch.bfloat16, seed=1)
    ckpt = tmp_path / "ckpt"
    _write_nanotron_checkpoint(ckpt, orig, include_lm_head=False)

    # Extra unknown safetensors file raises
    extra_dir = ckpt / "model" / "model" / "decoder" / "0" / "pp_block" / "attn" / "mystery"
    extra_dir.mkdir(parents=True, exist_ok=True)
    save_file({"data": torch.zeros(4)}, extra_dir / "model_weight.safetensors")

    state_extra = conv.load_nanotron_state(ckpt)
    with pytest.raises(conv.ConversionError, match="unmapped nanotron parameters"):
        conv.to_hf(state_extra, TINY_MCFG)

    # Remove extra, verify missing q_norm raises
    (extra_dir / "model_weight.safetensors").unlink()
    qnorm_file = ckpt / "model" / "model" / "decoder" / "0" / "pp_block" / "attn" / "q_norm" / "model_weight.safetensors"
    qnorm_file.unlink()
    state_missing = conv.load_nanotron_state(ckpt)
    with pytest.raises(conv.ConversionError, match="missing nanotron parameters"):
        conv.to_hf(state_missing, TINY_MCFG)

    # Mismatched lm_head with tie_word_embeddings=True raises
    ckpt2 = tmp_path / "ckpt_bad_tie"
    _write_nanotron_checkpoint(ckpt2, orig, include_lm_head=True)
    state_bad_tie = conv.load_nanotron_state(ckpt2)
    state_bad_tie["model.lm_head.pp_block.weight"] = state_bad_tie["model.lm_head.pp_block.weight"] + 1.0
    with pytest.raises(conv.ConversionError, match="tie_word_embeddings=True"):
        conv.to_hf(state_bad_tie, TINY_MCFG)


@pytest.mark.parametrize(
    "bad_filename",
    [
        "model_weight_pp-rank-0-of-1_tp-rank-0-of-2.safetensors",
        "model_weight_pp-rank-0-of-2_tp-rank-0-of-1.safetensors",
        "model_weight_pp-rank-0-of-1_tp-rank-1-of-1.safetensors",
        "unexpected_name.safetensors",
    ],
)
def test_sharded_tp_pp_gt_1_and_bad_filenames_raise(tmp_path, bad_filename):
    ckpt = tmp_path / "ckpt_sharded"
    d = ckpt / "model" / "model" / "decoder" / "0" / "pp_block" / "attn" / "qkv_proj"
    d.mkdir(parents=True, exist_ok=True)
    save_file({"data": torch.zeros(4, 4)}, d / bad_filename)
    with pytest.raises(conv.ConversionError):
        conv.load_nanotron_state(ckpt)


def test_parity_metrics_and_cli_check_parity(tmp_path, monkeypatch, capsys):
    # Direct unit test of compute_parity_metrics
    a = torch.randn(2, 16, 97)
    ok_bf16 = conv.compute_parity_metrics(a, a + 1e-3, dtype="bfloat16")
    assert ok_bf16["passed"] is True
    assert ok_bf16["max_abs_diff"] == pytest.approx(1e-3, abs=1e-5)

    fail_bf16 = conv.compute_parity_metrics(a, a + 5e-2, dtype="bfloat16")
    assert fail_bf16["passed"] is False

    ok_fp32 = conv.compute_parity_metrics(a, a + 1e-4, dtype="float32")
    assert ok_fp32["passed"] is True

    fail_fp32 = conv.compute_parity_metrics(a, a + 2e-3, dtype="float32")
    assert fail_fp32["passed"] is False

    nan_tensor = a.clone()
    nan_tensor[0, 0, 0] = float("nan")
    assert conv.compute_parity_metrics(nan_tensor, a, dtype="bfloat16")["passed"] is False

    # End-to-end CLI --check-parity pass & fail using mocked nanotron forward logits
    orig = _make_random_hf_qwen3(dtype=torch.bfloat16, seed=5)
    run_dir = tmp_path / "run_parity"
    ckpt = run_dir / "checkpoints" / "10"
    _write_nanotron_checkpoint(ckpt, orig, include_lm_head=False)
    cfg_path = _write_run_files(run_dir, tmp_path / "tok_parity")

    # Simulate nanotron being importable and returning matching logits
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "nanotron" else None)

    def _matching_nt_logits(_ckpt, _cfg, probe_ids, *, dtype_name="bfloat16"):
        with torch.no_grad():
            return orig(probe_ids).logits.detach().cpu()

    monkeypatch.setattr(conv, "nanotron_forward_logits", _matching_nt_logits)

    out_ok = tmp_path / "out_parity_ok"
    rc_ok = conv.main([
        "--checkpoint", str(ckpt), "--config", str(cfg_path), "--out", str(out_ok), "--check-parity",
    ])
    assert rc_ok == 0
    m_ok = json.loads((out_ok / "manifest.json").read_text(encoding="utf-8"))
    assert m_ok["parity"]["passed"] is True
    assert m_ok["parity"]["max_abs_diff"] < 1e-2

    # Failing parity exits 1, records parity metrics in manifest.json, and reports mean_abs_diff/mean_tol/all_finite
    def _divergent_nt_logits(_ckpt, _cfg, probe_ids, *, dtype_name="bfloat16"):
        with torch.no_grad():
            return orig(probe_ids).logits.detach().cpu() + 0.5

    monkeypatch.setattr(conv, "nanotron_forward_logits", _divergent_nt_logits)
    capsys.readouterr()

    out_fail = tmp_path / "out_parity_fail"
    rc_fail = conv.main([
        "--checkpoint", str(ckpt), "--config", str(cfg_path), "--out", str(out_fail), "--check-parity",
    ])
    assert rc_fail == 1
    err = capsys.readouterr().err
    assert "mean_abs_diff=" in err
    assert "mean_tol=" in err
    assert "all_finite=" in err
    m_fail = json.loads((out_fail / "manifest.json").read_text(encoding="utf-8"))
    assert m_fail["parity"]["passed"] is False
    assert m_fail["parity"]["max_abs_diff"] >= 0.4


def test_converter_rejects_no_rope_layer_to_preserve_qwen3_isomorphism():
    mcfg_nope = {**TINY_MCFG, "no_rope_layer": 4}
    with pytest.raises(conv.ConversionError, match="Qwen3ForCausalLM isomorphism"):
        conv.make_hf_config(mcfg_nope)
