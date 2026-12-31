"""Convert a nanotron Qwen2 (+ QK-norm) checkpoint to a Transformers Qwen3ForCausalLM (roadmap M4, spec 003).

Self-contained so it runs cleanly in either `train/.venv` (recommended on CUDA 12.x GPU hosts) or the
repo `.venv` (CPU / CUDA 13+):

    train/.venv/bin/python tools/convert_nanotron_model.py \
        --checkpoint outputs/runs/exp2/<run>/checkpoints/<step> \
        --config outputs/runs/exp2/<run>/config.yaml \
        --out artifacts/models/exp2/<run> [--check-parity]

- Parses BOTH sharded (`model_<leaf>_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`) and unsharded
  (`model_<leaf>.safetensors`, used for `input_layernorm`, `post_attention_layernorm`,
  `final_layer_norm`, `q_norm`, `k_norm`) nanotron checkpoint files; rejects `tp > 1` or `pp > 1`.
- Maps every nanotron parameter into Hugging Face `Qwen3ForCausalLM` (splitting `qkv_proj` into
  `[q, k, v]` and `gate_up_proj` into `[gate, up]`, handling tied `lm_head`, raising on any unmapped
  or missing key), saves `bfloat16` safetensors, copies tokenizer files, and writes `out/manifest.json`.
- `--check-parity` compares forward-pass logits between nanotron and the converted HF model on a
  fixed deterministic probe batch (`max_abs_diff < 0.75` and `mean_abs_diff < 4e-2` in bf16;
  `< 1e-3` in fp32), records the parity report in `out/manifest.json`, and exits 1 on failure.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)

_SHARDED_RE = re.compile(
    r"^model_(?P<leaf>.+?)_pp-rank-(?P<pp_r>\d+)-of-(?P<pp_n>\d+)"
    r"_tp-rank-(?P<tp_r>\d+)-of-(?P<tp_n>\d+)"
    r"(?:_exp-rank-(?P<exp_r>\d+)-of-(?P<exp_n>\d+))?\.safetensors$"
)
_UNSHARDED_RE = re.compile(r"^model_(?P<leaf>.+)\.safetensors$")


class ConversionError(ValueError):
    """Raised when a nanotron checkpoint cannot be safely or completely converted."""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_path(path: Path, root: Path = REPO_ROOT) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _manifest_helpers():
    """Import `rai.manifest` helpers when available, else use self-contained equivalents."""
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path and (REPO_ROOT / "src" / "rai" / "manifest.py").is_file():
        sys.path.insert(0, src_dir)
    try:
        from rai.manifest import config_record, file_sha256, rel_path, run_record, upstream_record, write_manifest

        return config_record, file_sha256, rel_path, run_record, upstream_record, write_manifest
    except ImportError:
        pass

    def _config_record(path: Path) -> dict:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        resolved = yaml.safe_load(text) if p.suffix in (".yaml", ".yml") else json.loads(text)
        return {"path": _rel_path(p), "sha256": _file_sha256(p), "resolved": resolved}

    def _upstream_record(path: Path) -> dict:
        p = Path(path)
        if not p.is_file():
            return {"path": _rel_path(p), "missing": True}
        return {"path": _rel_path(p), "sha256": _file_sha256(p)}

    def _run_record(*, config: dict | None = None, seed: int | None = None, argv: list[str] | None = None) -> dict:
        return {
            "schema": 1,
            "created_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
            "argv": list(sys.argv if argv is None else argv),
            "environment": {"python": platform.python_version(), "platform": platform.platform()},
            "config": config,
            "seed": seed,
        }

    def _write_manifest(path: Path, manifest: dict) -> dict:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = dict(manifest)
        if p.is_file():
            data["previous"] = _file_sha256(p)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return data

    return _config_record, _file_sha256, _rel_path, _run_record, _upstream_record, _write_manifest


def _parse_param_filename(filename: str) -> str:
    """Extract parameter leaf name from a nanotron checkpoint safetensors filename.

    Supports both sharded (`model_<leaf>_pp-rank-0-of-1_tp-rank-0-of-1.safetensors`) and unsharded
    (`model_<leaf>.safetensors`) files. Rejects multi-rank TP/PP/EP shards (`size > 1`).
    """
    m = _SHARDED_RE.match(filename)
    if m:
        pp_r, pp_n = int(m.group("pp_r")), int(m.group("pp_n"))
        tp_r, tp_n = int(m.group("tp_r")), int(m.group("tp_n"))
        exp_r = int(m.group("exp_r")) if m.group("exp_r") is not None else 0
        exp_n = int(m.group("exp_n")) if m.group("exp_n") is not None else 1
        if tp_n > 1 or pp_n > 1 or exp_n > 1:
            raise ConversionError(
                f"sharded checkpoints with tp={tp_n}, pp={pp_n}, exp={exp_n} are not supported "
                f"(only tp=1, pp=1): {filename}"
            )
        if tp_r != 0 or pp_r != 0 or exp_r != 0:
            raise ConversionError(f"unexpected non-zero shard rank in {filename}")
        return m.group("leaf")

    if "pp-rank-" in filename or "tp-rank-" in filename or "exp-rank-" in filename:
        raise ConversionError(f"malformed sharded checkpoint filename: {filename}")

    m = _UNSHARDED_RE.match(filename)
    if m:
        return m.group("leaf")

    raise ConversionError(f"unrecognized nanotron parameter filename: {filename}")


def load_nanotron_state(ckpt: Path) -> dict:
    """Load all tensors under `<ckpt>/model/**/*.safetensors` into a dotted parameter-name dict."""
    from safetensors.torch import safe_open

    ckpt = Path(ckpt)
    model_root = ckpt / "model"
    if not model_root.is_dir():
        raise ConversionError(f"checkpoint model directory not found: {model_root}")

    sf_files = sorted(model_root.rglob("*.safetensors"))
    if not sf_files:
        raise ConversionError(f"no .safetensors files found under {model_root}")

    state = {}
    for sf in sf_files:
        rel_parts = sf.relative_to(model_root).parent.parts
        leaf = _parse_param_filename(sf.name)
        key = ".".join((*rel_parts, leaf)) if rel_parts else leaf
        if key in state:
            raise ConversionError(f"duplicate nanotron parameter key {key!r} (from {sf})")
        with safe_open(sf, framework="pt", device="cpu") as f:
            tensor_keys = list(f.keys())
            if "data" in tensor_keys:
                tensor = f.get_tensor("data")
            elif len(tensor_keys) == 1:
                tensor = f.get_tensor(tensor_keys[0])
            else:
                raise ConversionError(f"expected tensor key 'data' (or single key) in {sf}, found {tensor_keys}")
        state[key] = tensor
    return state


def _check_shape(name: str, tensor, expected: tuple[int, ...]) -> None:
    if tuple(tensor.shape) != expected:
        raise ConversionError(f"parameter {name!r} has shape {tuple(tensor.shape)}, expected {expected}")


def to_hf(state: dict, mcfg: dict) -> dict:
    """Map nanotron Qwen2 (+ QK-norm) parameter dict to Hugging Face `Qwen3ForCausalLM` state dict."""
    import torch

    n_layers = int(mcfg["num_hidden_layers"])
    hidden_size = int(mcfg["hidden_size"])
    n_heads = int(mcfg["num_attention_heads"])
    n_kv_heads = int(mcfg.get("num_key_value_heads") or n_heads)
    intermediate = int(mcfg["intermediate_size"])
    vocab_size = int(mcfg["vocab_size"])
    head_dim = int(mcfg.get("head_dim") or (hidden_size // n_heads))
    tie_word_embeddings = bool(mcfg.get("tie_word_embeddings", True))

    q_size = n_heads * head_dim
    kv_size = n_kv_heads * head_dim

    hf: dict = {}
    consumed: set[str] = set()
    missing: list[str] = []

    def take(key: str, expected_shape: tuple[int, ...]):
        if key not in state:
            missing.append(key)
            return None
        consumed.add(key)
        t = state[key]
        _check_shape(key, t, expected_shape)
        return t

    embed_key = "model.token_position_embeddings.pp_block.token_embedding.weight"
    embed = take(embed_key, (vocab_size, hidden_size))
    if embed is not None:
        hf["model.embed_tokens.weight"] = embed

    final_norm = take("model.final_layer_norm.pp_block.weight", (hidden_size,))
    if final_norm is not None:
        hf["model.norm.weight"] = final_norm

    lm_head_key = "model.lm_head.pp_block.weight"
    if lm_head_key in state:
        lm_head = take(lm_head_key, (vocab_size, hidden_size))
        if tie_word_embeddings:
            if embed is not None and not torch.equal(lm_head, embed):
                raise ConversionError(
                    "tie_word_embeddings=True but model.lm_head.pp_block.weight differs from token_embedding.weight"
                )
            if embed is not None:
                hf["lm_head.weight"] = embed
        else:
            hf["lm_head.weight"] = lm_head
    else:
        if tie_word_embeddings:
            if embed is not None:
                hf["lm_head.weight"] = embed
        else:
            missing.append(lm_head_key)

    for i in range(n_layers):
        npfx = f"model.decoder.{i}.pp_block."
        hpfx = f"model.layers.{i}."

        in_norm = take(npfx + "input_layernorm.weight", (hidden_size,))
        if in_norm is not None:
            hf[hpfx + "input_layernorm.weight"] = in_norm

        post_norm = take(npfx + "post_attention_layernorm.weight", (hidden_size,))
        if post_norm is not None:
            hf[hpfx + "post_attention_layernorm.weight"] = post_norm

        qkv = take(npfx + "attn.qkv_proj.weight", (q_size + 2 * kv_size, hidden_size))
        if qkv is not None:
            q, k, v = torch.split(qkv, [q_size, kv_size, kv_size], dim=0)
            hf[hpfx + "self_attn.q_proj.weight"] = q.contiguous()
            hf[hpfx + "self_attn.k_proj.weight"] = k.contiguous()
            hf[hpfx + "self_attn.v_proj.weight"] = v.contiguous()

        o_proj = take(npfx + "attn.o_proj.weight", (hidden_size, q_size))
        if o_proj is not None:
            hf[hpfx + "self_attn.o_proj.weight"] = o_proj

        q_norm = take(npfx + "attn.q_norm.weight", (head_dim,))
        if q_norm is not None:
            hf[hpfx + "self_attn.q_norm.weight"] = q_norm

        k_norm = take(npfx + "attn.k_norm.weight", (head_dim,))
        if k_norm is not None:
            hf[hpfx + "self_attn.k_norm.weight"] = k_norm

        gate_up = take(npfx + "mlp.gate_up_proj.weight", (2 * intermediate, hidden_size))
        if gate_up is not None:
            gate, up = torch.split(gate_up, [intermediate, intermediate], dim=0)
            hf[hpfx + "mlp.gate_proj.weight"] = gate.contiguous()
            hf[hpfx + "mlp.up_proj.weight"] = up.contiguous()

        down_proj = take(npfx + "mlp.down_proj.weight", (hidden_size, intermediate))
        if down_proj is not None:
            hf[hpfx + "mlp.down_proj.weight"] = down_proj

    extra = sorted(set(state) - consumed)
    if extra:
        raise ConversionError(
            f"unmapped nanotron parameters: {extra[:10]}{' ...' if len(extra) > 10 else ''} ({len(extra)} total)"
        )
    if missing:
        raise ConversionError(
            f"missing nanotron parameters: {missing[:10]}{' ...' if len(missing) > 10 else ''} ({len(missing)} total)"
        )
    return hf


def make_hf_config(mcfg: dict):
    """Build a non-deprecated `transformers.Qwen3Config` from a nanotron `model_config` dict."""
    from transformers import Qwen3Config

    if mcfg.get("no_rope_layer") is not None:
        raise ConversionError(
            f"no_rope_layer={mcfg['no_rope_layer']!r} breaks Qwen3ForCausalLM isomorphism "
            "(NoPE layers require SmolLM3ForCausalLM conversion; see ADR 0005 / docs/architecture-benchmark.md)"
        )
    hidden_size = int(mcfg["hidden_size"])
    n_heads = int(mcfg["num_attention_heads"])
    head_dim = int(mcfg.get("head_dim") or (hidden_size // n_heads))
    return Qwen3Config(
        vocab_size=int(mcfg["vocab_size"]),
        hidden_size=hidden_size,
        intermediate_size=int(mcfg["intermediate_size"]),
        num_hidden_layers=int(mcfg["num_hidden_layers"]),
        num_attention_heads=n_heads,
        num_key_value_heads=int(mcfg.get("num_key_value_heads") or n_heads),
        head_dim=head_dim,
        rms_norm_eps=float(mcfg.get("rms_norm_eps", 1e-6)),
        rope_parameters={"rope_type": "default", "rope_theta": float(mcfg.get("rope_theta", 500_000.0))},
        max_position_embeddings=int(mcfg.get("max_position_embeddings", 4096)),
        tie_word_embeddings=bool(mcfg.get("tie_word_embeddings", True)),
        attention_bias=bool(mcfg.get("attention_bias", False)),
        hidden_act=str(mcfg.get("hidden_act", "silu")),
        bos_token_id=int(mcfg.get("bos_token_id", 0)),
        eos_token_id=int(mcfg.get("eos_token_id", 1)),
        dtype="bfloat16",
        architectures=["Qwen3ForCausalLM"],
    )


def build_hf_model(state: dict, mcfg: dict, dtype=None):
    """Instantiate `Qwen3ForCausalLM`, load mapped nanotron weights in `dtype`, and tie weights.

    Casts parameter tensors rather than calling `model.to(dtype)` so non-persistent `float32`
    buffers such as `rotary_emb.inv_freq` keep full fp32 precision (matching `from_pretrained`).
    """
    import torch
    from transformers import Qwen3ForCausalLM

    target_dtype = torch.bfloat16 if dtype is None else dtype
    hf_cfg = make_hf_config(mcfg)
    hf_state = to_hf(state, mcfg)
    cast_state = {k: v.to(target_dtype) for k, v in hf_state.items() if k != "lm_head.weight"}
    if bool(mcfg.get("tie_word_embeddings", True)):
        cast_state["lm_head.weight"] = cast_state["model.embed_tokens.weight"]
    else:
        cast_state["lm_head.weight"] = hf_state["lm_head.weight"].to(target_dtype)

    model = Qwen3ForCausalLM(hf_cfg)
    model.load_state_dict(cast_state, strict=True, assign=True)
    model.tie_weights()
    model.eval()
    return model


def make_probe_batch(vocab_size: int, batch_size: int = 2, seq_len: int = 32, seed: int = 0):
    """Deterministic probe token batch avoiding BOS/EOS (0/1) so all positions belong to one doc."""
    import torch

    g = torch.Generator().manual_seed(seed)
    low = 2 if vocab_size > 2 else 0
    return torch.randint(low, vocab_size, (batch_size, seq_len), generator=g, dtype=torch.long)


def compute_parity_metrics(
    nanotron_logits,
    hf_logits,
    *,
    dtype: str = "bfloat16",
    tolerance: float | None = None,
) -> dict:
    """Compare nanotron and HF forward-pass logits and return a structured parity report."""
    import torch

    if tuple(nanotron_logits.shape) != tuple(hf_logits.shape):
        raise ConversionError(
            f"logit shape mismatch: nanotron={tuple(nanotron_logits.shape)} vs hf={tuple(hf_logits.shape)}"
        )
    # In bfloat16 (7 mantissa bits), 1 ULP for |logit| in [16, 32) is 0.125, so comparing
    # 12-layer FlashAttention-2 + TritonRMSNorm (nanotron) vs SDPA + PyTorch RMSNorm (HF) over
    # 6-8M logits legitimately sees 2-5 ULPs max_abs_diff (~0.25-0.60) while mean_abs_diff stays ~0.02.
    tol = tolerance if tolerance is not None else (0.75 if dtype == "bfloat16" else 1e-3)
    mean_tol = (tolerance if tolerance is not None else 4e-2) if dtype == "bfloat16" else tol
    a = nanotron_logits.detach().cpu().float()
    b = hf_logits.detach().cpu().float()
    all_finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    diff = (a - b).abs()
    max_abs_diff = float(diff.max().item()) if all_finite else float("inf")
    mean_abs_diff = float(diff.mean().item()) if all_finite else float("inf")
    return {
        "passed": bool(all_finite and max_abs_diff < tol and mean_abs_diff < mean_tol),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "tolerance": float(tol),
        "mean_tolerance": float(mean_tol),
        "dtype": dtype,
        "all_finite": all_finite,
        "probe_shape": list(hf_logits.shape[:2]),
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def nanotron_forward_logits(checkpoint: Path, config_path: Path, probe_ids, *, dtype_name: str = "bfloat16"):
    """Load `checkpoint` in nanotron (1-GPU, tp=pp=dp=1) and return logits `(B, S, V)` on CPU."""
    import torch
    from nanotron.config import ParallelismArgs, get_config_from_file
    from nanotron.models import build_model
    from nanotron.models.qwen import Qwen2ForTraining
    from nanotron.parallel import ParallelContext
    from nanotron.parallel.parameters import sanity_check
    from nanotron.parallel.pipeline_parallel.engine import OneForwardOneBackwardPipelineEngine
    from nanotron.parallel.tensor_parallel.enum import TensorParallelLinearMode
    from nanotron.random import RandomStates, get_current_random_state, get_synced_random_state, set_random_seed
    from nanotron.serialize import load_weights
    from nanotron.trainer import mark_tied_parameters

    if not torch.cuda.is_available():
        raise ConversionError("nanotron forward pass requires CUDA")

    torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float32
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_find_free_port()))

    cfg = get_config_from_file(str(config_path))
    model_config = cfg.model.model_config
    parallel_config = ParallelismArgs(
        dp=1,
        pp=1,
        tp=1,
        pp_engine=OneForwardOneBackwardPipelineEngine(),
        tp_mode=TensorParallelLinearMode.ALL_REDUCE,
        tp_linear_async_communication=False,
    )
    parallel_context = ParallelContext(
        data_parallel_size=1,
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
    )
    try:
        set_random_seed(0)
        random_states = RandomStates(
            {"tp_synced": get_synced_random_state(random_state=get_current_random_state(), pg=parallel_context.tp_pg)}
        )
        model = build_model(
            model_builder=lambda: Qwen2ForTraining(
                config=model_config,
                parallel_context=parallel_context,
                parallel_config=parallel_config,
                random_states=random_states,
            ),
            dtype=torch_dtype,
            parallel_context=parallel_context,
        )
        mark_tied_parameters(model=model, parallel_context=parallel_context, parallel_config=parallel_config)
        sanity_check(root_module=model)
        load_weights(model=model, parallel_context=parallel_context, root_folder=Path(checkpoint))
        model.eval()

        bsz, seq_len = probe_ids.shape
        device = torch.device("cuda")
        ids_cuda = probe_ids.to(device=device, dtype=torch.long)
        pos_cuda = (
            torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len).contiguous()
        )
        with torch.no_grad():
            sharded_logits = model.model(input_ids=ids_cuda, position_ids=pos_cuda)
        return sharded_logits.view(bsz, seq_len, -1).detach().cpu()
    finally:
        parallel_context.destroy()


def _nanotron_logits_via_subprocess(
    nanotron_python: Path,
    checkpoint: Path,
    config_path: Path,
    probe_ids,
    *,
    dtype_name: str = "bfloat16",
):
    import torch

    with tempfile.TemporaryDirectory(prefix="rai_parity_") as td:
        probe_in = Path(td) / "probe_ids.pt"
        probe_out = Path(td) / "logits.pt"
        torch.save(probe_ids, probe_in)
        cmd = [
            str(nanotron_python),
            str(Path(__file__).resolve()),
            "--_probe-nanotron",
            "--checkpoint",
            str(checkpoint),
            "--config",
            str(config_path),
            "--probe-in",
            str(probe_in),
            "--probe-out",
            str(probe_out),
            "--dtype",
            dtype_name,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise ConversionError(
                f"nanotron parity subprocess failed (exit {res.returncode}):\n{res.stderr.strip() or res.stdout.strip()}"
            )
        return torch.load(probe_out, map_location="cpu", weights_only=True)


def check_parity(
    checkpoint: Path,
    config_path: Path,
    hf_model,
    *,
    batch_size: int = 2,
    seq_len: int = 32,
    dtype_name: str = "bfloat16",
    tolerance: float | None = None,
    nanotron_python: Path | None = None,
) -> dict:
    """Compare nanotron and converted HF logits on a fixed deterministic probe batch."""
    import importlib.util

    import torch

    probe_ids = make_probe_batch(
        hf_model.config.vocab_size,
        batch_size=batch_size,
        seq_len=min(seq_len, int(hf_model.config.max_position_embeddings)),
    )

    if nanotron_python is not None:
        nt_logits = _nanotron_logits_via_subprocess(
            nanotron_python, checkpoint, config_path, probe_ids, dtype_name=dtype_name
        )
    elif importlib.util.find_spec("nanotron") is not None:
        nt_logits = nanotron_forward_logits(checkpoint, config_path, probe_ids, dtype_name=dtype_name)
    else:
        default_py = REPO_ROOT / "train" / ".venv" / "bin" / "python"
        if default_py.is_file():
            nt_logits = _nanotron_logits_via_subprocess(
                default_py, checkpoint, config_path, probe_ids, dtype_name=dtype_name
            )
        else:
            raise ConversionError(
                "nanotron is not importable and train/.venv/bin/python was not found; "
                "run with train/.venv/bin/python or pass --nanotron-python"
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Move only device (not dtype) so rotary_emb.inv_freq stays fp32 as in from_pretrained.
    hf_model = hf_model.to(device=device)
    hf_model.eval()
    with torch.no_grad():
        hf_logits = hf_model(input_ids=probe_ids.to(device)).logits.detach().cpu()

    return compute_parity_metrics(nt_logits, hf_logits, dtype=dtype_name, tolerance=tolerance)


def _resolve_tokenizer_dir(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return p
    if not p.is_absolute() and (REPO_ROOT / p).exists():
        return REPO_ROOT / p
    return p


def _copy_tokenizer_files(tokenizer_dir: Path | None, out_dir: Path, sha256_fn) -> dict[str, str]:
    copied: dict[str, str] = {}
    if tokenizer_dir is None or not tokenizer_dir.is_dir():
        return copied
    for name in TOKENIZER_FILES:
        src = tokenizer_dir / name
        if src.is_file():
            dst = out_dir / name
            shutil.copy2(src, dst)
            copied[name] = sha256_fn(dst)
    return copied


def convert_checkpoint(
    checkpoint: Path,
    config_path: Path,
    out_dir: Path,
    *,
    check_parity_flag: bool = False,
    nanotron_python: Path | None = None,
    tolerance: float | None = None,
    argv: list[str] | None = None,
) -> tuple[dict, bool]:
    """Convert `checkpoint` to HF `Qwen3ForCausalLM` at `out_dir` and write `out_dir/manifest.json`.

    Returns `(manifest, parity_ok)`.
    """
    import torch

    config_record, file_sha256, rel_path, run_record, upstream_record, write_manifest = _manifest_helpers()

    checkpoint = Path(checkpoint)
    config_path = Path(config_path)
    out_dir = Path(out_dir)

    if not config_path.is_file():
        raise ConversionError(f"config file not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mcfg = cfg["model"]["model_config"]

    state = load_nanotron_state(checkpoint)
    model = build_hf_model(state, mcfg, dtype=torch.bfloat16)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)

    raw_tok = (cfg.get("tokenizer") or {}).get("tokenizer_name_or_path")
    tokenizer_dir = _resolve_tokenizer_dir(raw_tok)
    tok_files = _copy_tokenizer_files(tokenizer_dir, out_dir, file_sha256)

    parity: dict | None = None
    parity_ok = True
    if check_parity_flag:
        parity = check_parity(
            checkpoint,
            config_path,
            model,
            dtype_name="bfloat16",
            tolerance=tolerance,
            nanotron_python=nanotron_python,
        )
        parity_ok = bool(parity["passed"])

    ckpt_model_root = checkpoint / "model"
    ckpt_files = {
        p.relative_to(ckpt_model_root).as_posix(): file_sha256(p)
        for p in sorted(ckpt_model_root.rglob("*.safetensors"))
    }
    output_files = {
        p.name: file_sha256(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and (p.name == "config.json" or p.suffix == ".safetensors")
    }

    cfg_rec = config_record(config_path)
    manifest = {
        "run": run_record(config=cfg_rec, seed=(cfg.get("general") or {}).get("seed"), argv=argv),
        "checkpoint": rel_path(checkpoint),
        "checkpoint_files": ckpt_files,
        "upstream": upstream_record(config_path.parent / "manifest.json"),
        "tokenizer_dir": rel_path(tokenizer_dir) if tokenizer_dir is not None else None,
        "tokenizer_files": tok_files,
        "output_files": output_files,
        "dtype": "bfloat16",
        "parameters": sum(p.numel() for p in model.parameters()),
        "parity": parity,
    }
    write_manifest(out_dir / "manifest.json", manifest)
    return manifest, parity_ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="nanotron checkpoint step directory")
    ap.add_argument("--config", type=Path, required=True, help="nanotron run config.yaml")
    ap.add_argument("--out", type=Path, default=None, help="output Hugging Face model directory")
    ap.add_argument("--check-parity", action="store_true", help="verify forward-pass logit parity against nanotron")
    ap.add_argument(
        "--nanotron-python",
        type=Path,
        default=None,
        help="optional Python interpreter with nanotron installed (for --check-parity)",
    )
    ap.add_argument("--tolerance", type=float, default=None, help="override max abs logit diff tolerance")
    # Internal subprocess hook for running nanotron forward pass in train/.venv.
    ap.add_argument("--_probe-nanotron", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--probe-in", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--probe-out", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dtype", type=str, default="bfloat16", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args._probe_nanotron:
        import torch

        if args.probe_in is None or args.probe_out is None:
            print("error: --_probe-nanotron requires --probe-in and --probe-out", file=sys.stderr)
            return 1
        probe_ids = torch.load(args.probe_in, map_location="cpu", weights_only=True)
        logits = nanotron_forward_logits(args.checkpoint, args.config, probe_ids, dtype_name=args.dtype)
        torch.save(logits, args.probe_out)
        return 0

    if args.out is None:
        print("error: --out is required", file=sys.stderr)
        return 1

    try:
        manifest, parity_ok = convert_checkpoint(
            args.checkpoint,
            args.config,
            args.out,
            check_parity_flag=args.check_parity,
            nanotron_python=args.nanotron_python,
            tolerance=args.tolerance,
            argv=argv,
        )
    except (ConversionError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.check_parity and manifest["parity"] is not None:
        p = manifest["parity"]
        print(
            f"parity ({p['dtype']}): max_abs_diff={p['max_abs_diff']:.3e}, "
            f"mean_abs_diff={p['mean_abs_diff']:.3e}, tol={p['tolerance']:.3e}, "
            f"mean_tol={p['mean_tolerance']:.3e}, all_finite={p['all_finite']}, passed={p['passed']}"
        )
        if not parity_ok:
            print(
                f"error: logit parity check failed "
                f"(max_abs_diff={p['max_abs_diff']:.3e} vs tol={p['tolerance']:.3e}, "
                f"mean_abs_diff={p['mean_abs_diff']:.3e} vs mean_tol={p['mean_tolerance']:.3e}, "
                f"all_finite={p['all_finite']})",
                file=sys.stderr,
            )
            return 1

    print(f"wrote {args.out} ({manifest['parameters']:,} params, {manifest['dtype']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
