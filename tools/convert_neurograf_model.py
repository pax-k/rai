"""Convert a Neurograf v1 base checkpoint (nanochat model_*.pt) to a Transformers NanoChatForCausalLM.

The April gate's reference is Neurograf 560M and 1.5B scored in our harness (ADR 0006, condition 1), but
their Hub repos hold only nanochat files (model_<step>.pt, meta_<step>.json, tokenizer.pkl), which
lm-evaluation-harness cannot load. This script writes a local Hugging Face model directory that it can.

- Loading: torch.load(weights_only=True), PyTorch's restricted unpickler (tensors and plain containers
  only, no arbitrary code). The globals the checkpoint's pickle names are listed first with pickletools,
  which only parses, and the file is refused if any falls outside a small allowlist.
- Weights: nanochat v1 names map one to one onto Transformers' NanoChat (embedding, q/k/v/o, fc1/fc2,
  lm_head; norms carry no weights). Any other key (value embeddings, residual or x0 lambdas, smear or
  backout gates of later nanochat versions) is an error, because NanoChatForCausalLM would ignore it.
  Shapes are checked against the meta file's model_config.
- Weights are saved in fp32 (nanochat stores the embedding in bf16, the rest in fp32).
- Config: from meta_<step>.json; RoPE theta 10,000, logit softcap 15 (the base cards' "Tanh softcap
  (15)"; the 6B-Instruct config.json says null, so --verify measures both), untied embeddings.
- Tokenizer: Neurograf's 80k tokenizer.json (artifacts/references/neurograf-80k, from
  tokenizer/neurograf_to_json.py) with a post-processor that prepends <|bos|>, as nanochat does to
  every document in training, so lm-evaluation-harness adds it by default.
- --verify runs an independent pure-PyTorch nanochat v1 forward pass on the same weights and compares
  its logits with the converted model's, then reports bits per byte on the given texts with and
  without the softcap and with and without <|bos|>. The manifest records all of it.

    uv run --extra eval python tools/convert_neurograf_model.py \
        --pt artifacts/models/neurograf-560m/source/model_250000.pt \
        --meta artifacts/models/neurograf-560m/source/meta_250000.json \
        --repo Neurograf/Neurograf-560M-Base --revision b699360ed1b58d18d14b6308db53223477860c24 \
        --out artifacts/models/neurograf-560m \
        --verify eval/tokenizer/wiki.jsonl --max-docs 200

Exit 1 if the checkpoint is refused, a key or shape does not match, or --verify finds the two forward
passes disagree.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import pickletools
import platform
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = Path("artifacts/references/neurograf-80k/tokenizer.json")
BOS = "<|bos|>"
ROPE_THETA = 10000.0
SOFTCAP = 15.0

# Globals a plain state-dict checkpoint needs. torch.load(weights_only=True) enforces its own list; this
# one is narrower and is checked before torch sees the file.
ALLOWED_GLOBALS = frozenset({
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    *(("torch", s) for s in ("FloatStorage", "BFloat16Storage", "HalfStorage", "DoubleStorage",
                             "LongStorage", "IntStorage", "BoolStorage")),
    *(("torch", d) for d in ("float32", "bfloat16", "float16")),
})


class Refused(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _manifest_helpers():
    """Import `rai.manifest` helpers when available, else use self-contained atomic equivalents."""
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path and (REPO_ROOT / "src" / "rai" / "manifest.py").is_file():
        sys.path.insert(0, src_dir)
    try:
        from rai.manifest import run_record, write_manifest

        return run_record, write_manifest
    except ImportError:
        pass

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
            data["previous"] = sha256(p)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return data

    return _run_record, _write_manifest


def pickle_globals(pt: Path) -> set[tuple[str, str]]:
    """The (module, name) pairs the checkpoint's data.pkl refers to, read without unpickling."""
    with zipfile.ZipFile(pt) as z:
        names = [n for n in z.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(names) != 1:
            raise Refused(f"expected one data.pkl in {pt}, found {names}")
        data = z.read(names[0])
    found, strings = set(), []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            strings.append(arg)
        elif op.name == "GLOBAL":
            mod, name = arg.split(" ", 1)
            found.add((mod, name))
        elif op.name == "STACK_GLOBAL":
            if len(strings) < 2:
                raise Refused("STACK_GLOBAL without two preceding strings")
            found.add((strings[-2], strings[-1]))
        elif op.name in ("INST", "OBJ", "NEWOBJ_EX", "EXT1", "EXT2", "EXT4"):
            # REDUCE stays: it is how tensors are rebuilt, and it can only call an allowed global.
            raise Refused(f"opcode {op.name} is not allowed")
    return found


def check_globals(pt: Path) -> list[str]:
    found = pickle_globals(pt)
    bad = sorted(f"{m}.{n}" for m, n in found if (m, n) not in ALLOWED_GLOBALS)
    if bad:
        raise Refused(f"{pt} names globals outside the allowlist: {bad}")
    return sorted(f"{m}.{n}" for m, n in found)


def map_keys(state: dict, n_layer: int) -> dict:
    """nanochat v1 names -> Transformers NanoChatForCausalLM names; any unknown key is an error."""
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    fixed = {"transformer.wte.weight": "model.embed_tokens.weight", "lm_head.weight": "lm_head.weight"}
    per_layer = {"attn.c_q.weight": "self_attn.q_proj.weight", "attn.c_k.weight": "self_attn.k_proj.weight",
                 "attn.c_v.weight": "self_attn.v_proj.weight", "attn.c_proj.weight": "self_attn.o_proj.weight",
                 "mlp.c_fc.weight": "mlp.fc1.weight", "mlp.c_proj.weight": "mlp.fc2.weight"}
    out, unknown = {}, []
    for k, v in state.items():
        if k in fixed:
            out[fixed[k]] = v
            continue
        parts = k.split(".", 3)
        if len(parts) == 4 and parts[:2] == ["transformer", "h"] and parts[2].isdigit() and parts[3] in per_layer:
            i = int(parts[2])
            if i >= n_layer:
                unknown.append(k)
                continue
            out[f"model.layers.{i}.{per_layer[parts[3]]}"] = v
        else:
            unknown.append(k)
    if unknown:
        raise Refused(f"keys NanoChatForCausalLM has no place for: {sorted(unknown)[:10]}"
                      f"{' ...' if len(unknown) > 10 else ''} ({len(unknown)} in all)")
    expected = set(fixed.values()) | {f"model.layers.{i}.{v}" for i in range(n_layer) for v in per_layer.values()}
    missing = sorted(expected - set(out))
    if missing:
        raise Refused(f"checkpoint lacks {missing[:10]} ({len(missing)} in all)")
    return out


def check_shapes(weights: dict, mc: dict) -> None:
    d, v, L = mc["n_embd"], mc["vocab_size"], mc["n_layer"]
    hd = d // mc["n_head"]
    kv = mc["n_kv_head"] * hd
    want = {"model.embed_tokens.weight": (v, d), "lm_head.weight": (v, d)}
    for i in range(L):
        p = f"model.layers.{i}."
        want |= {p + "self_attn.q_proj.weight": (d, d), p + "self_attn.k_proj.weight": (kv, d),
                 p + "self_attn.v_proj.weight": (kv, d), p + "self_attn.o_proj.weight": (d, d),
                 p + "mlp.fc1.weight": (4 * d, d), p + "mlp.fc2.weight": (d, 4 * d)}
    bad = [f"{k}: {tuple(weights[k].shape)} != {s}" for k, s in want.items() if tuple(weights[k].shape) != s]
    if bad:
        raise Refused("shapes do not match meta model_config: " + "; ".join(bad[:5]))


def make_config(mc: dict, bos_id: int, softcap: float | None):
    from transformers import NanoChatConfig

    return NanoChatConfig(
        vocab_size=mc["vocab_size"], hidden_size=mc["n_embd"], intermediate_size=4 * mc["n_embd"],
        num_hidden_layers=mc["n_layer"], num_attention_heads=mc["n_head"], num_key_value_heads=mc["n_kv_head"],
        max_position_embeddings=mc["sequence_len"], hidden_act="relu2", rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA}, final_logit_softcapping=softcap,
        tie_word_embeddings=False, bos_token_id=bos_id, eos_token_id=bos_id, pad_token_id=bos_id,
        architectures=["NanoChatForCausalLM"],
    )


def tokenizer_with_bos(tokenizer_json: Path):
    """Neurograf's tokenizer with a post-processor that prepends <|bos|> (single sequences only)."""
    from tokenizers import Tokenizer, processors

    tok = Tokenizer.from_file(str(tokenizer_json))
    bos_id = tok.token_to_id(BOS)
    if bos_id is None:
        raise Refused(f"{tokenizer_json} has no {BOS}")
    tok.post_processor = processors.TemplateProcessing(single=f"{BOS} $A", pair=f"{BOS} $A $B",
                                                       special_tokens=[(BOS, bos_id)])
    return tok, bos_id


# --- independent reference: nanochat v1 forward pass in plain PyTorch -----------------------------

def reference_logits(state: dict, mc: dict, ids, softcap: float | None):
    """nanochat v1 GPT.forward on nanochat-named weights, written from its definition, not from Transformers."""
    import torch
    import torch.nn.functional as F

    def norm(x):
        return F.rms_norm(x, (x.size(-1),), eps=1e-6)

    w = {k.removeprefix("_orig_mod."): t.float() for k, t in state.items()}
    d, H, Hkv, L = mc["n_embd"], mc["n_head"], mc["n_kv_head"], mc["n_layer"]
    hd = d // H
    T = ids.shape[1]
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    freqs = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    cos, sin = freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]

    def rope(x):  # (B, T, H, D); nanochat: y1 = x1 cos + x2 sin, y2 = -x1 sin + x2 cos
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], dim=-1)

    x = norm(w["transformer.wte.weight"][ids])
    for i in range(L):
        p = f"transformer.h.{i}."
        h = norm(x)
        B = h.shape[0]
        q = (h @ w[p + "attn.c_q.weight"].T).view(B, T, H, hd)
        k = (h @ w[p + "attn.c_k.weight"].T).view(B, T, Hkv, hd)
        v = (h @ w[p + "attn.c_v.weight"].T).view(B, T, Hkv, hd)
        q, k = norm(rope(q)), norm(rope(k))
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=Hkv != H)
        x = x + y.transpose(1, 2).reshape(B, T, d) @ w[p + "attn.c_proj.weight"].T
        h = F.relu(norm(x) @ w[p + "mlp.c_fc.weight"].T).square()
        x = x + h @ w[p + "mlp.c_proj.weight"].T
    logits = norm(x) @ w["lm_head.weight"].T
    return softcap * torch.tanh(logits / softcap) if softcap else logits


def bits_per_byte(model, tok, texts: list[str], bos: bool, max_len: int) -> float:
    """Sum of next-token losses in bits over the UTF-8 bytes they predict (first token excluded without BOS)."""
    import torch
    import torch.nn.functional as F

    nll, nbytes = 0.0, 0
    for text in texts:
        enc = tok.encode(text, add_special_tokens=bos)
        ids = enc.ids[:max_len]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids])
        with torch.no_grad():
            logits = model(x).logits.float()[0, :-1]
        nll += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        targets = ids[1:]
        # Decode the full target slice once per document so multi-byte UTF-8 sequences
        # (e.g. Romanian diacritics split across BPE byte tokens) are not inflated into
        # per-token U+FFFD replacement characters.
        nbytes += len(tok.decode(targets, skip_special_tokens=False).encode("utf-8"))
    if nbytes == 0:
        raise ValueError("no target bytes to score")
    return nll / math.log(2) / nbytes


def verify(state, model, mc, tok, texts, softcap):
    """Logit agreement with the reference, and bits per byte under the four settings."""
    import torch

    probe = [t for t in texts if len(t) > 200][:4] or texts[:4]
    worst = 0.0
    for text in probe:
        ids = torch.tensor([tok.encode(text, add_special_tokens=True).ids[:256]])
        with torch.no_grad():
            ours = model(ids).logits.float()
            ref = reference_logits(state, mc, ids, softcap)
        worst = max(worst, (ours - ref).abs().max().item())
    out = {"reference_max_abs_logit_diff": worst, "probe_docs": len(probe), "bpb": {}}
    for cap in (softcap, None):
        model.config.final_logit_softcapping = cap
        for bos in (True, False):
            key = f"softcap={cap}, bos={bos}"
            out["bpb"][key] = round(bits_per_byte(model, tok, texts, bos, mc["sequence_len"]), 5)
    model.config.final_logit_softcapping = softcap
    return out


def read_texts(paths: list[Path], max_docs: int) -> list[str]:
    texts = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                texts.append(json.loads(line)["text"])
                if len(texts) >= max_docs:
                    return texts
    return texts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", required=True, help="Hub repo the checkpoint came from, recorded in the manifest")
    ap.add_argument("--revision", required=True, help="Hub commit the checkpoint came from")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--softcap", type=float, default=SOFTCAP, help="0 for none")
    ap.add_argument("--verify", type=Path, nargs="*", default=[])
    ap.add_argument("--max-docs", type=int, default=200)
    ap.add_argument("--tolerance", type=float, default=1e-3, help="max abs logit difference allowed")
    args = ap.parse_args(argv)
    softcap = args.softcap or None

    import torch
    from transformers import NanoChatForCausalLM, PreTrainedTokenizerFast

    try:
        meta = json.loads(args.meta.read_text())
        mc = meta["model_config"]
        globals_seen = check_globals(args.pt)
        state = torch.load(args.pt, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(state, dict):
            raise Refused(f"{args.pt} does not hold a state dict")
        weights = map_keys(state, mc["n_layer"])
        check_shapes(weights, mc)
        tok, bos_id = tokenizer_with_bos(args.tokenizer)
        if tok.get_vocab_size() != mc["vocab_size"]:
            raise Refused(f"tokenizer has {tok.get_vocab_size()} tokens, model {mc['vocab_size']}")
    except Refused as e:
        sys.exit(f"error: {e}")

    config = make_config(mc, bos_id, softcap)
    dtypes = sorted({str(t.dtype) for t in weights.values()})
    model = NanoChatForCausalLM(config)
    # nanochat keeps the embedding in bf16 and the matrices in fp32; fp32 throughout is lossless.
    model.load_state_dict({k: t.float().contiguous() for k, t in weights.items()}, strict=True, assign=True)
    model.eval()

    report = None
    if args.verify:
        texts = read_texts(args.verify, args.max_docs)
        report = verify(state, model, mc, tok, texts, softcap)
        report["files"] = [str(p) for p in args.verify]
        report["docs"] = len(texts)
        print(json.dumps(report, indent=2))
        if report["reference_max_abs_logit_diff"] > args.tolerance:
            sys.exit(f"error: converted logits differ from the reference by "
                     f"{report['reference_max_abs_logit_diff']:.2e} > {args.tolerance}")

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=BOS, eos_token=BOS, pad_token=BOS,
                                     model_max_length=mc["sequence_len"], clean_up_tokenization_spaces=False)
    hf_tok.save_pretrained(args.out)
    run_record, write_manifest = _manifest_helpers()
    manifest = {
        "run": run_record(argv=argv),
        "role": "April-gate reference (ADR 0006, condition 1); not one of our models",
        "source": {"repo": args.repo, "revision": args.revision, "file": args.pt.name, "sha256": sha256(args.pt),
                   "meta": args.meta.name, "meta_sha256": sha256(args.meta), "step": meta.get("step"),
                   "val_bpb": meta.get("val_bpb"), "model_config": mc},
        "loading": {"pickle_globals": globals_seen, "torch_load": "weights_only=True"},
        "checkpoint_dtypes": dtypes,
        "parameters": sum(t.numel() for t in weights.values()),
        "config": {"rope_theta": ROPE_THETA, "final_logit_softcapping": softcap, "bos_token": BOS,
                   "bos_prepended_by_tokenizer": True},
        "tokenizer": {"source": str(args.tokenizer), "sha256": sha256(args.tokenizer)},
        "verification": report,
        "converter": "tools/convert_neurograf_model.py",
    }
    write_manifest(args.out / "manifest.json", manifest)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
