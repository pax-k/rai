"""Score bits per byte (BPB) across held-out domains (ADR 0002, ADR 0003; E2).

    train/.venv/bin/python eval/bpb.py --model artifacts/models/exp2/150m-bpe-64k-ro70-s0 --out outputs/eval/150m-bpe-64k-ro70-s0/ro_bpb
    uv run --extra eval python eval/bpb.py --model HuggingFaceTB/SmolLM3-3B --out outputs/eval/HuggingFaceTB__SmolLM3-3B/ro_bpb --limit 50

Scores the 7 required held-out domains (`web`, `wiki`, `legal`, `books`, `en`, `code`, `maths`)
plus the whitespace-collapsed `legal_ws_collapsed` sensitivity check using strided sliding windows
(no `[EOS]` prefix), and writes `scores.json` and `manifest.json` under `--out`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

# Allow running directly under `train/.venv/bin/python`, where `rai` is not installed.
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rai.bpb import DECISION_DOMAINS, REPORTED_DOMAINS, collapse_whitespace, score_domains
from rai.manifest import file_sha256, files_record, rel_path, run_record, upstream_record, write_manifest
from rai.tokenizer_sample import HeldoutError, heldout_texts, iter_docs

CANDIDATE_RE = re.compile(r"(bpe-\d+k-ro\d+)")


def domain_paths(public_dir: Path, private_dir: Path, other_dir: Path) -> dict[str, Path]:
    return {
        "web": private_dir / "web.jsonl",
        "wiki": public_dir / "wiki.jsonl",
        "legal": public_dir / "legal.jsonl",
        "books": public_dir / "books.jsonl",
        "en": private_dir / "en.jsonl",
        "code": other_dir / "code" / "heldout.jsonl",
        "maths": other_dir / "maths" / "heldout.jsonl",
    }


def _apply_limit(docs: list[tuple[str, str]], limit: float | None) -> list[tuple[str, str]]:
    if limit is None:
        return docs
    if 0.0 < limit < 1.0:
        if not docs:
            return []
        return docs[: max(1, int(len(docs) * limit))]
    return docs[: int(limit)]


def load_domains(paths: dict[str, Path], limit: float | None = None) -> dict[str, list[tuple[str, str]]]:
    """Load all 7 required domains plus `legal_ws_collapsed`; raise FileNotFoundError if any is missing."""
    missing = [f"{name} ({path})" for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required held-out domain file(s): " + ", ".join(missing))
    loaded: dict[str, list[tuple[str, str]]] = {}
    for name, path in paths.items():
        docs = [(d.id, d.text) for d in iter_docs([str(path)])]
        loaded[name] = _apply_limit(docs, limit)
    loaded["legal_ws_collapsed"] = [(doc_id, collapse_whitespace(text)) for doc_id, text in loaded["legal"]]
    return loaded


def _infer_candidate(model_spec: str) -> str:
    p = Path(model_spec)
    if p.is_dir():
        mpath = p / "manifest.json"
        if mpath.is_file():
            try:
                m = json.loads(mpath.read_text(encoding="utf-8"))
                for key in ("candidate", "tokenizer_name", "tokenizer_dir"):
                    val = m.get(key)
                    if isinstance(val, str) and val.strip():
                        return Path(val.strip()).name
            except (OSError, json.JSONDecodeError):
                pass
        match = CANDIDATE_RE.search(p.name)
        return match.group(1) if match else p.name
    return model_spec


def _model_revision(model_spec: str, timeout: float = 10.0) -> dict:
    p = Path(model_spec)
    if p.is_dir():
        files: list[Path] = []
        cfg = p / "config.json"
        if cfg.is_file():
            files.append(cfg)
        files.extend(sorted(p.glob("*.safetensors")))
        return {"path": rel_path(p), "files": files_record(files)}
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_spec, timeout=timeout)
        return {"sha": info.sha, "error": None}
    except Exception as e:  # noqa: BLE001
        return {"sha": None, "error": f"{type(e).__name__}: {e}"[:300]}


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(requested: str, require_cuda: bool = False) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif _mps_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(requested)
    if require_cuda and dev.type != "cuda":
        raise RuntimeError("CUDA requested (--require-cuda) but no CUDA device is available")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {requested!r} but CUDA is not available")
    if dev.type == "mps" and not _mps_available():
        raise RuntimeError(f"requested device {requested!r} but MPS is not available")
    return dev


def load_model_and_tokenizer(model_spec: str, device: torch.device) -> tuple[object, object, dict]:
    """Load HF causal LM and raw-safe tokenizer for either a local directory or a Hub model ID."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = Path(model_spec)
    is_local = p.is_dir()
    tokenizer_sha256: str | None = None
    if is_local and (p / "tokenizer.json").is_file():
        tok_path = p / "tokenizer.json"
        tok: object = Tokenizer.from_file(str(tok_path))
        tokenizer_sha256 = file_sha256(tok_path)
        vocab_size = int(tok.get_vocab_size())
    else:
        tok = AutoTokenizer.from_pretrained(model_spec)
        vocab_size = len(tok)

    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_spec, dtype=dtype)
    model.to(device)
    model.eval()
    meta = {
        "is_local": is_local,
        "vocab_size": vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "dtype": str(dtype).replace("torch.", ""),
        "model_manifest": upstream_record(p / "manifest.json") if is_local else None,
        "model_revision": _model_revision(model_spec),
    }
    return model, tok, meta


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_bpb(
    model_spec: str,
    out_dir: Path,
    *,
    public_dir: Path = Path("eval/tokenizer"),
    private_dir: Path = Path("artifacts/heldout"),
    other_dir: Path = Path("corpora/other_150m"),
    window: int = 4096,
    stride: int = 2048,
    limit: float | None = None,
    device_str: str = "auto",
    require_cuda: bool = False,
    argv: list[str] | None = None,
) -> dict:
    paths = domain_paths(public_dir, private_dir, other_dir)
    domains = load_domains(paths, limit=limit)
    device = resolve_device(device_str, require_cuda=require_cuda)
    model, tok, meta = load_model_and_tokenizer(model_spec, device)
    scored = score_domains(model, tok, domains, window=window, stride=stride)

    candidate = _infer_candidate(model_spec)
    for_report = limit is None
    scores_doc = {
        "model": model_spec,
        "candidate": candidate,
        "vocab_size": meta["vocab_size"],
        "window": window,
        "stride": stride,
        "limit": limit,
        "for_report": for_report,
        "decision_domains": list(DECISION_DOMAINS),
        "reported_domains": list(REPORTED_DOMAINS),
        "domains": scored,
    }
    scores_path = out_dir / "scores.json"
    _write_json_atomic(scores_path, scores_doc)

    try:
        _, heldout_rec = heldout_texts([public_dir, private_dir])
    except HeldoutError:
        heldout_rec = None

    manifest = {
        "stage": "eval_bpb",
        "model": model_spec,
        "candidate": candidate,
        "vocab_size": meta["vocab_size"],
        "tokenizer_sha256": meta["tokenizer_sha256"],
        "model_manifest": meta["model_manifest"],
        "model_revision": meta["model_revision"],
        "window": window,
        "stride": stride,
        "device": str(device),
        "dtype": meta["dtype"],
        "limit": limit,
        "for_report": for_report,
        "heldout": heldout_rec,
        "domain_files": files_record(paths.values()),
        "scores_sha256": file_sha256(scores_path),
        "run": run_record(seed=None, argv=argv),
    }
    write_manifest(out_dir / "manifest.json", manifest)
    return scores_doc


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local HF model directory or HuggingFace Hub model ID")
    ap.add_argument("--out", type=Path, required=True, help="output directory for scores.json and manifest.json")
    ap.add_argument("--limit", type=float, default=None, help="max docs per domain (int >= 1 or fraction in (0, 1))")
    ap.add_argument("--max-docs", type=int, default=None, help="alias for integer --limit")
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--stride", type=int, default=2048)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, mps")
    ap.add_argument("--require-cuda", action="store_true", help="exit 2 if CUDA is unavailable")
    ap.add_argument("--public-dir", type=Path, default=Path("eval/tokenizer"))
    ap.add_argument("--private-dir", type=Path, default=Path("artifacts/heldout"))
    ap.add_argument("--other-dir", type=Path, default=Path("corpora/other_150m"))
    args = ap.parse_args(argv)

    if args.limit is not None and args.max_docs is not None:
        ap.error("pass either --limit or --max-docs, not both")
    limit = float(args.max_docs) if args.max_docs is not None else args.limit
    if limit is not None and limit <= 0:
        ap.error("--limit / --max-docs must be positive")

    try:
        scores = run_bpb(
            args.model,
            args.out,
            public_dir=args.public_dir,
            private_dir=args.private_dir,
            other_dir=args.other_dir,
            window=args.window,
            stride=args.stride,
            limit=limit,
            device_str=args.device,
            require_cuda=args.require_cuda,
            argv=None if argv is None else [sys.argv[0], *argv],
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)

    summary = "  ".join(f"{d}={v['bpb']:.4f}" for d, v in scores["domains"].items())
    print(f"{scores['candidate']}: {summary}")


if __name__ == "__main__":
    main()
