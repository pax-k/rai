"""Evaluate Romanian diacritic accuracy on generated continuations (roadmap E8, ADR 0003).

    uv run python eval/diacritics.py --model artifacts/models/exp4-keep --out outputs/eval/exp4-keep/ro_diacritics
    uv run python eval/diacritics.py --predictions preds.jsonl --out outputs/eval/mock/ro_diacritics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly under `train/.venv/bin/python`, where `rai` is not installed.
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rai.eval_diacritics import load_diacritic_prompts, score_paired_ascii_probe
from rai.manifest import file_sha256, rel_path, run_record, write_manifest
from rai.restore import build_restorer, restore_safe

DEFAULT_PROMPTS = Path(__file__).resolve().parent / "tasks" / "ro_diacritics" / "prompts.jsonl"


def _generate_hf(model_id: str, prompts: list[str], max_new_tokens: int) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    outputs: list[str] = []
    for prompt in prompts:
        inputs = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        new_tokens = gen[0][inputs["input_ids"].shape[1] :]
        outputs.append(tok.decode(new_tokens, skip_special_tokens=True))
    return outputs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="HF model path or repo ID")
    ap.add_argument("--predictions", type=Path, help="Pre-generated JSONL with id, output_diacritics, output_ascii")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--restorer", default="identity", help="D5 restorer reference when prompt lacks reference_continuation")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if bool(args.model) == bool(args.predictions):
        sys.exit("error: specify exactly one of --model or --predictions")

    prompts = load_diacritic_prompts(args.prompts)
    missing_ref = any(p.reference_continuation is None for p in prompts)
    if missing_ref and args.restorer == "identity":
        sys.exit(
            "error: --restorer identity cannot be used when any prompt lacks reference_continuation "
            "(would produce trivially 0.0 DER); pass a real D5 restorer or provide reference_continuation"
        )

    if args.predictions:
        pred_map = {
            row["id"]: row
            for line in args.predictions.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for row in [json.loads(line)]
        }
        dia_out = [pred_map[p.id]["output_diacritics"] for p in prompts]
        asc_out = [pred_map[p.id]["output_ascii"] for p in prompts]
    else:
        dia_out = _generate_hf(args.model, [p.prompt_diacritics for p in prompts], args.max_new_tokens)
        asc_out = _generate_hf(args.model, [p.prompt_ascii for p in prompts], args.max_new_tokens)

    restorer = build_restorer(args.restorer)
    refs_dia = [
        p.reference_continuation if p.reference_continuation is not None else restore_safe(restorer, out)[0].text
        for p, out in zip(prompts, dia_out, strict=True)
    ]
    refs_asc = [
        p.reference_continuation if p.reference_continuation is not None else restore_safe(restorer, out)[0].text
        for p, out in zip(prompts, asc_out, strict=True)
    ]
    report = score_paired_ascii_probe(dia_out, asc_out, refs_dia, ascii_references=refs_asc)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (args.out / "samples.jsonl").open("w", encoding="utf-8") as f:
        for p, d, a, r_dia, r_asc in zip(prompts, dia_out, asc_out, refs_dia, refs_asc, strict=True):
            f.write(
                json.dumps(
                    {
                        "id": p.id,
                        "domain": p.domain,
                        "output_diacritics": d,
                        "output_ascii": a,
                        "reference": r_dia,
                        "reference_ascii": r_asc,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    write_manifest(
        args.out / "manifest.json",
        {
            "model": args.model,
            "predictions": rel_path(args.predictions) if args.predictions else None,
            "prompts": {"path": rel_path(args.prompts), "sha256": file_sha256(args.prompts)},
            "restorer": args.restorer,
            "n_prompts": len(prompts),
            "run": run_record(argv=None if argv is None else [sys.argv[0], *argv]),
        },
    )
    print(f"wrote {args.out / 'scores.json'} (DER dia={report['diacritics_prompt']['der']:.4f}, ascii={report['ascii_prompt']['der']:.4f})")


if __name__ == "__main__":
    main()
