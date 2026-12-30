"""CLI: ingest external datasets or third-party synthetic generator outputs into canonical JSONL.

Works with local JSONL/Parquet/JSON files or `hf://` datasets from any generator (sdg_hub,
curator, DataDesigner, distilabel, synthetic-data-kit, CuratorKIT, etc.).

Usage:
    uv run python posttrain/ingest.py --method sft --format qa --source my_gen \
        --licence apache-2.0 --input raw.jsonl --out outputs/posttrain/ingested.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai.manifest import run_record, write_manifest
from rai.posttrain.ingest import SUPPORTED_FORMATS, ingest_to_jsonl
from rai.posttrain.schema import VALID_METHODS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest an external dataset or generator output to canonical JSONL.")
    ap.add_argument("--method", required=True, choices=sorted(VALID_METHODS))
    ap.add_argument("--format", default="canonical", choices=sorted(SUPPORTED_FORMATS))
    ap.add_argument("--source", required=True, help="Logical source name recorded in every record")
    ap.add_argument("--licence", required=True, help="Declared licence identifier (e.g. apache-2.0)")
    ap.add_argument("--input", required=True, help="Input file, glob pattern, or hf://<repo_id>")
    ap.add_argument("--out", required=True, help="Output canonical JSONL path")
    ap.add_argument("--split", default=None, help="Optional HF dataset split")
    ap.add_argument("--dataset-config", default=None, help="Optional HF dataset config name")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument(
        "--column-map",
        default=None,
        help='Optional JSON mapping of target->source columns (e.g. \'{"question":"q","answer":"a"}\')',
    )
    ap.add_argument("--strict", action="store_true", help="Fail immediately on the first invalid row")
    args = ap.parse_args(argv)

    col_map = json.loads(args.column_map) if args.column_map else {}
    src_cfg = {
        "name": args.source,
        "path": args.input,
        "format": args.format,
        "licence": args.licence,
        "split": args.split,
        "dataset_config": args.dataset_config,
        "max_rows": args.max_rows,
        "column_map": col_map,
    }

    stats = ingest_to_jsonl(src_cfg, args.out, method=args.method, on_error="raise" if args.strict else "skip")
    out_path = Path(args.out)
    write_manifest(
        out_path.with_suffix(".manifest.json"),
        {"stage": "posttrain_ingest", "method": args.method, "source_config": src_cfg, "stats": stats, "run": run_record()},
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
