"""Produce configured release artifacts, SHA-256 checksums, and manifest.json (public-release Phase 3)."""

from __future__ import annotations

import argparse
import shutil
from dataclasses import asdict
from pathlib import Path

from rai.export.builders import build_target, resolve_source_model
from rai.export.config import load_export_config
from rai.manifest import file_sha256, run_record, write_manifest


def run_export(
    config_path: Path,
    *,
    out_override: Path | None = None,
    dry_run: bool = False,
    revision: str | None = None,
) -> Path:
    cfg = load_export_config(config_path)
    out_dir = out_override or Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    file_sizes: dict[str, int] = {}

    def record_file(path: Path) -> None:
        rel = path.relative_to(out_dir).as_posix()
        files[rel] = file_sha256(path)
        file_sizes[rel] = path.stat().st_size

    tpl = Path(cfg.chat_template)
    if tpl.is_file():
        dst = out_dir / "chat_template.jinja"
        shutil.copy2(tpl, dst)
        record_file(dst)

    tok_src = Path(cfg.tokenizer)
    tok_file = tok_src / "tokenizer.json" if tok_src.is_dir() else tok_src
    if tok_file.is_file():
        dst = out_dir / "tokenizer.json"
        shutil.copy2(tok_file, dst)
        record_file(dst)

    source_dir: Path | None = None
    if not dry_run:
        source_dir = resolve_source_model(cfg.source_model, revision=revision)

    target_records = []
    for target in cfg.targets:
        if not target.enabled:
            continue
        tdir = out_dir / target.name
        tdir.mkdir(parents=True, exist_ok=True)
        if dry_run:
            marker = tdir / "TARGET.txt"
            marker.write_text(
                f"format={target.format}\nquantization={target.quantization}\ndry_run={dry_run}\n",
                encoding="utf-8",
            )
            record_file(marker)
        else:
            assert source_dir is not None
            emitted = build_target(cfg, target, tdir, source_dir=source_dir)
            for fp in emitted:
                record_file(fp)
        target_records.append(asdict(target))

    manifest_path = out_dir / "manifest.json"
    write_manifest(
        manifest_path,
        {
            "name": cfg.name,
            "source_model": cfg.source_model,
            "revision": revision,
            "targets": target_records,
            "files": files,
            "file_sizes_bytes": file_sizes,
            "dry_run": dry_run,
            "run": run_record(),
        },
    )
    return out_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--revision", type=str, default=None, help="Pinned HF Hub commit SHA for remote source_model")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out = run_export(args.config, out_override=args.out, dry_run=args.dry_run, revision=args.revision)
    print(f"exported artifacts to {out}")


if __name__ == "__main__":
    main()
