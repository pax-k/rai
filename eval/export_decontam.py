"""Export Romanian evaluation items for pipeline decontamination (roadmap E7, ADR 0003).

Emits separate `question`, `solution`, `answer`, and `text` fields so Decontaminator checks
each component independently as well as diacritic-folded copies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai.manifest import file_sha256, rel_path, run_record, write_manifest
from rai.text import normalize


def extract_decontam_records(src: Path, task_name: str) -> list[dict]:
    records: list[dict] = []
    for lineno, line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        rec_id = str(row.get("id", f"{task_name}:{lineno}"))
        question = normalize(str(row.get("question") or row.get("good") or row.get("prompt_diacritics") or ""))
        solution = normalize(str(row.get("solution") or row.get("bad") or ""))
        answer = normalize(str(row.get("answer") or row.get("reference_continuation") or ""))
        raw_choices = row.get("choices")
        choices = [normalize(str(c)) for c in raw_choices if str(c).strip()] if isinstance(raw_choices, list) else []
        choices_text = " ".join(choices)
        combined = " ".join(part for part in (question, solution, answer, choices_text) if part).strip()
        if not combined:
            continue
        records.append(
            {
                "id": rec_id,
                "task": task_name,
                "question": question,
                "solution": solution,
                "answer": answer,
                "choices": choices,
                "text": combined,
            }
        )
    return records


def export_decontam(sources: dict[str, Path], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    counts: dict[str, int] = {}
    for task_name, src in sorted(sources.items()):
        recs = extract_decontam_records(src, task_name)
        dest = out_dir / f"{task_name}.jsonl"
        dest.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + ("\n" if recs else ""),
            encoding="utf-8",
        )
        written[dest.name] = file_sha256(dest)
        counts[task_name] = len(recs)
    manifest_path = out_dir / "manifest.json"
    write_manifest(
        manifest_path,
        {
            "tasks": counts,
            "files": written,
            "sources": {k: rel_path(v) for k, v in sorted(sources.items())},
            "run": run_record(),
        },
    )
    return manifest_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", action="append", required=True, help="NAME=PATH (repeatable)")
    ap.add_argument("--out", type=Path, default=Path("eval/decontam"))
    args = ap.parse_args(argv)
    sources: dict[str, Path] = {}
    for spec in args.task:
        name, _, path_str = spec.partition("=")
        if not name or not path_str:
            raise SystemExit(f"error: expected NAME=PATH, got {spec!r}")
        sources[name] = Path(path_str)
    mf = export_decontam(sources, args.out)
    print(f"wrote {mf}")


if __name__ == "__main__":
    main()
