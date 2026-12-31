"""Fetch English, code and maths text for the tokenizer sample and the training mix.

Streams each dataset with shuffled files, keeps --chars characters for training plus
--heldout-chars for scoring, and writes <out>/<name>/{train.parquet,heldout.jsonl,manifest.json}.
Training text is written in batches, so a fetch of billions of characters fits in memory.

    uv run python data/fetch_other.py --ro-chars 96.6e6
    uv run python data/fetch_other.py --chars en_edu=4.6e9 code=2.05e9 maths=1.03e9 --out corpora/other_150m

--ro-chars sizes the others from the tokenizer_sample shares in the mix config,
so the result is the 47.5% Romanian mix. Or pass --chars name=N explicitly.

Code comes from Stack-Edu with file contents, as Common Pile publishes it
(common-pile/stackv2_edu_filtered: openly licensed repositories only, a licence per
file). Its JSON holds documents too large for pyarrow's parser, so the files are read
line by line. The tokenizer candidates of spec 001 used codeparrot-clean (permissive
Python files) as a stand-in; their manifests record it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rai.manifest import hub_dataset_revision, run_record
from rai.mix import load_mix

PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
STACK_EDU = "common-pile/stackv2_edu_filtered"
MAX_DOC_CHARS = 1_000_000  # longer code files are data or generated; skipped and counted
BATCH_DOCS = 20_000


def stack_edu_keep(row: dict) -> bool:
    m = row.get("metadata") or {}
    return m.get("license_type") == "permissive" and not m.get("is_generated") and not m.get("is_vendor")


# Mix-config source name -> what to stream.
SPECS = {
    "en_edu": {"dataset": "HuggingFaceFW/fineweb-edu", "options": {"name": "sample-10BT"},
               "text_key": "text", "licence": "ODC-By 1.0"},
    "code": {"dataset": STACK_EDU, "reader": "jsonl_gz", "options": {},
             "text_key": "text", "licence": "per file, openly licensed repositories only (metadata.license; "
             "Blue Oak Council list), license_type permissive",
             "keep": stack_edu_keep},
    "maths": {"dataset": "HuggingFaceTB/finemath", "options": {"name": "finemath-4plus"},
              "text_key": "text", "licence": "ODC-By 1.0"},
}


def iter_jsonl_gz(dataset: str, revision: str | None, seed: int, per_file_chars: int) -> Iterator[dict]:
    """Rows of every *.json.gz file of a Hub dataset, files in a seeded order, at most
    per_file_chars characters of text from each, so every file (one language each in
    Stack-Edu) contributes in proportion. Each yielded row carries `_source_file` for
    stratified held-out splitting."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    root = f"datasets/{dataset}" + (f"@{revision}" if revision else "")
    files = sorted(f for f in fs.ls(root, detail=False) if f.endswith(".json.gz"))
    random.Random(seed).shuffle(files)
    for path in files:
        taken = 0
        with fs.open(path, "rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as g:
            for line in g:
                row = json.loads(line)
                row["_source_file"] = path
                yield row
                taken += len(row.get("text") or "")
                if taken >= per_file_chars:
                    break


def rows_for(spec: dict, seed: int, chars: int, heldout_chars: int, revision: str | None) -> tuple[Iterator[dict], int]:
    """Return `(row_iterator, n_stratified_files)` (`n_stratified_files > 1` for multi-file jsonl_gz)."""
    if spec.get("reader") == "jsonl_gz":
        from huggingface_hub import HfFileSystem

        root = f"datasets/{spec['dataset']}" + (f"@{revision}" if revision else "")
        n_files = sum(f.endswith(".json.gz") for f in HfFileSystem().ls(root, detail=False))
        per_file = int((chars + heldout_chars) / max(n_files, 1) * 1.1) + 1
        return iter_jsonl_gz(spec["dataset"], revision, seed, per_file), max(n_files, 1)
    from datasets import load_dataset

    ds = load_dataset(spec["dataset"], split="train", streaming=True, revision=revision, **spec["options"])
    return iter(ds.shuffle(seed=seed, buffer_size=10_000)), 1


def partition_rows(
    rows: Iterator[dict],
    *,
    text_key: str,
    chars: int,
    heldout_chars: int,
    keep=lambda r: True,
    n_files: int = 1,
) -> tuple[list[str], Iterator[str], Counter]:
    """Split rows into `(heldout_texts, train_texts, skipped)` stratifying held-out chars across `_source_file`."""
    held: list[str] = []
    train: list[str] = []
    skipped: Counter = Counter()
    n_held = 0
    n_train = 0
    per_file_held = ((heldout_chars + n_files - 1) // n_files) if (n_files > 1 and heldout_chars > 0) else heldout_chars
    file_held: Counter = Counter()
    for row in rows:
        text = row.get(text_key)
        if not text:
            skipped["empty"] += 1
            continue
        if not keep(row):
            skipped["licence_or_generated"] += 1
            continue
        if len(text) > MAX_DOC_CHARS:
            skipped["over_max_chars"] += 1
            continue
        src_file = row.get("_source_file")
        want_held = n_held < heldout_chars and (
            src_file is None or n_files <= 1 or file_held[src_file] < per_file_held
        )
        if want_held:
            held.append(text)
            n_held += len(text)
            if src_file is not None:
                file_held[src_file] += len(text)
        elif n_train < chars:
            train.append(text)
            n_train += len(text)
        elif n_held >= heldout_chars:
            break
    return held, iter(train), skipped


def fetch(name: str, chars: int, heldout_chars: int, out: Path, seed: int) -> dict:
    spec = SPECS[name]
    rev = hub_dataset_revision(spec["dataset"])
    keep = spec.get("keep", lambda r: True)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    held, batch, n_held, n_train, n_docs = [], [], 0, 0, 0
    skipped = Counter()
    writer = None
    schema = pa.schema([("text", pa.string())])
    row_iter, n_files = rows_for(spec, seed, chars, heldout_chars, rev["revision"])
    per_file_held = ((heldout_chars + n_files - 1) // n_files) if (n_files > 1 and heldout_chars > 0) else heldout_chars
    file_held: Counter = Counter()
    try:
        writer = pq.ParquetWriter(d / "train.parquet.tmp", schema)
        for row in row_iter:
            text = row.get(spec["text_key"])
            if not text:
                skipped["empty"] += 1
                continue
            if not keep(row):
                skipped["licence_or_generated"] += 1
                continue
            if len(text) > MAX_DOC_CHARS:
                skipped["over_max_chars"] += 1
                continue
            src_file = row.get("_source_file")
            want_held = n_held < heldout_chars and (
                src_file is None or n_files <= 1 or file_held[src_file] < per_file_held
            )
            if want_held:
                held.append(text)
                n_held += len(text)
                if src_file is not None:
                    file_held[src_file] += len(text)
            elif n_train < chars:
                batch.append(text)
                n_train += len(text)
                n_docs += 1
                if len(batch) >= BATCH_DOCS:
                    writer.write_table(pa.table({"text": batch}, schema=schema))
                    batch = []
            elif n_held >= heldout_chars:
                break
        if batch:
            writer.write_table(pa.table({"text": batch}, schema=schema))
    finally:
        if writer is not None:
            writer.close()
    (d / "train.parquet.tmp").replace(d / "train.parquet")
    with open(d / "heldout.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in held)
    manifest = {"source": name, "dataset": spec["dataset"], "options": spec["options"],
                "licence": spec["licence"], "seed": seed,
                "train_docs": n_docs, "train_chars": n_train,
                "heldout_docs": len(held), "heldout_chars": n_held,
                "skipped": dict(skipped),
                "dataset_revision": rev,
                "run": run_record(seed=seed)}  # spec 002
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", default="configs/mix/prototype.yaml")
    ap.add_argument("--ro-chars", type=float, help="Romanian training chars; sizes the rest by the mix shares")
    ap.add_argument("--chars", nargs="*", default=[], help="explicit sizes, e.g. code=3e7")
    ap.add_argument("--heldout-chars", type=float, default=1e6)
    ap.add_argument("--out", type=Path, default=Path("corpora/other"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sizes = {k: float(v) for k, v in (c.split("=") for c in args.chars)}
    if args.ro_chars:
        shares = load_mix(args.mix)["tokenizer_sample"]["shares"]
        ro = sum(v for k, v in shares.items() if k.startswith("ro_"))
        total = args.ro_chars / ro
        for name in SPECS:
            sizes.setdefault(name, total * shares[name])
    if not sizes:
        raise SystemExit("pass --ro-chars or --chars")

    for name, chars in sizes.items():
        m = fetch(name, int(chars), int(args.heldout_chars), args.out, args.seed)
        print(f"{name}: {m['train_docs']:,} docs, {m['train_chars'] / 1e6:.1f}M chars "
              f"(+{m['heldout_chars'] / 1e6:.1f}M held out) from {m['dataset']}; skipped {m['skipped']}")


if __name__ == "__main__":
    main()
