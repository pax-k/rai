"""Read document text from pipeline outputs and plain files."""

from __future__ import annotations

import glob
import gzip
import json
from collections.abc import Iterator
from pathlib import Path


def expand(patterns: list[str]) -> list[str]:
    files: list[str] = []
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        if not hits and Path(p).is_file():
            hits = [p]
        files.extend(hits)
    if not files:
        raise FileNotFoundError(f"no files match {patterns}")
    return files


def iter_texts(patterns: list[str], text_key: str = "text") -> Iterator[str]:
    """Yield document texts from .parquet, .jsonl(.gz) or .txt files.

    A .txt file counts as one document per blank-line-separated block.
    """
    for path in expand(patterns):
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(columns=[text_key], batch_size=1024):
                for t in batch.column(0).to_pylist():
                    if t:
                        yield t
        elif path.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line).get(text_key)
                        if t:
                            yield t
        else:
            with open(path, encoding="utf-8") as f:
                for block in f.read().split("\n\n"):
                    if block.strip():
                        yield block
