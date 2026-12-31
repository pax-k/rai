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


def _join(value) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(_join(v) for v in value)
    if isinstance(value, dict):
        return " ".join(_join(v) for v in value.values())
    return "" if value is None else str(value)


def _component_texts(value) -> list[str]:
    """Flatten a field value into individual non-empty component strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_component_texts(item))
        return out
    if isinstance(value, dict):
        out = []
        for v in value.values():
            out.extend(_component_texts(v))
        return out
    s = str(value).strip()
    return [s] if s else []


def _yield_record_items(rec: dict, text_keys: list[str], *, independent: bool) -> Iterator[str]:
    if not independent:
        if t := " ".join(_join(rec.get(k)) for k in text_keys).strip():
            yield t
        return
    components: list[str] = []
    for k in text_keys:
        parts = _component_texts(rec.get(k))
        for p in parts:
            yield p
            components.append(p)
    if len(components) > 1:
        combined = " ".join(components).strip()
        if combined:
            yield combined


def iter_items(
    patterns: list[str],
    text_keys: list[str] | None = None,
    *,
    independent: bool = False,
) -> Iterator[str]:
    """Yield strings for evaluation items, for decontamination.

    With `text_keys` (e.g. question, choices, answer):
    - When `independent=False` (default), each .jsonl record or .parquet row gives
      those fields joined by spaces (lists are flattened).
    - When `independent=True`, each non-empty component (and flattened list element)
      is yielded independently followed by the joined text when >1 component exists,
      so short questions/choices/answers are indexed without cross-field dilution.
    Without `text_keys`, this is `iter_texts`. A .txt file gives one item per blank-line block.
    """
    if not text_keys:
        yield from iter_texts(patterns)
        return
    for path in expand(patterns):
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq

            for row in pq.read_table(path, columns=text_keys).to_pylist():
                yield from _yield_record_items(row, text_keys, independent=independent)
        elif path.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        yield from _yield_record_items(rec, text_keys, independent=independent)
        else:
            yield from iter_texts([path])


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
