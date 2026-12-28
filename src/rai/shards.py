"""Tokenize a document stream into raw nanotron/datatrove token shards (roadmap M2, spec 003).

`write_shards` reads `stream-*.parquet` in filename order, encodes each document's text with
`encode_raw_batch` (literal special-token strings stay ordinary text), appends `EOS` (ID 1), and
streams packed little-endian token IDs (`<u2` for vocab_size <= 65536, else `<u4`) to `out/tokens.ds`.

Does NOT write `tokens.ds.index`: nanotron's `DatatroveFileDataset` scans `tokens.ds` directly using
`positions_from_eos_token_id` and avoids the O(N^2) backward-seek stall triggered by an `.index` file.
"""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rai.manifest import file_sha256, rel_path, run_record, upstream_record, write_manifest
from rai.tokenization import EOS, encode_raw_batch

ENCODE_BATCH = 1000
UINT16_MAX_VOCAB = 65536


class ShardError(ValueError):
    pass


def write_shards(stream_dir: Path, tokenizer_dir: Path, out: Path, max_docs: int | None = None) -> dict:
    """Write `out/tokens.ds` and `out/manifest.json` from `stream_dir` using `tokenizer_dir`.

    Writes atomically to `out.tmp/` and renames to `out`, cleaning up `out.tmp/` on any error.
    """
    stream_dir = Path(stream_dir)
    tokenizer_dir = Path(tokenizer_dir)
    out = Path(out)

    if max_docs is not None and max_docs < 1:
        raise ShardError(f"max_docs must be positive, got {max_docs}")
    stream_files = sorted(stream_dir.glob("stream-*.parquet"))
    if not stream_files:
        raise ShardError(f"no stream-*.parquet files in {stream_dir}")
    tok_path = tokenizer_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise ShardError(f"tokenizer.json not found in {tokenizer_dir}")

    tok = Tokenizer.from_file(str(tok_path))
    eos_id = tok.token_to_id(EOS)
    if eos_id != 1:
        raise ShardError(f"expected EOS ({EOS!r}) token ID 1, got {eos_id}")
    vocab_size = tok.get_vocab_size()
    dtype = np.dtype("<u2") if vocab_size <= UINT16_MAX_VOCAB else np.dtype("<u4")
    token_size_in_bytes = dtype.itemsize

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    try:
        ds_path = tmp / "tokens.ds"
        total_docs = 0
        total_tokens = 0
        with open(ds_path, "wb") as f:
            for sf in stream_files:
                if max_docs is not None and total_docs >= max_docs:
                    break
                pf = pq.ParquetFile(sf)
                for batch in pf.iter_batches(columns=["text"], batch_size=ENCODE_BATCH):
                    texts = batch.column(0).to_pylist()
                    if max_docs is not None:
                        remaining = max_docs - total_docs
                        if remaining <= 0:
                            break
                        if len(texts) > remaining:
                            texts = texts[:remaining]
                    if not texts:
                        continue
                    encoded = encode_raw_batch(tok, texts)
                    for ids in encoded:
                        ids.append(eos_id)
                    batch_tokens = sum(len(ids) for ids in encoded)
                    arr = np.fromiter(
                        itertools.chain.from_iterable(encoded),
                        dtype=dtype,
                        count=batch_tokens,
                    )
                    f.write(arr.tobytes())
                    total_docs += len(texts)
                    total_tokens += batch_tokens

        manifest = {
            "tokenizer_dir": rel_path(tokenizer_dir),
            "tokenizer_sha256": file_sha256(tok_path),
            "vocab_size": vocab_size,
            "token_size_in_bytes": token_size_in_bytes,
            "eos_token_id": eos_id,
            "tokens": total_tokens,
            "docs": total_docs,
            "max_docs": max_docs,
            "files": {"tokens.ds": file_sha256(ds_path)},
            "stream": upstream_record(stream_dir / "manifest.json"),
            "run": run_record(),
        }
        write_manifest(tmp / "manifest.json", manifest)
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
