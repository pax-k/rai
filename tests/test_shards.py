"""Tests for tokenized shard writer (roadmap M2, spec 003)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, pre_tokenizers, trainers

from rai.io import iter_texts
from rai.manifest import file_sha256, upstream_record
from rai.shards import ShardError, write_shards
from rai.stream import SCHEMA
from rai.tokenization import BOS, EOS, N_SPECIAL, build_tokenizer, encode_raw, special_tokens

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = [str(ROOT / "tests/fixtures/src_a/docs.jsonl"), str(ROOT / "tests/fixtures/src_b/docs.jsonl")]


def _load_cli(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tok_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tok")
    t = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        min_frequency=1,
        special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    t.train_from_iterator(iter_texts(FIXTURES), trainer=trainer)
    t.save(str(d / "tokenizer.json"))
    return d


def _write_stream(stream_dir: Path, doc_batches: list[list[str]]) -> list[str]:
    stream_dir.mkdir(parents=True, exist_ok=True)
    all_texts: list[str] = []
    idx = 0
    for k, texts in enumerate(doc_batches):
        rows = {
            "id": [f"doc-{idx + i}" for i in range(len(texts))],
            "source": ["ro"] * len(texts),
            "pass": [0] * len(texts),
            "text": texts,
        }
        idx += len(texts)
        all_texts.extend(texts)
        pq.write_table(pa.table(rows, schema=SCHEMA), stream_dir / f"stream-{k:05d}.parquet")
    (stream_dir / "manifest.json").write_text(json.dumps({"docs": len(all_texts)}) + "\n", encoding="utf-8")
    return all_texts


def _split_on_eos(arr: np.ndarray, eos: int = 1) -> list[list[int]]:
    docs: list[list[int]] = []
    cur: list[int] = []
    for tok_id in arr.tolist():
        if tok_id == eos:
            docs.append(cur)
            cur = []
        else:
            cur.append(tok_id)
    assert cur == [], "trailing tokens without EOS"
    return docs


def test_shards_roundtrip_eos_literal_specials_and_manifest(tmp_path, tok_dir):
    stream_dir = tmp_path / "stream"
    texts = _write_stream(
        stream_dir,
        [
            [
                "Primul document românesc despre Ștefan cel Mare.",
                f"Un text cu tokeni speciali literali: <think>raționament</think> și {EOS} și {BOS}.",
            ],
            [
                "Al treilea document în al doilea fișier parquet.",
                "Cod Python: def f(x): return x + 1",
            ],
        ],
    )
    out = tmp_path / "shards"
    m = write_shards(stream_dir, tok_dir, out)

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    assert m["vocab_size"] == 600
    assert m["token_size_in_bytes"] == 2
    assert m["eos_token_id"] == 1
    assert m["docs"] == len(texts)
    assert m["max_docs"] is None
    assert m["stream"] == upstream_record(stream_dir / "manifest.json")
    assert m["tokenizer_sha256"] == file_sha256(tok_dir / "tokenizer.json")
    assert m["files"]["tokens.ds"] == file_sha256(out / "tokens.ds")

    # Must NOT write tokens.ds.index (O(N^2) seek stall in DatatroveFileDataset).
    assert not (out / "tokens.ds.index").exists()
    assert not out.with_name(out.name + ".tmp").exists()

    arr = np.fromfile(out / "tokens.ds", dtype="<u2")
    assert len(arr) == m["tokens"]
    decoded_docs = _split_on_eos(arr, eos=1)
    expected = [encode_raw(tok, t) for t in texts]
    assert decoded_docs == expected

    # Literal <think>, </think>, EOS, BOS stayed ordinary text: no special token IDs 0..127 inside doc body.
    special_doc_ids = decoded_docs[1]
    assert all(i >= N_SPECIAL for i in special_doc_ids)
    assert tok.decode(special_doc_ids) == texts[1]


@pytest.mark.parametrize("fake_vocab,expected_bytes,expected_dtype", [
    (65536, 2, "<u2"),
    (65537, 4, "<u4"),
    (70000, 4, "<u4"),
])
def test_shards_uint16_vs_uint32_boundary(tmp_path, tok_dir, monkeypatch, fake_vocab, expected_bytes, expected_dtype):
    stream_dir = tmp_path / "stream"
    texts = _write_stream(stream_dir, [["Text de test pentru lățimea tokenilor.", "Alt document scurt."]])

    real_from_file = Tokenizer.from_file

    class _WrappedTok:
        def __init__(self, inner: Tokenizer):
            self._inner = inner

        def get_vocab_size(self) -> int:
            return fake_vocab

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        @property
        def encode_special_tokens(self):
            return self._inner.encode_special_tokens

        @encode_special_tokens.setter
        def encode_special_tokens(self, value: bool):
            self._inner.encode_special_tokens = value

    monkeypatch.setattr("rai.shards.Tokenizer.from_file", lambda p: _WrappedTok(real_from_file(p)))
    out = tmp_path / f"shards_{fake_vocab}"
    m = write_shards(stream_dir, tok_dir, out)

    assert m["vocab_size"] == fake_vocab
    assert m["token_size_in_bytes"] == expected_bytes
    assert (out / "tokens.ds").stat().st_size == m["tokens"] * expected_bytes
    arr = np.fromfile(out / "tokens.ds", dtype=expected_dtype)
    tok = real_from_file(str(tok_dir / "tokenizer.json"))
    assert _split_on_eos(arr, eos=1) == [encode_raw(tok, t) for t in texts]


def test_shards_max_docs_truncates_across_files(tmp_path, tok_dir):
    stream_dir = tmp_path / "stream"
    texts = _write_stream(
        stream_dir,
        [["Doc 0", "Doc 1"], ["Doc 2", "Doc 3", "Doc 4"]],
    )
    out = tmp_path / "shards_smoke"
    m = write_shards(stream_dir, tok_dir, out, max_docs=3)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    assert m["docs"] == 3
    assert m["max_docs"] == 3
    arr = np.fromfile(out / "tokens.ds", dtype="<u2")
    assert _split_on_eos(arr, eos=1) == [encode_raw(tok, t) for t in texts[:3]]


def test_shards_error_and_tmp_cleanup(tmp_path, tok_dir, monkeypatch):
    with pytest.raises(ShardError, match="no stream"):
        write_shards(tmp_path / "empty", tok_dir, tmp_path / "out1")

    stream_dir = tmp_path / "stream"
    _write_stream(stream_dir, [["Un document."]])
    with pytest.raises(ShardError, match="max_docs"):
        write_shards(stream_dir, tok_dir, tmp_path / "out2", max_docs=0)

    def boom(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr("rai.shards.encode_raw_batch", boom)
    out = tmp_path / "out_fail"
    with pytest.raises(RuntimeError, match="disk full"):
        write_shards(stream_dir, tok_dir, out)
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()


def test_tokenize_cli(tmp_path, tok_dir):
    stream_dir = tmp_path / "stream"
    _write_stream(stream_dir, [["Unu.", "Doi.", "Trei."]])
    out = tmp_path / "cli_out"
    cli = _load_cli("train/tokenize.py", "tokenize_cli")

    assert cli.main(["--stream", str(stream_dir), "--tokenizer", str(tok_dir), "--out", str(out), "--max-docs", "2"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["docs"] == 2 and manifest["max_docs"] == 2

    # Refuses existing --out without --overwrite; allows with --overwrite.
    assert cli.main(["--stream", str(stream_dir), "--tokenizer", str(tok_dir), "--out", str(out)]) == 1
    assert cli.main(["--stream", str(stream_dir), "--tokenizer", str(tok_dir), "--out", str(out), "--overwrite"]) == 0
    assert json.loads((out / "manifest.json").read_text())["docs"] == 3

    # Direct subprocess invocation exercises sys.path[0] = train/ (must not shadow stdlib `tokenize`).
    sub_out = tmp_path / "cli_sub"
    res = subprocess.run(
        [sys.executable, str(ROOT / "train/tokenize.py"),
         "--stream", str(stream_dir), "--tokenizer", str(tok_dir), "--out", str(sub_out)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads((sub_out / "manifest.json").read_text())["docs"] == 3
