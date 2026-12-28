"""Tests for the document stream builder (roadmap S7, spec 003) and HeldoutExcluder equivalence."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from tokenizers import pre_tokenizers, trainers

from rai.io import iter_texts
from rai.manifest import file_sha256
from rai.steps import Decontaminator
from rai.stream import StreamError, build_stream
from rai.text import ngram_words
from rai.tokenization import build_tokenizer, special_tokens
from rai.tokenizer_sample import HeldoutError, HeldoutExcluder, build_heldout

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


def _write_jsonl(path: Path, recs: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    return str(path)


def _make_heldout(tmp_path: Path, held_recs: list[dict]) -> list[str]:
    src = _write_jsonl(tmp_path / "held_src.jsonl", held_recs)
    pub, priv = tmp_path / "held_pub", tmp_path / "held_priv"
    cfg = {
        "fraction": 1.0,
        "min_chars": 0,
        "max_chars": 10**6,
        "domains": {
            "wiki": {"source": "fixture", "licence": "CC BY-SA 4.0", "files": [src], "commit": True},
        },
    }
    build_heldout(cfg, pub, priv, created="2026-12-28T00:00:00+00:00")
    return [str(pub), str(priv)]


def _stream_rows(out: Path) -> list[dict]:
    rows = []
    for pf in sorted(out.glob("stream-*.parquet")):
        rows.extend(pq.read_table(pf).to_pylist())
    return rows


# --- HeldoutExcluder exact mathematical equivalence --------------------------------


_WORDS = st.sampled_from(["un", "doi", "trei", "patru", "cinci", "șase", "șapte", "opt", "nouă", "zece", "alfa", "beta"])


@settings(max_examples=80, deadline=None)
@given(
    st.data(),
    st.lists(st.lists(_WORDS, max_size=22), max_size=6),
    st.lists(st.lists(_WORDS, max_size=30), min_size=1, max_size=8),
    st.integers(1, 13),
    st.integers(1, 8),
)
def test_heldout_excluder_matches_reference_oracle(data, held_word_lists, doc_word_lists, n, min_words):
    """Optimized HeldoutExcluder returns the exact same boolean as Decontaminator + exact short match."""
    held_texts = [" ".join(ws) for ws in held_word_lists]
    ex = HeldoutExcluder(held_texts, n=n, min_words=min_words)
    decon = Decontaminator(held_texts, n=n, min_words=min_words)
    short = {" ".join(w) for t in held_texts if 0 < len(w := ngram_words(t)) < min_words}

    docs = [" ".join(ws) for ws in doc_word_lists]
    # Also splice held-out snippets into docs so positive hits are thoroughly exercised.
    for ws in held_word_lists:
        if ws:
            a = data.draw(st.integers(0, len(ws)))
            b = data.draw(st.integers(a, len(ws)))
            docs.append("extra " + " ".join(ws[a:b]) + " final")
            docs.append(" ".join(ws))

    for text in docs:
        expected = (bool(decon.ngrams) and decon.contaminated(text)) or (
            bool(short) and " ".join(ngram_words(text)) in short
        )
        assert ex(text) == expected


# --- Stream builder acceptance tests (A3) ------------------------------------------


def test_stream_shares_heldout_determinism_passes_and_provenance(tmp_path, tok_dir):
    long_held = (
        "Acesta este un articol unic de evaluare care are peste treisprezece cuvinte distincte "
        "pentru verificarea contaminării."
    )
    short_held = "Articol scurt de opt cuvinte unice pentru test."
    held_dirs = _make_heldout(tmp_path, [{"id": "h1", "text": long_held}, {"id": "h2", "text": short_held}])

    # Source A (Romanian): includes one exact held-out doc and one doc containing the short held-out stub.
    src_a_recs = [
        {"id": f"a{i}", "text": f"Text românesc curat numărul {i} despre educație și știință în România."}
        for i in range(40)
    ] + [
        {"id": "a_held_long", "text": "Introducere scurtă. " + long_held + " Final."},
        {"id": "a_held_short", "text": "Prefix: " + short_held + " Sufix."},
    ]
    src_a = _write_jsonl(tmp_path / "ro/docs.jsonl", src_a_recs)

    # Source B (English) with a sibling manifest.json like corpora/other_150m/en_edu/manifest.json.
    src_b_recs = [
        {"id": f"b{i}", "text": f"Clean educational English paragraph number {i} about mathematics and computing."}
        for i in range(30)
    ]
    src_b = _write_jsonl(tmp_path / "en/train.jsonl", src_b_recs)
    sib_manifest = {
        "source": "en_edu",
        "dataset": "HuggingFaceFW/fineweb-edu",
        "licence": "ODC-By 1.0",
        "dataset_revision": {"revision": "deadbeef1234", "error": None},
    }
    (tmp_path / "en/manifest.json").write_text(json.dumps(sib_manifest), encoding="utf-8")

    cfg = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": 8000,
        "seed": 42,
        "max_passes": 4,
        "shuffle_buffer_docs": 10,
        "heldout": held_dirs,
        "sources": {
            "ro": {"paths": [src_a], "share": 0.60, "licence": "per source"},
            "en": {"paths": [src_b], "share": 0.40},
        },
    }

    out1 = tmp_path / "stream1"
    out2 = tmp_path / "stream2"
    m1 = build_stream(cfg, out1)
    m2 = build_stream(cfg, out2)

    # 1. Realised shares within 1% of config
    assert abs(m1["sources"]["ro"]["realised_share"] - 0.60) <= 0.01
    assert abs(m1["sources"]["en"]["realised_share"] - 0.40) <= 0.01

    # 2. Held-out documents never appear and heldout_dropped counts them
    rows1 = _stream_rows(out1)
    emitted_ids = {r["id"] for r in rows1}
    assert "a_held_long" not in emitted_ids
    assert "a_held_short" not in emitted_ids
    assert all(long_held not in r["text"] and short_held not in r["text"] for r in rows1)
    assert m1["sources"]["ro"]["heldout_dropped"] == 2
    assert m1["sources"]["en"]["heldout_dropped"] == 0

    # 3. Byte-identical rebuild
    files1 = sorted(p.name for p in out1.glob("stream-*.parquet"))
    files2 = sorted(p.name for p in out2.glob("stream-*.parquet"))
    assert files1 == files2 and files1
    for name in files1:
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
        assert m1["files"][name] == m2["files"][name] == file_sha256(out1 / name)

    # 4. Pass counts recorded accurately in manifest and parquet pass column
    for src_name in ("ro", "en"):
        passes = {r["pass"] for r in rows1 if r["source"] == src_name}
        assert m1["sources"][src_name]["passes_used"] == max(passes) + 1
        assert m1["sources"][src_name]["passes_used"] >= 2  # multi-pass exercised

    # 5. Sibling manifest provenance recorded
    en_inputs = list(m1["sources"]["en"]["inputs"].values())
    assert len(en_inputs) == 1
    assert en_inputs[0]["dataset"] == "HuggingFaceFW/fineweb-edu"
    assert en_inputs[0]["licence"] == "ODC-By 1.0"
    assert en_inputs[0]["dataset_revision"] == {"revision": "deadbeef1234", "error": None}
    assert en_inputs[0]["manifest"]["sha256"] == file_sha256(tmp_path / "en/manifest.json")

    # 6. No leftover .tmp directory
    assert not out1.with_name(out1.name + ".tmp").exists()


def test_stream_short_source_raises_and_cleans_tmp(tmp_path, tok_dir):
    held_dirs = _make_heldout(tmp_path, [{"id": "h", "text": "Un text de evaluare separat complet."}])
    small = _write_jsonl(tmp_path / "small.jsonl", [{"id": "s1", "text": "Un text foarte scurt."}])
    big = _write_jsonl(
        tmp_path / "big.jsonl",
        [{"id": f"b{i}", "text": f"Document mai lung numărul {i} cu destule cuvinte."} for i in range(50)],
    )
    cfg = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": 5000,
        "seed": 0,
        "max_passes": 2,
        "shuffle_buffer_docs": 5,
        "heldout": held_dirs,
        "sources": {
            "tiny_src": {"paths": [small], "share": 0.50},
            "big_src": {"paths": [big], "share": 0.50},
        },
    }
    out = tmp_path / "stream_fail"
    with pytest.raises(StreamError, match="tiny_src"):
        build_stream(cfg, out)
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()


def test_stream_unmatched_pattern_fails_loudly(tmp_path, tok_dir):
    held_dirs = _make_heldout(tmp_path, [{"id": "h", "text": "Un text de evaluare separat complet."}])
    good = _write_jsonl(tmp_path / "good.jsonl", [{"id": "g1", "text": "Document valid pentru test."}])
    cfg = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": 100,
        "seed": 0,
        "max_passes": 2,
        "shuffle_buffer_docs": 5,
        "heldout": held_dirs,
        "sources": {
            "ro": {"paths": [good, str(tmp_path / "missing_*.parquet")], "share": 1.0},
        },
    }
    out = tmp_path / "stream_missing"
    with pytest.raises(StreamError, match="missing_"):
        build_stream(cfg, out)
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()


def test_stream_bad_heldout_raises_and_cleans_tmp(tmp_path, tok_dir):
    good = _write_jsonl(tmp_path / "good.jsonl", [{"id": "g1", "text": "Document valid pentru test."}])
    cfg = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": 100,
        "seed": 0,
        "max_passes": 2,
        "shuffle_buffer_docs": 5,
        "heldout": [str(tmp_path / "no_such_dir")],
        "sources": {"ro": {"paths": [good], "share": 1.0}},
    }
    out = tmp_path / "stream_bad_held"
    with pytest.raises(HeldoutError):
        build_stream(cfg, out)
    assert not out.with_name(out.name + ".tmp").exists()


def test_build_stream_cli_and_parallel_workers_byte_identical(tmp_path, tok_dir):
    held_dirs = _make_heldout(
        tmp_path,
        [{"id": "h1", "text": "Un text de evaluare lung cu peste treisprezece cuvinte pentru testul de paralelizare."}],
    )
    src = _write_jsonl(
        tmp_path / "src.jsonl",
        [{"id": f"d{i}", "text": f"Document românesc numărul {i} despre programare și știință."} for i in range(40)],
    )
    cfg = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": "1.5e3",  # PyYAML 1.1 parses unquoted scientific notation like 3.0e9 as str
        "seed": 7,
        "max_passes": 3,
        "shuffle_buffer_docs": 10,
        "heldout": held_dirs,
        "sources": {"ro": {"paths": [src], "share": 1.0}},
    }
    cfg_path = tmp_path / "mix.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Run CLI in clean subprocesses to verify --workers 1 vs --workers 2 produce byte-identical parquet.
    out_w1 = tmp_path / "cli_w1"
    out_w2 = tmp_path / "cli_w2"
    r1 = subprocess.run(
        [sys.executable, str(ROOT / "data/build_stream.py"), str(cfg_path), "--out", str(out_w1), "--workers", "1"],
        capture_output=True, text=True, check=False,
    )
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run(
        [sys.executable, str(ROOT / "data/build_stream.py"), str(cfg_path), "--out", str(out_w2), "--workers", "2"],
        capture_output=True, text=True, check=False,
    )
    assert r2.returncode == 0, r2.stderr
    assert (out_w1 / "stream-00000.parquet").read_bytes() == (out_w2 / "stream-00000.parquet").read_bytes()

    # Refuses existing --out without --overwrite; succeeds with --overwrite.
    cli = _load_cli("data/build_stream.py", "build_stream_cli")
    assert cli.main([str(cfg_path), "--out", str(out_w1), "--workers", "1"]) == 1
    assert cli.main([str(cfg_path), "--out", str(out_w1), "--workers", "1", "--overwrite"]) == 0
