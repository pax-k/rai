"""tokenizer/neurograf_to_json.py on small synthetic pickles: no tiktoken, nothing executed (research R7)."""

import importlib.util
import io
import json
import pickle
import pickletools
import random
import struct
import sys
import types
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models

from rai.tokenization import encode_raw

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("neurograf_to_json", ROOT / "tokenizer" / "neurograf_to_json.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)

PAT = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
WORDS = [b"ab", b"bc", b"abc", b" a", b" ab", b" abc", b"\xc8\x99", b"\xc8\x99i", b" \xc8\x99i", b"12", b"  ", b".\n"]


def tiny_state() -> dict:
    ranks = {bytes([i]): i for i in range(256)}
    for w in WORDS:
        ranks[w] = len(ranks)
    return {"name": "tiny", "pat_str": PAT, "mergeable_ranks": ranks,
            "special_tokens": {"<|bos|>": len(ranks), "<|turn_end|>": len(ranks) + 1}}


def encoding_pickle(monkeypatch, state: dict) -> bytes:
    """Pickle a stand-in tiktoken.core.Encoding, giving the same opcode shape as the real file."""
    core, pkg = types.ModuleType("tiktoken.core"), types.ModuleType("tiktoken")

    class Encoding:
        def __getstate__(self):
            return state

    Encoding.__module__, Encoding.__qualname__ = "tiktoken.core", "Encoding"
    core.Encoding, pkg.core = Encoding, core
    monkeypatch.setitem(sys.modules, "tiktoken", pkg)
    monkeypatch.setitem(sys.modules, "tiktoken.core", core)
    data = pickle.dumps(Encoding(), protocol=4)
    monkeypatch.delitem(sys.modules, "tiktoken.core")
    monkeypatch.delitem(sys.modules, "tiktoken")
    return data


def system_pickle(cmd: str) -> bytes:
    """Protocol 2, by hand: os.system(cmd) through GLOBAL and REDUCE."""
    arg = cmd.encode()
    return b"\x80\x02cos\nsystem\nX" + struct.pack("<I", len(arg)) + arg + b"\x85R."


def test_real_shape_and_state(monkeypatch):
    data = encoding_pickle(monkeypatch, tiny_state())
    ops = [op.name for op, _, _ in pickletools.genops(data)]
    assert ops.count("STACK_GLOBAL") == ops.count("NEWOBJ") == ops.count("BUILD") == 1
    assert "tiktoken" not in sys.modules
    assert conv.read_state(data) == tiny_state()


def test_conversion_matches_rank_bpe_and_round_trips(monkeypatch, tmp_path):
    state = conv.read_state(encoding_pickle(monkeypatch, tiny_state()))
    tok = conv.to_hf(state)
    tok.save(str(tmp_path / "tokenizer.json"))
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    ref = conv.RankBPE(state)
    rng = random.Random(0)
    alphabet = ["a", "b", "c", "ș", "i", " ", "  ", "1", "2", ".", "\n", "'s", "Ț", "x"]
    texts = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))) for _ in range(500)]
    for t in [*texts, "abc abc ști 12345", "ab <|bos|> bc"]:
        ids = encode_raw(tok, t)
        assert ids == ref.encode(t), t
        assert tok.decode(ids) == t
    assert tok.token_to_id("<|bos|>") == 256 + len(WORDS)
    assert tok.token_to_id("<|turn_end|>") == 257 + len(WORDS)
    assert tok.encode("<|bos|>", add_special_tokens=False).ids == [256 + len(WORDS)]


def test_merges_reproduce_every_token():
    state = tiny_state()
    ranks = state["mergeable_ranks"]
    vocab = {conv.to_str(b): r for b, r in ranks.items()}
    merges = [(conv.to_str(a), conv.to_str(b)) for a, b in conv.extract_merges(ranks)]
    bare = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=False))
    for token, rank in ranks.items():
        assert bare.encode(conv.to_str(token)).ids == [rank], token


def test_forbidden_global_is_refused_without_running(tmp_path):
    sentinel = tmp_path / "ran"
    data = system_pickle(f"touch {sentinel}")
    with pytest.raises(pickle.UnpicklingError, match="os.system"):
        conv.read_state(data)
    with pytest.raises(pickle.UnpicklingError, match="os.system"):  # the unpickler alone refuses it too
        conv.RestrictedUnpickler(io.BytesIO(data)).load()
    assert not sentinel.exists()


@pytest.mark.parametrize("data, why", [
    (b"\x80\x02ctiktoken.core\nEncoding\n)R.", "REDUCE"),
    (b"\x80\x02X\x01\x00\x00\x00xQ.", "BINPERSID"),
    (b"\x80\x02\x82\x01.", "EXT1"),
    (b"\x80\x02ctiktoken.core\nEncoding\n)\x81.", "one class, one NEWOBJ and one BUILD"),
])
def test_other_opcodes_are_refused(data, why):
    with pytest.raises(pickle.UnpicklingError, match=why):
        conv.read_state(data)


def test_other_class_name_is_refused(monkeypatch):
    data = encoding_pickle(monkeypatch, tiny_state())
    # Same length, different class: still a literal, so the static check names it.
    bad = data.replace(b"tiktoken.core", b"subprocess.cl").replace(b"Encoding", b"Popen___")
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        conv.read_state(bad)


def test_stack_global_must_be_literal():
    # The allowed names, but fetched from the memo with BINGET rather than pushed as literals.
    mod, name = b"tiktoken.core", b"Encoding"
    data = (b"\x80\x04\x8c" + bytes([len(mod)]) + mod + b"\x94\x8c" + bytes([len(name)]) + name + b"\x94"
            + b"00h\x00h\x01\x93)\x81}b.")
    assert [op.name for op, _, _ in pickletools.genops(data)].count("STACK_GLOBAL") == 1
    with pytest.raises(pickle.UnpicklingError, match="no literal module and name"):
        conv.read_state(data)


def test_unpickler_refuses_persistent_ids():
    # check_opcodes would refuse BINPERSID first; this checks the unpickler's own refusal.
    with pytest.raises(pickle.UnpicklingError, match="persistent IDs are not allowed"):
        conv.RestrictedUnpickler(io.BytesIO(b"\x80\x02X\x01\x00\x00\x00xQ.")).load()


def order_state() -> dict:
    """Ranks where the merge order decides the result: bc < abc < ab < cd < abcd, so abc's rank is below ab's."""
    ranks = {bytes([i]): i for i in range(256)}
    for w in [b"bc", b"abc", b"ab", b"cd", b"abcd", b"da", b"dab", b"ca", b"cab"]:
        ranks[w] = len(ranks)
    return {"name": "order", "pat_str": PAT, "mergeable_ranks": ranks, "special_tokens": {}}


def test_merge_order_follows_ranks():
    state = order_state()
    got = conv.extract_merges(state["mergeable_ranks"])
    # Grouped by the merged token's rank; within a token, by the parts' ranks ((abc, d) before (ab, cd)).
    assert got == [(b"b", b"c"), (b"a", b"bc"), (b"ab", b"c"), (b"a", b"b"), (b"c", b"d"), (b"abc", b"d"),
                   (b"ab", b"cd"), (b"d", b"a"), (b"d", b"ab"), (b"da", b"b"), (b"c", b"a"), (b"c", b"ab"),
                   (b"ca", b"b")]
    tok, ref = conv.to_hf(state), conv.RankBPE(state)
    rng = random.Random(1)
    texts = ["".join(rng.choice("abcd") for _ in range(rng.randint(2, 12))) for _ in range(2000)]
    for t in texts:
        assert encode_raw(tok, t) == ref.encode(t), t


def test_malformed_state_is_refused(monkeypatch):
    state = tiny_state()
    del state["mergeable_ranks"][b"a"]
    with pytest.raises(ValueError):
        conv.read_state(encoding_pickle(monkeypatch, state))


def test_main_writes_reference(monkeypatch, tmp_path):
    pkl = tmp_path / "tokenizer.pkl"
    pkl.write_bytes(encoding_pickle(monkeypatch, tiny_state()))
    texts = tmp_path / "t.jsonl"
    texts.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in ["abc ști", "12 ab."]))
    conv.main(["--pkl", str(pkl), "--out", str(tmp_path / "out"), "--revision", "r1", "--verify", str(texts)])
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert m["vocab_size"] == 258 + len(WORDS)
    assert m["verified_against_rank_bpe"][str(texts)]["mismatches"] == 0
    assert "not a candidate" in m["role"]
    assert Tokenizer.from_file(str(tmp_path / "out" / "tokenizer.json")).get_vocab_size() == m["vocab_size"]
