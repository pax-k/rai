"""Convert Neurograf's 80k tokenizer (nanochat tokenizer.pkl) to tokenizer.json without running the pickle.

Neurograf publishes its tokenizer only as tokenizer.pkl: a pickled tiktoken.Encoding (research R7, tasks
T036). Unpickling a downloaded file can run any code, so this script does not unpickle it the normal way:

1. It reads the opcodes first (pickletools, which only parses) and refuses the file if it holds anything
   this format does not need: a class other than tiktoken.core.Encoding, REDUCE, INST, OBJ, EXT*,
   persistent IDs, or a class name it cannot check statically.
2. It then unpickles with a restricted Unpickler. find_class returns a recording stub for
   tiktoken.core.Encoding and raises for every other name; the stub keeps the state dict and runs no
   tiktoken code. tiktoken need not be installed.
3. The state (name, pat_str, mergeable_ranks, special_tokens) becomes a Hugging Face byte-level BPE:
   Split on pat_str (isolated), then ByteLevel without its own regex, merges derived from the ranks as
   transformers' TikTokenConverter does, and the special tokens at their own IDs.

--verify compares the converted tokenizer with a pure-Python tiktoken-style BPE (rank-based merges on
the same pre-tokenisation) on every document of the given files, raw and normalised, and records the
mismatch count and characters per token in the manifest. The output is a reference for the gate report
(--reference), not a candidate.

    hf download Neurograf/Neurograf-160M-Base tokenizer.pkl README.md \
        --revision 5102ddfe3df619ec34dfcf3c4b8107473fa2b416 \
        --local-dir artifacts/references/neurograf-80k/source
    uv run python tokenizer/neurograf_to_json.py \
        --pkl artifacts/references/neurograf-80k/source/tokenizer.pkl \
        --out artifacts/references/neurograf-80k \
        --repo Neurograf/Neurograf-160M-Base --revision 5102ddfe3df619ec34dfcf3c4b8107473fa2b416 \
        --verify eval/tokenizer/wiki.jsonl eval/tokenizer/books.jsonl

Exit 1 if the file is refused, its state is malformed, or --verify finds a mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import pickletools
import sys
from functools import lru_cache
from pathlib import Path

ALLOWED_GLOBALS = frozenset({("tiktoken.core", "Encoding")})

# Opcodes a pickled tiktoken.Encoding needs (protocol 2 to 5): literals, containers, memo, one class,
# NEWOBJ and BUILD. Anything else (REDUCE, INST, OBJ, NEWOBJ_EX, EXT1/2/4, PERSID, BINPERSID, ...) is refused.
ALLOWED_OPS = frozenset({
    "PROTO", "FRAME", "STOP", "MARK", "POP", "POP_MARK",
    "MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT", "GET", "BINGET", "LONG_BINGET",
    "NONE", "NEWTRUE", "NEWFALSE", "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4",
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
    "SHORT_BINBYTES", "BINBYTES", "BINBYTES8",
    "EMPTY_DICT", "DICT", "SETITEM", "SETITEMS",
    "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
    "EMPTY_LIST", "LIST", "APPEND", "APPENDS",
    "GLOBAL", "STACK_GLOBAL", "NEWOBJ", "BUILD",
})
NO_VALUE = frozenset({"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT", "FRAME"})
STRING_OPS = frozenset({"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"})
STATE_KEYS = {"name", "pat_str", "mergeable_ranks", "special_tokens"}


def check_opcodes(data: bytes) -> None:
    """Refuse the pickle unless it only builds tiktoken.core.Encoding from literal state. Parses, never runs."""
    recent: list[tuple[str, object]] = []  # the last two ops that pushed a value
    counts = {"class": 0, "NEWOBJ": 0, "BUILD": 0}
    try:
        for op, arg, pos in pickletools.genops(data):
            if op.name not in ALLOWED_OPS:
                raise pickle.UnpicklingError(f"opcode {op.name} at byte {pos} is not allowed")
            if op.name == "GLOBAL":
                module, _, name = str(arg).partition(" ")
                found = (module, name)
            elif op.name == "STACK_GLOBAL":
                if len(recent) < 2 or any(o not in STRING_OPS for o, _ in recent[-2:]):
                    raise pickle.UnpicklingError(f"STACK_GLOBAL at byte {pos} has no literal module and name")
                found = (recent[-2][1], recent[-1][1])
            else:
                found = None
            if found is not None:
                if found not in ALLOWED_GLOBALS:
                    raise pickle.UnpicklingError(f"global {found[0]}.{found[1]} at byte {pos} is not allowed")
                counts["class"] += 1
            if op.name in counts:
                counts[op.name] += 1
            if op.name not in NO_VALUE:
                recent = [*recent[-1:], (op.name, arg)]
    except ValueError as e:  # pickletools: truncated or malformed stream
        raise pickle.UnpicklingError(f"malformed pickle: {e}") from e
    if counts != {"class": 1, "NEWOBJ": 1, "BUILD": 1}:
        raise pickle.UnpicklingError(f"expected one class, one NEWOBJ and one BUILD, found {counts}")


class EncodingStub:
    """Stands in for tiktoken.core.Encoding: keeps the state BUILD passes and does nothing else."""

    def __setstate__(self, state):
        self.state = state


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED_GLOBALS:
            return EncodingStub
        raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("persistent IDs are not allowed")


def read_state(data: bytes) -> dict:
    """The Encoding's state from tokenizer.pkl bytes, checked statically, then loaded with stubs only."""
    check_opcodes(data)
    obj = RestrictedUnpickler(io.BytesIO(data)).load()
    if not isinstance(obj, EncodingStub) or not isinstance(getattr(obj, "state", None), dict):
        raise pickle.UnpicklingError("the pickle does not hold an Encoding state")
    return validate_state(obj.state)


def validate_state(state: dict) -> dict:
    if set(state) != STATE_KEYS:
        raise ValueError(f"state keys {sorted(state)} are not {sorted(STATE_KEYS)}")
    ranks, special = state["mergeable_ranks"], state["special_tokens"]
    if not isinstance(state["name"], str) or not isinstance(state["pat_str"], str):
        raise TypeError("name and pat_str must be strings")
    if not all(isinstance(b, bytes) and b and type(r) is int for b, r in ranks.items()):
        raise ValueError("mergeable_ranks must map non-empty bytes to int")
    if sorted(ranks.values()) != list(range(len(ranks))):
        raise ValueError("ranks are not 0..n-1")
    if any(ranks.get(bytes([i])) is None for i in range(256)):
        raise ValueError("not every single byte has a rank")
    if not all(isinstance(s, str) and type(i) is int for s, i in special.items()):
        raise ValueError("special_tokens must map str to int")
    if sorted(special.values()) != list(range(len(ranks), len(ranks) + len(special))):
        raise ValueError("special token IDs do not follow the ranks")
    return state


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable character map, as the ByteLevel pre-tokenizer uses."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs), strict=True))


def to_str(b: bytes) -> str:
    enc = bytes_to_unicode()
    return "".join(enc[x] for x in b)


def extract_merges(ranks: dict[bytes, int]) -> list[tuple[bytes, bytes]]:
    """Merges from tiktoken ranks, as transformers' TikTokenConverter derives them: every split of a token
    into two ranked parts, ordered by the merged token's rank, then by the parts' ranks."""
    merges = []
    for token, rank in ranks.items():
        if len(token) == 1:
            continue
        local = [(token[:i], token[i:], rank) for i in range(1, len(token))
                 if token[:i] in ranks and token[i:] in ranks]
        local.sort(key=lambda m: (ranks[m[0]], ranks[m[1]]))
        merges.extend(local)
    merges.sort(key=lambda m: m[2])
    return [(a, b) for a, b, _ in merges]


def to_hf(state: dict):
    """A tokenizers.Tokenizer equivalent to tiktoken.Encoding(**state) on ordinary text."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

    ranks = state["mergeable_ranks"]
    vocab = {to_str(b): r for b, r in ranks.items()}
    merges = [(to_str(a), to_str(b)) for a, b in extract_merges(ranks)]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False, ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(state["pat_str"]), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    special = sorted(state["special_tokens"].items(), key=lambda kv: kv[1])
    tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s, _ in special])
    wrong = [s for s, i in special if tok.token_to_id(s) != i]
    if wrong or tok.get_vocab_size() != len(ranks) + len(special):
        raise ValueError(f"special token IDs differ after conversion: {wrong}")
    return tok


class RankBPE:
    """tiktoken's encode_ordinary in pure Python: regex pre-tokenisation, then lowest-rank adjacent merges
    (leftmost on ties), with a piece that is itself a token taken whole."""

    def __init__(self, state: dict):
        import regex  # a transformers dependency; supports \\p{L} and possessive quantifiers like fancy-regex

        self.ranks = state["mergeable_ranks"]
        self.pat = regex.compile(state["pat_str"])
        self.piece = lru_cache(maxsize=1 << 20)(self._piece)

    def _piece(self, piece: bytes) -> tuple[int, ...]:
        ranks = self.ranks
        if piece in ranks:
            return (ranks[piece],)
        parts = [piece[i:i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return tuple(ranks[p] for p in parts)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for m in self.pat.finditer(text):
            out.extend(self.piece(m.group().encode("utf-8")))
        return out


def verify(tok, state: dict, files: list[str]) -> dict:
    from rai.io import iter_texts
    from rai.text import normalize
    from rai.tokenization import encode_raw

    ref = RankBPE(state)
    out = {}
    for f in files:
        docs = mismatches = chars = tokens = 0
        for raw in iter_texts([f]):
            docs += 1
            for t in {raw, normalize(raw)}:
                mismatches += encode_raw(tok, t) != ref.encode(t)
            t = normalize(raw)
            chars += len(t)
            tokens += len(encode_raw(tok, t))
        out[f] = {"docs": docs, "mismatches": mismatches, "chars_per_token": round(chars / tokens, 4)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default="Neurograf/Neurograf-160M-Base")
    ap.add_argument("--revision", required=True, help="the Hub commit the file was downloaded at")
    ap.add_argument("--licence", default="apache-2.0 (model card metadata)")
    ap.add_argument("--verify", nargs="*", default=[], help="JSONL files to compare against the rank BPE")
    args = ap.parse_args(argv)

    data = args.pkl.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    try:
        state = read_state(data)
    except (pickle.UnpicklingError, ValueError, TypeError) as e:
        sys.exit(f"error: {args.pkl} refused: {e}")
    tok = to_hf(state)
    args.out.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out / "tokenizer.json"))
    tok = type(tok).from_file(str(args.out / "tokenizer.json"))  # verify what was written
    checks = verify(tok, state, args.verify)
    manifest = {
        "name": "neurograf-80k",
        "role": "reference for the gate report (--reference), not a candidate; FR-011 does not apply",
        "source": {"repo": args.repo, "revision": args.revision, "file": "tokenizer.pkl", "sha256": sha,
                   "licence": args.licence},
        "encoding_name": state["name"],
        "pat_str": state["pat_str"],
        "vocab_size": tok.get_vocab_size(),
        "mergeable_ranks": len(state["mergeable_ranks"]),
        "special_tokens": dict(sorted(state["special_tokens"].items(), key=lambda kv: kv[1])),
        "conversion": "tokenizer/neurograf_to_json.py: opcodes checked, restricted unpickler with a stub, "
                      "merges derived as transformers' TikTokenConverter does",
        "verified_against_rank_bpe": checks,
        "tokenizer_sha256": hashlib.sha256((args.out / "tokenizer.json").read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: manifest[k] for k in ("source", "vocab_size", "verified_against_rank_bpe")}, indent=2))
    if any(c["mismatches"] for c in checks.values()):
        sys.exit("error: the converted tokenizer differs from the rank BPE")


if __name__ == "__main__":
    main()
