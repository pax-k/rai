"""Zero-dependency Romanian SFT quality engine (Python 3.10+ stdlib + `rai.text` only).

Designed to be shared / vendored directly into `Romanian-AI-Initiative/sft-quality-toolkit`
while also powering `rai`'s post-training pipeline gates. Contains zero third-party imports:

1. `MinHashLSH`: deterministic stdlib MinHashLSH near-duplicate detector for SFT JSONL (1k-100k rows).
2. `BlindDecontamIndex`: 3-tier overlap & decontamination engine (exact conversation, normalized
   prompt, exact + diacritic-folded word n-grams with short-item fallback) with opaque hashed
   `.blind_index.json` serialization for private G4 evaluation sets.
3. `PilotRubricConfig` & `validate_pilot_record`: Karina Issue #2 metadata, license, specialist,
   and 1-5 review rubric validator (with full support for `tool`, `tool_calls`, `reasoning_content`).
4. `compute_iaa`: Inter-Annotator Agreement metrics (exact/within-1 agreement, pairwise delta >= 2
   tie-breaker flags, eliminatory disagreements, Cohen's kappa unweighted & quadratic-weighted,
   and Krippendorff's alpha nominal & ordinal).
5. `audit_sft_jsonl`: read-only, content-minimizing JSONL auditor (never modifies input or echoes
   raw text, PII, or metadata values in its JSON report).
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

from rai.text import (
    RO_DIACRITICS,
    cedilla_count,
    detect_pii,
    diacritic_stats,
    fold_diacritics,
    ngram_words,
    normalize,
)

TOOLKIT_QUALITY_VERSION = "0.2.0"
MAX_FINDINGS_PER_CODE = 1000
MAX_LINE_BYTES = 16 * 1024 * 1024
BLIND_INDEX_FORMAT_VERSION = 1

_MERSENNE_PRIME = (1 << 61) - 1
_VALID_ROLES_EXTENDED = frozenset({"system", "user", "assistant", "tool"})
_VALID_ROLES_THREE = frozenset({"system", "user", "assistant"})

DEFAULT_RUBRIC_CRITERIA = ("correctness", "naturalness", "relevance", "instruction_following")
DEFAULT_ELIMINATORY_FLAGS = ("factual_error", "ai_generated", "pii", "copyright")
VALID_REVIEW_STATUSES = frozenset({"pending", "needs_revision", "accepted", "rejected"})
DEFAULT_PILOT_LICENSES = frozenset({"CC-BY-4.0", "CC0-1.0"})
FIXTURE_MARKER = "synthetic_software_fixture"

_PII_CODE_MAP = {
    "cnp": "PII_CNP_DETECTED",
    "iban": "PII_IBAN_DETECTED",
    "email": "PII_EMAIL_DETECTED",
    "phone_ro": "PII_PHONE_RO_DETECTED",
}


class QualityConfigError(ValueError):
    """Raised when an audit, MinHash, or index configuration is invalid."""


class _StrictJSONError(ValueError):
    pass


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _StrictJSONError("duplicate key")
        obj[key] = value
    return obj


def _reject_constant(_value: str) -> None:
    raise _StrictJSONError("non-standard JSON constant")


def _has_surrogate(value: Any) -> bool:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return True
        return False
    if isinstance(value, list):
        return any(_has_surrogate(x) for x in value)
    if isinstance(value, dict):
        return any(_has_surrogate(k) or _has_surrogate(v) for k, v in value.items())
    return False


def _bounded_lines(source: BinaryIO, limit: int) -> Iterator[bytes | None]:
    """Yield each physical line, or None for one over `limit` bytes, without holding it in memory."""
    while raw := source.readline(limit + 1):
        if len(raw) <= limit:
            yield raw
            continue
        while raw and not raw.endswith(b"\n"):
            raw = source.readline(65536)
        yield None


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return True


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# --- 1. Pure-Python Deterministic MinHashLSH -------------------------------


class NearDuplicatePair(NamedTuple):
    """Candidate near-duplicate record pair detected via MinHashLSH."""

    first_id: str
    duplicate_id: str
    approx_jaccard: float


def _text_shingles(text: str, *, shingle_n: int = 5, min_words: int = 3) -> set[str]:
    """Extract normalized word shingles (with character 5-gram fallback for short texts)."""
    words = ngram_words(text)
    if len(words) < min_words:
        return set()
    if len(words) >= shingle_n:
        return {" ".join(words[i : i + shingle_n]) for i in range(len(words) - shingle_n + 1)}
    joined = " ".join(words)
    if len(joined) < 5:
        return {joined}
    return {joined[i : i + 5] for i in range(len(joined) - 4)}


def _shingle_hash64(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _MERSENNE_PRIME


class MinHashLSH:
    """Deterministic zero-dependency MinHashLSH near-duplicate detector for SFT datasets.

    Uses BLAKE2b 64-bit shingle hashes and universal linear permutations modulo 2^61 - 1
    with a fixed seed, so signatures and clusters are 100% reproducible across processes and OSes.
    """

    def __init__(
        self,
        *,
        num_perm: int = 128,
        num_bands: int = 16,
        shingle_n: int = 5,
        min_words: int = 3,
        threshold: float = 0.8,
        seed: int = 42,
    ) -> None:
        if num_perm < 1 or num_bands < 1 or num_perm % num_bands != 0:
            raise QualityConfigError(
                f"num_perm ({num_perm}) must be positive and evenly divisible by num_bands ({num_bands})"
            )
        if not (0.0 < threshold <= 1.0):
            raise QualityConfigError(f"threshold must be in (0, 1], got {threshold}")
        if shingle_n < 1 or min_words < 1:
            raise QualityConfigError("shingle_n and min_words must be >= 1")

        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.shingle_n = shingle_n
        self.min_words = min_words
        self.threshold = threshold
        self.seed = seed

        rng = random.Random(seed)
        self._coeffs: tuple[tuple[int, int], ...] = tuple(
            (rng.randrange(1, _MERSENNE_PRIME), rng.randrange(0, _MERSENNE_PRIME))
            for _ in range(num_perm)
        )
        self._signatures: dict[str, tuple[int, ...]] = {}
        self._buckets: list[dict[bytes, list[str]]] = [defaultdict(list) for _ in range(num_bands)]
        self._pairs: list[NearDuplicatePair] = []
        self._order: dict[str, int] = {}

    def signature(self, text: str) -> tuple[int, ...] | None:
        """Compute deterministic MinHash signature for `text`, or None if below `min_words`."""
        shingles = _text_shingles(text, shingle_n=self.shingle_n, min_words=self.min_words)
        if not shingles:
            return None
        base_hashes = [_shingle_hash64(s) for s in shingles]
        m = _MERSENNE_PRIME
        return tuple(min((a * h + b) % m for h in base_hashes) for a, b in self._coeffs)

    @staticmethod
    def estimate_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
        """Estimated Jaccard similarity from two equal-length MinHash signatures."""
        matches = sum(1 for a, b in zip(sig_a, sig_b, strict=True) if a == b)
        return matches / len(sig_a)

    def _band_keys(self, sig: tuple[int, ...]) -> list[bytes]:
        r = self.rows_per_band
        keys: list[bytes] = []
        for b in range(self.num_bands):
            chunk = sig[b * r : (b + 1) * r]
            raw = b"".join(x.to_bytes(8, "big") for x in chunk)
            keys.append(hashlib.blake2b(raw, digest_size=8).digest())
        return keys

    def add(self, record_id: str, text: str) -> list[NearDuplicatePair]:
        """Index `record_id` and return any near-duplicate matches against previously indexed records."""
        sig = self.signature(text)
        if sig is None:
            return []
        if record_id in self._signatures:
            raise QualityConfigError(f"duplicate record_id added to MinHashLSH: {record_id!r}")

        band_keys = self._band_keys(sig)
        candidates: set[str] = set()
        for b_idx, b_key in enumerate(band_keys):
            bucket = self._buckets[b_idx].get(b_key)
            if bucket:
                candidates.update(bucket)

        matches: list[NearDuplicatePair] = []
        for cand_id in sorted(candidates, key=lambda cid: self._order[cid]):
            jac = self.estimate_jaccard(sig, self._signatures[cand_id])
            if jac >= self.threshold:
                pair = NearDuplicatePair(cand_id, record_id, round(jac, 4))
                matches.append(pair)
                self._pairs.append(pair)

        self._order[record_id] = len(self._order)
        self._signatures[record_id] = sig
        for b_idx, b_key in enumerate(band_keys):
            self._buckets[b_idx][b_key].append(record_id)
        return matches

    def find_duplicates(self) -> list[NearDuplicatePair]:
        """Return all discovered near-duplicate pairs in deterministic order."""
        return list(self._pairs)

    def find_clusters(self) -> list[list[str]]:
        """Return connected near-duplicate clusters (size >= 2), ordered deterministically."""
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            while parent.get(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if self._order[ra] <= self._order[rb]:
                parent[rb] = ra
            else:
                parent[ra] = rb

        for pair in self._pairs:
            parent.setdefault(pair.first_id, pair.first_id)
            parent.setdefault(pair.duplicate_id, pair.duplicate_id)
            union(pair.first_id, pair.duplicate_id)

        groups: dict[str, list[str]] = defaultdict(list)
        for rid in parent:
            groups[find(rid)].append(rid)

        clusters = [sorted(members, key=lambda r: self._order[r]) for members in groups.values() if len(members) >= 2]
        clusters.sort(key=lambda c: self._order[c[0]])
        return clusters


# --- 2. 3-Tier Overlap & Blind Hashed Evaluation Index ---------------------


class OverlapHit(NamedTuple):
    """Single contamination/overlap detection result (contains no raw text)."""

    tier: str  # "exact_conversation" | "normalized_prompt" | "ngram_exact" | "ngram_folded"
    ngram_len: int | None = None


def _digest128(payload: str, salt: str = "") -> str:
    data = f"{salt}\x00{payload}" if salt else payload
    return hashlib.blake2b(data.encode("utf-8"), digest_size=16).hexdigest()


def _salt_fingerprint(salt: str) -> str:
    if not salt:
        return ""
    return hashlib.blake2b(salt.encode("utf-8"), digest_size=4).hexdigest()


def conversation_fingerprint(messages: Sequence[dict[str, Any]], *, salt: str = "") -> str:
    """Exact ordered (role, content, reasoning_content, tool_calls) digest matching `audit.py` for plain turns."""
    pairs: list[Any] = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "") or ""
        rc = m.get("reasoning_content")
        tc = m.get("tool_calls")
        if rc is None and tc is None:
            pairs.append([role, content])
        else:
            pairs.append([role, content, rc, tc])
    encoded = json.dumps(pairs, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return _digest128(encoded, salt=salt)


def normalized_prompt_fingerprint(messages: Sequence[dict[str, Any]], *, salt: str = "") -> str:
    """Normalized (NFC, comma-below, casefolded, collapsed whitespace) prompt digest."""
    if len(messages) > 1 and messages[-1].get("role") == "assistant":
        basis = messages[:-1]
    else:
        basis = [m for m in messages if m.get("role") != "assistant"] or list(messages)
    norm_turns = [
        [m.get("role", ""), " ".join(normalize(str(m.get("content") or "")).casefold().split())]
        for m in basis
    ]
    encoded = json.dumps(norm_turns, ensure_ascii=False, separators=(",", ":"))
    return _digest128(encoded, salt=salt)


def _iter_string_leaves(value: Any) -> Iterator[str]:
    """Yield every non-empty string nested inside lists/dicts (used for tool_calls scanning)."""
    if isinstance(value, str):
        if value:
            yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_string_leaves(item)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_string_leaves(v)


def _flatten_text_values(value: Any) -> list[str]:
    """Flatten string/list/dict JSON values into non-empty component strings (never Python reprs)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_flatten_text_values(item))
        return out
    if isinstance(value, dict):
        out = []
        for v in value.values():
            out.extend(_flatten_text_values(v))
        return out
    text = str(value)
    return [text] if text.strip() else []


def _messages_full_text(messages: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str) and content:
            parts.append(content)
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc:
            parts.append(rc)
        tc = m.get("tool_calls")
        if tc:
            parts.append(json.dumps(tc, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def _extract_hashed_ngrams(
    text: str,
    *,
    n: int,
    min_words: int,
    salt: str = "",
) -> tuple[dict[int, set[str]], dict[int, set[str]], bool]:
    """Hash exact and diacritic-folded word n-grams (with whole-sequence fallback for short items)."""
    exact_words = ngram_words(text)
    folded_words = ngram_words(fold_diacritics(text))
    if not exact_words and not folded_words:
        return {}, {}, False

    exact_map: dict[int, set[str]] = defaultdict(set)
    folded_map: dict[int, set[str]] = defaultdict(set)
    checked = False

    if len(exact_words) >= n:
        checked = True
        for i in range(len(exact_words) - n + 1):
            exact_map[n].add(_digest128(" ".join(exact_words[i : i + n]), salt=salt))
    elif len(exact_words) >= min_words:
        checked = True
        exact_map[len(exact_words)].add(_digest128(" ".join(exact_words), salt=salt))

    if len(folded_words) >= n:
        checked = True
        for i in range(len(folded_words) - n + 1):
            folded_map[n].add(_digest128(" ".join(folded_words[i : i + n]), salt=salt))
    elif len(folded_words) >= min_words:
        checked = True
        folded_map[len(folded_words)].add(_digest128(" ".join(folded_words), salt=salt))

    return dict(exact_map), dict(folded_map), checked


class BlindDecontamIndex:
    """Opaque 3-tier decontamination index that never stores raw evaluation text.

    Supports:
    - Tier 1: exact conversation digest
    - Tier 2: normalized prompt digest
    - Tier 3: exact and diacritic-folded word n-gram digests (with short-item fallback)
    """

    def __init__(self, *, n: int = 13, min_words: int = 6, salt: str = "") -> None:
        if n < 3:
            raise QualityConfigError(f"decontamination n must be >= 3, got {n}")
        if min_words < 1 or min_words > n:
            raise QualityConfigError(f"min_words ({min_words}) must be in [1, n={n}]")
        self.n = n
        self.min_words = min_words
        self.salt = salt
        self.salt_id = _salt_fingerprint(salt)
        self.sources: list[dict[str, Any]] = []
        self.conversation_hashes: set[str] = set()
        self.prompt_hashes: set[str] = set()
        self.exact_ngrams: dict[int, set[str]] = defaultdict(set)
        self.folded_ngrams: dict[int, set[str]] = defaultdict(set)

    @property
    def is_empty(self) -> bool:
        return not (self.conversation_hashes or self.prompt_hashes or self.exact_ngrams or self.folded_ngrams)

    def add_text(self, text: str) -> bool:
        """Index one plain evaluation item text; returns True if it yielded at least one n-gram."""
        exact_map, folded_map, checked = _extract_hashed_ngrams(
            text, n=self.n, min_words=self.min_words, salt=self.salt
        )
        for k, digests in exact_map.items():
            self.exact_ngrams[k].update(digests)
        for k, digests in folded_map.items():
            self.folded_ngrams[k].update(digests)
        return checked

    def add_conversation(self, messages: Sequence[dict[str, Any]]) -> bool:
        """Index a chat-formatted evaluation record across all 3 tiers."""
        if not messages:
            return False
        self.conversation_hashes.add(conversation_fingerprint(messages, salt=self.salt))
        self.prompt_hashes.add(normalized_prompt_fingerprint(messages, salt=self.salt))
        return self.add_text(_messages_full_text(messages))

    def add_jsonl(
        self,
        path: str | Path,
        *,
        text_keys: Sequence[str] | None = None,
        messages_key: str = "messages",
        source_name: str | None = None,
    ) -> dict[str, Any]:
        """Index all items from an evaluation JSONL file and record source summary metadata."""
        p = Path(path)
        items = 0
        unchecked_short = 0
        with p.open("rt", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    continue
                items += 1
                msgs = obj.get(messages_key)
                if isinstance(msgs, list) and msgs and all(isinstance(m, dict) for m in msgs):
                    checked = self.add_conversation(msgs)
                else:
                    parts: list[str] = []
                    if text_keys:
                        for k in text_keys:
                            if obj.get(k) is not None:
                                parts.extend(_flatten_text_values(obj[k]))
                    else:
                        for v in obj.values():
                            if isinstance(v, (str, list)):
                                parts.extend(_flatten_text_values(v))
                    checked = False
                    for part in parts:
                        if self.add_text(part):
                            checked = True
                    if len(parts) > 1 and self.add_text("\n".join(parts)):
                        checked = True
                if not checked:
                    unchecked_short += 1

        meta = {
            "name": source_name or p.stem,
            "items": items,
            "unchecked_short": unchecked_short,
        }
        self.sources.append(meta)
        return meta

    def check_text(self, text: str) -> list[OverlapHit]:
        """Check plain text against Tier 3 exact and diacritic-folded n-gram hashes."""
        hits: list[OverlapHit] = []
        if self.exact_ngrams:
            words = ngram_words(text)
            for k in sorted(self.exact_ngrams):
                if len(words) < k:
                    continue
                bucket = self.exact_ngrams[k]
                for i in range(len(words) - k + 1):
                    if _digest128(" ".join(words[i : i + k]), salt=self.salt) in bucket:
                        hits.append(OverlapHit("ngram_exact", k))
                        break
                if any(h.tier == "ngram_exact" for h in hits):
                    break

        if self.folded_ngrams:
            fwords = ngram_words(fold_diacritics(text))
            for k in sorted(self.folded_ngrams):
                if len(fwords) < k:
                    continue
                bucket = self.folded_ngrams[k]
                for i in range(len(fwords) - k + 1):
                    if _digest128(" ".join(fwords[i : i + k]), salt=self.salt) in bucket:
                        hits.append(OverlapHit("ngram_folded", k))
                        break
                if any(h.tier == "ngram_folded" for h in hits):
                    break

        return hits

    def check_messages(self, messages: Sequence[dict[str, Any]]) -> list[OverlapHit]:
        """Check a conversation across all 3 tiers."""
        hits: list[OverlapHit] = []
        if self.conversation_hashes and conversation_fingerprint(messages, salt=self.salt) in self.conversation_hashes:
            hits.append(OverlapHit("exact_conversation"))
        if self.prompt_hashes and normalized_prompt_fingerprint(messages, salt=self.salt) in self.prompt_hashes:
            hits.append(OverlapHit("normalized_prompt"))
        hits.extend(self.check_text(_messages_full_text(messages)))
        return hits

    def merge(self, other: BlindDecontamIndex) -> None:
        """Merge another compatible BlindDecontamIndex into this one."""
        if self.salt_id != other.salt_id:
            raise QualityConfigError(
                f"cannot merge blind indexes with different salt_id ({self.salt_id!r} vs {other.salt_id!r})"
            )
        self.sources.extend(other.sources)
        self.conversation_hashes.update(other.conversation_hashes)
        self.prompt_hashes.update(other.prompt_hashes)
        for k, digests in other.exact_ngrams.items():
            self.exact_ngrams[k].update(digests)
        for k, digests in other.folded_ngrams.items():
            self.folded_ngrams[k].update(digests)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": BLIND_INDEX_FORMAT_VERSION,
            "algorithm": "blake2b-128",
            "salt_id": self.salt_id,
            "n": self.n,
            "min_words": self.min_words,
            "sources": list(self.sources),
            "conversation_hashes": sorted(self.conversation_hashes),
            "prompt_hashes": sorted(self.prompt_hashes),
            "exact_ngrams": {str(k): sorted(v) for k, v in sorted(self.exact_ngrams.items())},
            "folded_ngrams": {str(k): sorted(v) for k, v in sorted(self.folded_ngrams.items())},
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, salt: str = "") -> BlindDecontamIndex:
        if not isinstance(data, dict) or data.get("format_version") != BLIND_INDEX_FORMAT_VERSION:
            raise QualityConfigError(f"unsupported blind index format_version: {data.get('format_version')!r}")
        if data.get("algorithm") != "blake2b-128":
            raise QualityConfigError(f"unsupported blind index algorithm: {data.get('algorithm')!r}")
        expected_salt_id = str(data.get("salt_id") or "")
        actual_salt_id = _salt_fingerprint(salt)
        if expected_salt_id != actual_salt_id:
            raise QualityConfigError(
                f"blind index salt mismatch (index salt_id={expected_salt_id!r}, provided={actual_salt_id!r})"
            )
        idx = cls(n=int(data["n"]), min_words=int(data["min_words"]), salt=salt)
        idx.sources = list(data.get("sources") or [])
        idx.conversation_hashes = set(data.get("conversation_hashes") or [])
        idx.prompt_hashes = set(data.get("prompt_hashes") or [])
        for k_str, vals in (data.get("exact_ngrams") or {}).items():
            idx.exact_ngrams[int(k_str)].update(vals)
        for k_str, vals in (data.get("folded_ngrams") or {}).items():
            idx.folded_ngrams[int(k_str)].update(vals)
        return idx

    @classmethod
    def load(cls, path: str | Path, *, salt: str = "") -> BlindDecontamIndex:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, salt=salt)


# --- 3. Karina Issue #2 Pilot Schema & Review Rubric Validator -------------


class RubricFinding(NamedTuple):
    """Single content-minimizing rubric or pilot-metadata finding."""

    code: str
    severity: str  # "error" | "warning"
    field: str | None = None
    review_index: int | None = None


@dataclass(frozen=True)
class PilotRubricConfig:
    """Configurable rules for the RAI SFT Pilot schema and review rubric (Issue #2)."""

    criteria: tuple[str, ...] = DEFAULT_RUBRIC_CRITERIA
    eliminatory_flags: tuple[str, ...] = DEFAULT_ELIMINATORY_FLAGS
    min_score: int = 1
    max_score: int = 5
    accept_min_score: int = 4
    revision_min_score: int = 3
    allowed_licenses: frozenset[str] | None = DEFAULT_PILOT_LICENSES
    allowed_domains: frozenset[str] | None = None
    allowed_sources: frozenset[str] | None = None
    allowed_creation_methods: frozenset[str] | None = None
    allow_fixtures: bool = False
    require_reviews_for_non_pending: bool = True
    conservative_eliminatory: bool = True
    min_reviewers_for_accepted: int = 1


def _pilot_field(record: dict[str, Any], key: str) -> Any:
    """Read a pilot metadata field from either top-level (toolkit format) or `meta` (rai canonical format)."""
    if key in record:
        return record[key]
    meta = record.get("meta")
    if isinstance(meta, dict) and key in meta:
        return meta[key]
    return None


def _extract_eliminatory_set(review: dict[str, Any], allowed_flags: tuple[str, ...]) -> tuple[set[str], bool]:
    """Extract triggered eliminatory flag names from a review object; returns (triggered_set, valid)."""
    raw = review.get("eliminatory_flags")
    if raw is None:
        return set(), True
    allowed = set(allowed_flags)
    if isinstance(raw, list):
        if not all(isinstance(x, str) and x in allowed for x in raw):
            return set(), False
        return set(raw), True
    if isinstance(raw, dict):
        if not all(isinstance(k, str) and k in allowed and isinstance(v, bool) for k, v in raw.items()):
            return set(), False
        return {k for k, v in raw.items() if v}, True
    return set(), False


def _resolve_effective_scores(
    valid_reviews: list[dict[str, Any]],
    criteria: tuple[str, ...],
) -> tuple[dict[str, int], bool]:
    """Compute effective score per criterion and whether a pairwise delta >= 2 tie-breaker is still needed.

    Follows Karina's Issue #2 pilot rule:
    - 1 reviewer: use reviewer's scores.
    - 2 reviewers: if |s1 - s2| >= 2 on any criterion, flag tie-breaker needed; if <= 1, take min(s1, s2).
    - 3+ reviewers: if any review has `is_tiebreaker: True`, use the last tie-breaker's scores;
      otherwise use the floor median per criterion.
    """
    needs_tiebreaker = False
    if len(valid_reviews) == 1:
        scores = valid_reviews[0]["scores"]
        return {c: int(scores[c]) for c in criteria}, False

    if len(valid_reviews) == 2:
        s1, s2 = valid_reviews[0]["scores"], valid_reviews[1]["scores"]
        eff: dict[str, int] = {}
        for c in criteria:
            v1, v2 = int(s1[c]), int(s2[c])
            if abs(v1 - v2) >= 2:
                needs_tiebreaker = True
            eff[c] = min(v1, v2)
        return eff, needs_tiebreaker

    tiebreakers = [r for r in valid_reviews if r.get("is_tiebreaker") is True]
    if tiebreakers:
        tb_scores = tiebreakers[-1]["scores"]
        return {c: int(tb_scores[c]) for c in criteria}, False

    eff = {}
    for c in criteria:
        vals = [int(r["scores"][c]) for r in valid_reviews]
        eff[c] = int(statistics.median_low(vals))
    return eff, False


def validate_pilot_record(
    record: dict[str, Any],
    config: PilotRubricConfig | None = None,
) -> list[RubricFinding]:
    """Validate RAI pilot metadata, license, specialist approval, and Karina Issue #2 review rubric."""
    cfg = config or PilotRubricConfig()
    findings: list[RubricFinding] = []

    required_strings = ("schema_version", "id", "language", "domain", "source", "author", "creation_method")
    for key in required_strings:
        val = _pilot_field(record, key)
        if not isinstance(val, str) or not val.strip():
            findings.append(RubricFinding("PILOT_FIELD_MISSING", "error", field=key))

    # License (accept US `license` or UK `licence`, fail-closed on null/empty).
    raw_lic = record["license"] if "license" in record else _pilot_field(record, "licence")
    if not isinstance(raw_lic, str) or not raw_lic.strip():
        findings.append(RubricFinding("MISSING_OR_NULL_LICENSE", "error", field="license"))
    elif cfg.allowed_licenses is not None and raw_lic.strip() not in cfg.allowed_licenses:
        findings.append(RubricFinding("DISALLOWED_LICENSE", "error", field="license"))

    domain = _pilot_field(record, "domain")
    source = _pilot_field(record, "source")
    creation_method = _pilot_field(record, "creation_method")
    author = _pilot_field(record, "author")

    if not cfg.allow_fixtures and (source == FIXTURE_MARKER or creation_method == FIXTURE_MARKER):
        findings.append(RubricFinding("FIXTURE_RECORD_FORBIDDEN", "error", field="creation_method"))

    if cfg.allowed_domains is not None and isinstance(domain, str) and domain.strip() and domain.strip() not in cfg.allowed_domains:
        findings.append(RubricFinding("DISALLOWED_DOMAIN", "error", field="domain"))
    if cfg.allowed_sources is not None and isinstance(source, str) and source.strip() and source.strip() not in cfg.allowed_sources:
        findings.append(RubricFinding("DISALLOWED_SOURCE", "error", field="source"))
    if (
        cfg.allowed_creation_methods is not None
        and isinstance(creation_method, str)
        and creation_method.strip()
        and creation_method.strip() not in cfg.allowed_creation_methods
    ):
        findings.append(RubricFinding("DISALLOWED_CREATION_METHOD", "error", field="creation_method"))

    req_spec = _pilot_field(record, "requires_specialist")
    if not isinstance(req_spec, bool):
        findings.append(RubricFinding("INVALID_REQUIRES_SPECIALIST", "error", field="requires_specialist"))

    spec_approved = _pilot_field(record, "specialist_approved")
    if spec_approved is not None and not isinstance(spec_approved, bool):
        findings.append(RubricFinding("INVALID_SPECIALIST_APPROVED", "error", field="specialist_approved"))

    status = _pilot_field(record, "review_status")
    if not isinstance(status, str) or status not in VALID_REVIEW_STATUSES:
        findings.append(RubricFinding("INVALID_REVIEW_STATUS", "error", field="review_status"))
        status = None

    if req_spec is True and status == "accepted" and spec_approved is not True:
        findings.append(RubricFinding("SPECIALIST_APPROVAL_MISSING", "error", field="specialist_approved"))

    reviews = _pilot_field(record, "reviews")
    if not isinstance(reviews, list):
        findings.append(RubricFinding("INVALID_REVIEWS_LIST", "error", field="reviews"))
        return findings

    if status is not None and status != "pending" and cfg.require_reviews_for_non_pending and not reviews:
        findings.append(RubricFinding("REVIEWS_REQUIRED", "error", field="reviews"))
        return findings

    seen_reviewers: set[str] = set()
    valid_scored_reviews: list[dict[str, Any]] = []
    review_elims: list[set[str]] = []

    for r_idx, rev in enumerate(reviews):
        if not isinstance(rev, dict):
            findings.append(RubricFinding("REVIEW_NOT_OBJECT", "error", field="reviews", review_index=r_idx))
            continue

        reviewer_id = rev.get("reviewer_id")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            findings.append(RubricFinding("INVALID_REVIEWER_ID", "error", field="reviewer_id", review_index=r_idx))
        else:
            rid_clean = reviewer_id.strip()
            if isinstance(author, str) and author.strip() and rid_clean == author.strip():
                findings.append(RubricFinding("SELF_REVIEW_FORBIDDEN", "error", field="reviewer_id", review_index=r_idx))
            if rid_clean in seen_reviewers:
                findings.append(RubricFinding("DUPLICATE_REVIEWER", "error", field="reviewer_id", review_index=r_idx))
            seen_reviewers.add(rid_clean)

        if "date" in rev and rev["date"] is not None and (not isinstance(rev["date"], str) or not rev["date"].strip()):
            findings.append(RubricFinding("INVALID_REVIEW_DATE", "error", field="date", review_index=r_idx))
        if "comment" in rev and rev["comment"] is not None and not isinstance(rev["comment"], str):
            findings.append(RubricFinding("INVALID_REVIEW_COMMENT", "error", field="comment", review_index=r_idx))

        elim_set, elim_ok = _extract_eliminatory_set(rev, cfg.eliminatory_flags)
        if not elim_ok:
            findings.append(
                RubricFinding("INVALID_ELIMINATORY_FLAGS", "error", field="eliminatory_flags", review_index=r_idx)
            )
        review_elims.append(elim_set)

        scores = rev.get("scores")
        scores_ok = isinstance(scores, dict)
        if scores_ok:
            for c in cfg.criteria:
                val = scores.get(c)
                if not _is_plain_int(val) or not (cfg.min_score <= val <= cfg.max_score):
                    scores_ok = False
                    break
        if not scores_ok:
            findings.append(RubricFinding("INVALID_REVIEW_SCORES", "error", field="scores", review_index=r_idx))
        else:
            valid_scored_reviews.append(rev)

    if status == "accepted" and len(valid_scored_reviews) < cfg.min_reviewers_for_accepted:
        findings.append(RubricFinding("INSUFFICIENT_REVIEWERS", "error", field="reviews"))

    if not valid_scored_reviews:
        return findings

    any_elim = any(bool(s) for s in review_elims)
    all_elim = bool(review_elims) and all(bool(s) for s in review_elims)
    elim_triggered = any_elim if cfg.conservative_eliminatory else all_elim

    if len(review_elims) >= 2 and any_elim and not all_elim:
        findings.append(RubricFinding("ELIMINATORY_DISAGREEMENT", "warning", field="reviews"))

    effective_scores, needs_tiebreaker = _resolve_effective_scores(valid_scored_reviews, cfg.criteria)
    if needs_tiebreaker:
        sev = "error" if status == "accepted" else "warning"
        findings.append(RubricFinding("REVIEWER_DISAGREEMENT_NEEDS_TIEBREAKER", sev, field="reviews"))

    if elim_triggered and status == "accepted":
        findings.append(RubricFinding("ELIMINATORY_FLAG_ACCEPTED", "error", field="review_status"))

    min_eff = min(effective_scores.values())
    if elim_triggered or min_eff < cfg.revision_min_score:
        expected_status = "rejected"
    elif min_eff < cfg.accept_min_score:
        expected_status = "needs_revision"
    else:
        expected_status = "accepted"

    if status is not None and status != "pending" and status != expected_status:
        # Allow a specialist-required item with 4+ scores to sit in `needs_revision` while awaiting specialist.
        awaiting_specialist = req_spec is True and spec_approved is not True and expected_status == "accepted" and status == "needs_revision"
        if not awaiting_specialist:
            findings.append(RubricFinding("REVIEW_STATUS_MISMATCH", "error", field="review_status"))

    return findings


# --- 4. Pure-Python Inter-Annotator Agreement (IAA) ------------------------


def _cohens_kappa(pairs: list[tuple[int, int]], *, categories: Sequence[int], quadratic: bool = False) -> float | None:
    """Compute unweighted or quadratic-weighted Cohen's kappa over paired integer ratings."""
    if not pairs:
        return None
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    if k < 2:
        return None

    matrix = [[0] * k for _ in range(k)]
    for a, b in pairs:
        if a in idx and b in idx:
            matrix[idx[a]][idx[b]] += 1
    n = sum(sum(row) for row in matrix)
    if n == 0:
        return None

    row_p = [sum(matrix[i]) / n for i in range(k)]
    col_p = [sum(matrix[i][j] for i in range(k)) / n for j in range(k)]

    if not quadratic:
        p_o = sum(matrix[i][i] for i in range(k)) / n
        p_e = sum(row_p[i] * col_p[i] for i in range(k))
        if abs(1.0 - p_e) < 1e-12:
            return None
        return round((p_o - p_e) / (1.0 - p_e), 6)

    denom = (k - 1) ** 2
    d_o = 0.0
    d_e = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom
            d_o += w * (matrix[i][j] / n)
            d_e += w * (row_p[i] * col_p[j])
    if abs(d_e) < 1e-12:
        return None
    return round(1.0 - (d_o / d_e), 6)


def _krippendorffs_alpha(units: list[list[int]], *, categories: Sequence[int], ordinal: bool = False) -> float | None:
    """Compute exact Krippendorff's alpha (nominal or ordinal) over variable-rater units (m_u >= 2)."""
    pairable = [u for u in units if len(u) >= 2]
    if not pairable:
        return None

    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    coinc = [[0.0] * k for _ in range(k)]
    for ratings in pairable:
        m_u = len(ratings)
        weight = 1.0 / (m_u - 1)
        for i in range(m_u):
            ci = idx.get(ratings[i])
            if ci is None:
                continue
            for j in range(m_u):
                if i == j:
                    continue
                cj = idx.get(ratings[j])
                if cj is None:
                    continue
                coinc[ci][cj] += weight

    n_c = [sum(coinc[c]) for c in range(k)]
    n_total = sum(n_c)
    if n_total <= 1.0:
        return None

    def delta_sq(c: int, j: int) -> float:
        if c == j:
            return 0.0
        if not ordinal:
            return 1.0
        lo, hi = (c, j) if c < j else (j, c)
        mid_sum = sum(n_c[g] for g in range(lo, hi + 1)) - 0.5 * (n_c[c] + n_c[j])
        return mid_sum * mid_sum

    d_o = 0.0
    d_e = 0.0
    for c in range(k):
        for j in range(k):
            if c == j:
                continue
            d2 = delta_sq(c, j)
            d_o += coinc[c][j] * d2
            d_e += n_c[c] * n_c[j] * d2

    d_o /= n_total
    d_e /= n_total * (n_total - 1.0)
    if abs(d_e) < 1e-12:
        return None
    return round(1.0 - (d_o / d_e), 6)


def compute_iaa(
    records: Iterable[dict[str, Any]],
    *,
    criteria: Sequence[str] = DEFAULT_RUBRIC_CRITERIA,
    eliminatory_flags: Sequence[str] = DEFAULT_ELIMINATORY_FLAGS,
    scale: Sequence[int] = (1, 2, 3, 4, 5),
) -> dict[str, Any]:
    """Compute pilot Inter-Annotator Agreement metrics without echoing any raw conversation text."""
    scale_set = set(scale)
    allowed_elims = tuple(eliminatory_flags)

    per_crit_units: dict[str, list[list[int]]] = {c: [] for c in criteria}
    per_crit_pairs: dict[str, list[tuple[int, int]]] = {c: [] for c in criteria}
    per_crit_escalations: dict[str, list[str]] = {c: [] for c in criteria}
    all_units: list[list[int]] = []
    all_pairs: list[tuple[int, int]] = []

    items_total = 0
    items_reviewed = 0
    items_multi_reviewed = 0
    escalated_ids: set[str] = set()
    elim_disagreement_ids: set[str] = set()

    for idx_rec, rec in enumerate(records):
        items_total += 1
        rec_id = str(_pilot_field(rec, "id") or f"row-{idx_rec + 1}")
        reviews = _pilot_field(rec, "reviews")
        if not isinstance(reviews, list) or not reviews:
            continue
        items_reviewed += 1

        valid_revs = [r for r in reviews if isinstance(r, dict) and isinstance(r.get("scores"), dict)]
        if len(valid_revs) < 2:
            continue
        items_multi_reviewed += 1

        # Eliminatory disagreement across reviewers on this item.
        elims = []
        for rev in valid_revs:
            eset, ok = _extract_eliminatory_set(rev, allowed_elims)
            if ok:
                elims.append(bool(eset))
        if len(elims) >= 2 and any(elims) and not all(elims):
            elim_disagreement_ids.add(rec_id)

        # First two non-tiebreaker reviews define pairwise calibration (Karina's pilot rule).
        primary = [r for r in valid_revs if r.get("is_tiebreaker") is not True]
        pair_revs = primary[:2] if len(primary) >= 2 else valid_revs[:2]

        for c in criteria:
            vals = [int(r["scores"][c]) for r in valid_revs if _is_plain_int(r["scores"].get(c)) and r["scores"][c] in scale_set]
            if len(vals) >= 2:
                per_crit_units[c].append(vals)
                all_units.append(vals)

            p0 = pair_revs[0]["scores"].get(c)
            p1 = pair_revs[1]["scores"].get(c)
            if _is_plain_int(p0) and _is_plain_int(p1) and p0 in scale_set and p1 in scale_set:
                per_crit_pairs[c].append((p0, p1))
                all_pairs.append((p0, p1))
                if abs(p0 - p1) >= 2:
                    per_crit_escalations[c].append(rec_id)
                    escalated_ids.add(rec_id)

    def _summarize(units: list[list[int]], pairs: list[tuple[int, int]], esc_ids: list[str] | None = None) -> dict[str, Any]:
        exact = sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None
        within_one = sum(1 for a, b in pairs if abs(a - b) <= 1) / len(pairs) if pairs else None
        kappa = _cohens_kappa(pairs, categories=scale, quadratic=False)
        kappa_w = _cohens_kappa(pairs, categories=scale, quadratic=True)
        alpha_nom = _krippendorffs_alpha(units, categories=scale, ordinal=False)
        alpha_ord = _krippendorffs_alpha(units, categories=scale, ordinal=True)
        out: dict[str, Any] = {
            "units": len(units),
            "paired_ratings": len(pairs),
            "exact_agreement": round(exact, 6) if exact is not None else None,
            "within_one_agreement": round(within_one, 6) if within_one is not None else None,
            "cohens_kappa": kappa,
            "cohens_kappa_quadratic": kappa_w,
            "krippendorff_alpha_nominal": alpha_nom,
            "krippendorff_alpha_ordinal": alpha_ord,
        }
        if pairs and kappa is None:
            out["note"] = "zero_expected_disagreement"
        if esc_ids is not None:
            out["escalations_delta_ge_2"] = len(esc_ids)
        return out

    return {
        "items_total": items_total,
        "items_reviewed": items_reviewed,
        "items_multi_reviewed": items_multi_reviewed,
        "escalations_delta_ge_2": {
            "count": len(escalated_ids),
            "record_ids": sorted(escalated_ids),
        },
        "eliminatory_disagreements": {
            "count": len(elim_disagreement_ids),
            "record_ids": sorted(elim_disagreement_ids),
        },
        "overall": _summarize(all_units, all_pairs),
        "by_criterion": {
            c: _summarize(per_crit_units[c], per_crit_pairs[c], per_crit_escalations[c])
            for c in criteria
        },
    }


# --- 5. Read-Only, Content-Minimizing SFT JSONL Auditor --------------------


def audit_sft_jsonl(
    train: str | Path,
    evaluation: str | Path | None = None,
    *,
    blind_indexes: Sequence[str | Path] = (),
    blind_salt: str = "",
    messages_key: str = "messages",
    required_fields: Sequence[str] = (),
    strict_three_role: bool = False,
    check_pii: bool = True,
    pii_as_error: bool = False,
    min_diacritic_rate: float | None = 0.01,
    min_diacritic_letters: int = 80,
    near_dedup: bool = False,
    near_dedup_threshold: float = 0.8,
    near_dedup_shingle_n: int = 5,
    near_dedup_num_perm: int = 128,
    near_dedup_num_bands: int = 16,
    decontam_n: int = 13,
    decontam_min_words: int = 6,
    pilot_rubric: PilotRubricConfig | None = None,
    max_findings_per_code: int = MAX_FINDINGS_PER_CODE,
    max_line_bytes: int = MAX_LINE_BYTES,
) -> dict[str, Any]:
    """Read-only, deterministic, content-minimizing SFT dataset audit.

    Never modifies inputs and never echoes raw conversation text, raw PII strings, or
    metadata values into the returned JSON-serializable report.
    """
    train_path = Path(train)
    eval_path = Path(evaluation) if evaluation is not None else None
    if eval_path is not None and train_path.samefile(eval_path):
        raise QualityConfigError("Training and evaluation must be different files.")
    if not messages_key.strip() or any(not f.strip() for f in required_fields):
        raise QualityConfigError("Field names must not be empty.")
    if max_findings_per_code < 0 or max_line_bytes < 1:
        raise QualityConfigError("Findings limit must be >= 0 and line limit >= 1.")

    req_fields = tuple(sorted(set(required_fields)))
    allowed_roles = _VALID_ROLES_THREE if strict_three_role else _VALID_ROLES_EXTENDED

    # Load blind evaluation indexes if provided.
    blind_index: BlindDecontamIndex | None = None
    if blind_indexes:
        for bpath in blind_indexes:
            loaded = BlindDecontamIndex.load(bpath, salt=blind_salt)
            if blind_index is None:
                blind_index = loaded
            else:
                blind_index.merge(loaded)

    # Also build an in-memory 3-tier index from train when `--eval` is provided.
    train_eval_index = BlindDecontamIndex(n=decontam_n, min_words=decontam_min_words) if eval_path is not None else None

    findings: list[dict[str, Any]] = []
    by_code: Counter[str] = Counter()
    severities: Counter[str] = Counter()
    stats: dict[str, Any] = {}
    first_train_conv: dict[str, int] = {}
    first_train_prompt: dict[str, int] = {}
    reviewed_records_for_iaa: list[dict[str, Any]] = []

    def flag(
        split: str,
        line: int,
        code: str,
        severity: str,
        *,
        message_index: int | None = None,
        first_line: int | None = None,
        first_split: str | None = None,
        field: str | None = None,
        count: int | None = None,
        approx_jaccard: float | None = None,
        ngram_len: int | None = None,
        review_index: int | None = None,
    ) -> None:
        by_code[code] += 1
        severities[severity] += 1
        if by_code[code] > max_findings_per_code:
            return
        item: dict[str, Any] = {"split": split, "line": line, "code": code, "severity": severity}
        if message_index is not None:
            item["message_index"] = message_index
        if first_line is not None:
            item["first_line"] = first_line
            item["first_split"] = first_split
        if field is not None:
            item["field"] = field
        if count is not None:
            item["count"] = count
        if approx_jaccard is not None:
            item["approx_jaccard"] = approx_jaccard
        if ngram_len is not None:
            item["ngram_len"] = ngram_len
        if review_index is not None:
            item["review_index"] = review_index
        findings.append(item)

    inputs: list[tuple[str, Path]] = [("train", train_path)]
    if eval_path is not None:
        inputs.append(("eval", eval_path))

    for split, path in inputs:
        counts: Counter[str] = Counter(
            {
                k: 0
                for k in (
                    "lines",
                    "parsed_records",
                    "valid_conversations",
                    "invalid_records",
                    "unique_conversations",
                    "duplicate_records",
                    "prompt_duplicate_records",
                    "near_duplicate_records",
                    "train_overlap_records",
                    "blind_overlap_records",
                    "pii_records",
                    "messages",
                    "characters",
                    "romanian_diacritic_chars",
                    "romanian_cedilla_chars",
                )
            }
        )
        roles: Counter[str] = Counter()
        pii_totals: Counter[str] = Counter({"cnp": 0, "iban": 0, "email": 0, "phone_ro": 0})
        seen_conv: dict[str, int] = {}
        seen_prompt: dict[str, int] = {}
        lsh = (
            MinHashLSH(
                num_perm=near_dedup_num_perm,
                num_bands=near_dedup_num_bands,
                shingle_n=near_dedup_shingle_n,
                threshold=near_dedup_threshold,
            )
            if near_dedup
            else None
        )
        line_by_lsh_id: dict[str, int] = {}

        with path.open("rb") as source:
            for line_no, raw in enumerate(_bounded_lines(source, max_line_bytes), 1):
                counts["lines"] += 1
                errors_before = severities["error"]

                def issue(
                    code: str,
                    severity: str = "error",
                    *,
                    _split: str = split,
                    _line_no: int = line_no,
                    **kwargs: Any,
                ) -> None:
                    flag(_split, _line_no, code, severity, **kwargs)

                if raw is None:
                    issue("LINE_TOO_LARGE")
                    counts["invalid_records"] += 1
                    continue
                try:
                    line = raw.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    issue("INVALID_UTF8")
                    counts["invalid_records"] += 1
                    continue
                if not line.strip():
                    issue("BLANK_LINE")
                    counts["invalid_records"] += 1
                    continue
                try:
                    record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
                    if _has_surrogate(record):
                        raise _StrictJSONError("non-scalar Unicode")
                except (ValueError, RecursionError):
                    issue("INVALID_JSON")
                    counts["invalid_records"] += 1
                    continue

                counts["parsed_records"] += 1
                if not isinstance(record, dict):
                    issue("RECORD_NOT_OBJECT")
                    counts["invalid_records"] += 1
                    continue

                for field in req_fields:
                    if field not in record or not _nonempty(record[field]):
                        issue("REQUIRED_FIELD_MISSING", field=field)

                if pilot_rubric is not None:
                    for rf in validate_pilot_record(record, pilot_rubric):
                        issue(rf.code, rf.severity, field=rf.field, review_index=rf.review_index)

                # Collect reviewed records for IAA without retaining conversation text.
                revs = _pilot_field(record, "reviews")
                if split == "train" and isinstance(revs, list) and revs:
                    reviewed_records_for_iaa.append(
                        {"id": _pilot_field(record, "id") or f"line-{line_no}", "reviews": revs}
                    )

                if "tools" in record and record["tools"] is not None:
                    if strict_three_role:
                        issue("TOOLS_NOT_ALLOWED_IN_THREE_ROLE_MODE", field="tools")
                    elif not isinstance(record["tools"], list):
                        issue("INVALID_TOOLS_LIST", field="tools")

                msgs = record.get(messages_key)
                if not isinstance(msgs, list) or not msgs:
                    issue("MESSAGES_NOT_NONEMPTY_LIST")
                    counts["invalid_records"] += 1
                    continue

                valid_msgs: list[dict[str, Any]] = []
                shape_ok = True
                record_has_pii = False

                for i, msg in enumerate(msgs):
                    if not isinstance(msg, dict):
                        issue("MESSAGE_NOT_OBJECT", message_index=i)
                        shape_ok = False
                        continue
                    role = msg.get("role")
                    content = msg.get("content")
                    tool_calls = msg.get("tool_calls")
                    reasoning = msg.get("reasoning_content")

                    role_ok = isinstance(role, str) and role in allowed_roles
                    if not role_ok:
                        issue("INVALID_ROLE", message_index=i)
                        shape_ok = False

                    if strict_three_role and (tool_calls is not None or reasoning is not None):
                        issue("EXTENDED_MESSAGE_FIELDS_DISALLOWED", message_index=i)
                        shape_ok = False

                    has_tool_calls = isinstance(tool_calls, list) and len(tool_calls) > 0
                    if tool_calls is not None and not isinstance(tool_calls, list):
                        issue("INVALID_TOOL_CALLS", message_index=i)
                        shape_ok = False
                    if reasoning is not None and not isinstance(reasoning, str):
                        issue("INVALID_REASONING_CONTENT", message_index=i)
                        shape_ok = False

                    if content is None and has_tool_calls and not strict_three_role:
                        text_ok = True
                        content_str = ""
                    elif isinstance(content, str) and (bool(content.strip()) or (has_tool_calls and not strict_three_role)):
                        text_ok = True
                        content_str = content
                    else:
                        text_ok = False
                        content_str = ""
                        issue("INVALID_CONTENT", message_index=i)
                        shape_ok = False

                    if not (role_ok and text_ok):
                        continue

                    clean_msg: dict[str, Any] = {"role": role, "content": content_str}
                    if isinstance(reasoning, str):
                        clean_msg["reasoning_content"] = reasoning
                    if isinstance(tool_calls, list):
                        clean_msg["tool_calls"] = tool_calls
                    valid_msgs.append(clean_msg)

                    # Unicode NFC & Romanian cedilla (catches precomposed, decomposed, and stacked stray cedillas).
                    text_pieces = [content_str]
                    if isinstance(reasoning, str) and reasoning:
                        text_pieces.append(reasoning)
                    if isinstance(tool_calls, list) and tool_calls:
                        text_pieces.extend(_iter_string_leaves(tool_calls))
                    for text_piece in text_pieces:
                        if not text_piece:
                            continue
                        if unicodedata.normalize("NFC", text_piece) != text_piece:
                            issue("NON_NFC_TEXT", "warning", message_index=i)
                        if cedilla_count(text_piece) > 0:
                            issue("ROMANIAN_CEDILLA_VARIANT", "warning", message_index=i)
                        if check_pii:
                            pii_hits = detect_pii(text_piece)
                            for pkind, pcount in pii_hits.items():
                                if pcount > 0:
                                    record_has_pii = True
                                    pii_totals[pkind] += pcount
                                    issue(
                                        _PII_CODE_MAP[pkind],
                                        "error" if pii_as_error else "warning",
                                        message_index=i,
                                        count=pcount,
                                    )

                if shape_ok:
                    seq = [m["role"] for m in valid_msgs]
                    if strict_three_role:
                        turns = seq[1:] if seq[0] == "system" else seq
                        if not turns or len(turns) % 2 or any(
                            r != ("user" if j % 2 == 0 else "assistant") for j, r in enumerate(turns)
                        ):
                            issue("INVALID_TURN_SEQUENCE")
                            shape_ok = False
                    else:
                        if "user" not in seq or "assistant" not in seq or seq[-1] != "assistant" or "system" in seq[1:]:
                            issue("INVALID_TURN_SEQUENCE")
                            shape_ok = False

                if severities["error"] > errors_before:
                    counts["invalid_records"] += 1
                if not shape_ok:
                    continue

                counts["valid_conversations"] += 1
                if record_has_pii:
                    counts["pii_records"] += 1

                full_text = _messages_full_text(valid_msgs)
                if min_diacritic_rate is not None:
                    d_count, l_count = diacritic_stats(normalize(full_text))
                    if l_count >= min_diacritic_letters and (d_count / l_count) < min_diacritic_rate:
                        issue("LOW_DIACRITIC_RATE", "warning")

                for m in valid_msgs:
                    roles[m["role"]] += 1
                    counts["messages"] += 1
                    m_pieces = [m["content"]]
                    if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                        m_pieces.append(m["reasoning_content"])
                    if m.get("tool_calls"):
                        m_pieces.extend(_iter_string_leaves(m["tool_calls"]))
                    for piece in m_pieces:
                        counts["characters"] += len(piece)
                        counts["romanian_diacritic_chars"] += sum(ch in RO_DIACRITICS for ch in piece)
                        counts["romanian_cedilla_chars"] += cedilla_count(piece)

                conv_key = conversation_fingerprint(valid_msgs)
                is_exact_dup = conv_key in seen_conv
                if is_exact_dup:
                    counts["duplicate_records"] += 1
                    issue("EXACT_DUPLICATE", "warning", first_split=split, first_line=seen_conv[conv_key])
                else:
                    seen_conv[conv_key] = line_no

                prompt_key = normalized_prompt_fingerprint(valid_msgs)
                if prompt_key in seen_prompt and not is_exact_dup:
                    counts["prompt_duplicate_records"] += 1
                    issue("NORMALIZED_PROMPT_DUPLICATE", "warning", first_split=split, first_line=seen_prompt[prompt_key])
                elif prompt_key not in seen_prompt:
                    seen_prompt[prompt_key] = line_no

                if lsh is not None:
                    lsh_id = f"{split}:{line_no}"
                    line_by_lsh_id[lsh_id] = line_no
                    near_hits = lsh.add(lsh_id, full_text)
                    if near_hits and not is_exact_dup:
                        counts["near_duplicate_records"] += 1
                        best = max(near_hits, key=lambda h: h.approx_jaccard)
                        issue(
                            "NEAR_DUPLICATE",
                            "warning",
                            first_split=split,
                            first_line=line_by_lsh_id[best.first_id],
                            approx_jaccard=best.approx_jaccard,
                        )

                # Cross-split overlap against explicit --eval split
                if split == "train":
                    first_train_conv.setdefault(conv_key, line_no)
                    first_train_prompt.setdefault(prompt_key, line_no)
                    if train_eval_index is not None:
                        train_eval_index.add_conversation(valid_msgs)
                elif split == "eval":
                    overlap_found = False
                    if conv_key in first_train_conv:
                        overlap_found = True
                        issue("TRAIN_EVAL_EXACT_OVERLAP", first_split="train", first_line=first_train_conv[conv_key])
                    elif prompt_key in first_train_prompt:
                        overlap_found = True
                        issue("TRAIN_EVAL_PROMPT_OVERLAP", first_split="train", first_line=first_train_prompt[prompt_key])
                    elif train_eval_index is not None:
                        for oh in train_eval_index.check_text(full_text):
                            overlap_found = True
                            code = "TRAIN_EVAL_NGRAM_EXACT_OVERLAP" if oh.tier == "ngram_exact" else "TRAIN_EVAL_NGRAM_FOLDED_OVERLAP"
                            issue(code, "error", ngram_len=oh.ngram_len)
                    if overlap_found:
                        counts["train_overlap_records"] += 1

                # Blind index contamination check (applies to train split)
                if split == "train" and blind_index is not None:
                    b_hits = blind_index.check_messages(valid_msgs)
                    if b_hits:
                        counts["blind_overlap_records"] += 1
                        for bh in b_hits:
                            code_map = {
                                "exact_conversation": "BLIND_EVAL_EXACT_OVERLAP",
                                "normalized_prompt": "BLIND_EVAL_PROMPT_OVERLAP",
                                "ngram_exact": "BLIND_EVAL_NGRAM_EXACT_OVERLAP",
                                "ngram_folded": "BLIND_EVAL_NGRAM_FOLDED_OVERLAP",
                            }
                            issue(code_map[bh.tier], "error", ngram_len=bh.ngram_len)

        if counts["lines"] == 0:
            flag(split, 0, "EMPTY_FILE", "error")
        counts["unique_conversations"] = len(seen_conv)
        stats[split] = {
            **dict(counts),
            "messages_by_role": dict(sorted(roles.items())),
            "pii_counts": dict(sorted(pii_totals.items())),
        }

    retained = Counter(f["code"] for f in findings)
    omitted = by_code - retained

    coverage: dict[str, Any] = {"train": None, "eval": None}
    overlap_status = "disabled"
    if eval_path is not None:
        for split_name, s in stats.items():
            coverage[split_name] = {
                "records": s["lines"],
                "comparable": s["valid_conversations"],
                "uncompared": s["lines"] - s["valid_conversations"],
            }
        overlap_status = (
            "complete" if all(c["comparable"] and not c["uncompared"] for c in coverage.values()) else "incomplete"
        )
    elif blind_index is not None:
        t_stat = stats["train"]
        coverage["train"] = {
            "records": t_stat["lines"],
            "comparable": t_stat["valid_conversations"],
            "uncompared": t_stat["lines"] - t_stat["valid_conversations"],
        }
        overlap_status = "complete" if (coverage["train"]["comparable"] and not coverage["train"]["uncompared"]) else "incomplete"

    report: dict[str, Any] = {
        "report_version": 3,
        "tool_version": TOOLKIT_QUALITY_VERSION,
        "config": {
            "messages_key": messages_key,
            "required_fields": list(req_fields),
            "strict_three_role": strict_three_role,
            "check_pii": check_pii,
            "pii_as_error": pii_as_error,
            "near_dedup": near_dedup,
            "near_dedup_threshold": near_dedup_threshold if near_dedup else None,
            "decontam_n": decontam_n,
            "decontam_min_words": decontam_min_words,
            "pilot_rubric_enabled": pilot_rubric is not None,
            "blind_index_count": len(blind_indexes),
            "max_findings_per_code": max_findings_per_code,
            "max_line_bytes": max_line_bytes,
            "unicode_database_version": unicodedata.unidata_version,
            "cross_split_checked": eval_path is not None,
        },
        "overlap_check": {
            "status": overlap_status,
            "scope": "exact_prompt_and_ngram_folded",
            "certifies_contamination_free": False,
            "blind_sources": blind_index.sources if blind_index is not None else [],
            **coverage,
        },
        "splits": stats,
        "summary": {
            "errors": severities["error"],
            "warnings": severities["warning"],
            "by_code": dict(sorted(by_code.items())),
        },
        "findings_retention": {
            "max_per_code": max_findings_per_code,
            "truncated": bool(omitted),
            "retained": len(findings),
            "omitted": sum(omitted.values()),
            "retained_by_code": dict(sorted(retained.items())),
            "omitted_by_code": dict(sorted(omitted.items())),
        },
        "findings": findings,
    }

    if reviewed_records_for_iaa:
        criteria = pilot_rubric.criteria if pilot_rubric is not None else DEFAULT_RUBRIC_CRITERIA
        elims = pilot_rubric.eliminatory_flags if pilot_rubric is not None else DEFAULT_ELIMINATORY_FLAGS
        report["iaa"] = compute_iaa(reviewed_records_for_iaa, criteria=criteria, eliminatory_flags=elims)

    return report
