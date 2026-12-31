"""The document stream every arm of one experiment trains on (roadmap S7, provisional version).

`build_stream` interleaves the configured sources so that every prefix of the stream keeps the configured
shares, measured in tokens of one reference tokenizer, and writes the documents (text, not tokens) to
parquet. Each vocabulary arm then tokenizes the same files (rai.shards), so arms differ in tokens, not
text. Documents that contain a tokenizer held-out text are dropped. A source shorter than its target is
repeated, each pass in a fresh shuffle-buffer order, up to `max_passes`; past that the build fails rather
than reweighting silently.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import random
import shutil
from array import array
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rai.manifest import (
    config_record,
    file_sha256,
    files_record,
    rel_path,
    run_record,
    upstream_record,
    write_manifest,
)
from rai.mix import load_licence_register
from rai.restore import Restorer, build_restorer, restore_safe
from rai.text import diacritic_letter_counts
from rai.tokenization import encode_raw_batch
from rai.tokenizer_sample import (
    HeldoutError,
    HeldoutExcluder,
    expand_each,
    heldout_texts,
    iter_docs,
    sibling_manifest,
)

ENCODE_BATCH = 1000
ROWS_PER_FILE = 100_000
SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("pass", pa.int32()), ("text", pa.string())])
_DROPPED = -1
_FORK_EXCLUDER: HeldoutExcluder | None = None
_VALID_DIACRITIC_POLICIES = frozenset({"keep", "drop", "restore"})
_VALID_RESTORER_EXACT = frozenset({"identity", "upb", "ro-diacritics"})
_VALID_RESTORER_PREFIXES = ("char:", "tagger:", "seq2seq:")


class StreamError(ValueError):
    pass


def _check_batch_fork(texts: list[str]) -> list[bool]:
    assert _FORK_EXCLUDER is not None
    ex = _FORK_EXCLUDER
    return [ex(t) for t in texts]


def _check_texts(texts: list[str], excluder: HeldoutExcluder, pool, workers: int) -> list[bool]:
    if pool is None or len(texts) < workers * 4:
        return [excluder(t) for t in texts]
    step = (len(texts) + workers - 1) // workers
    chunks = [texts[i : i + step] for i in range(0, len(texts), step)]
    return [hit for part in pool.map(_check_batch_fork, chunks) for hit in part]


def _is_nearly_diacritic_free(text: str, metadata: dict | None) -> bool:
    if metadata and "nearly_diacritic_free" in metadata:
        return bool(metadata["nearly_diacritic_free"])
    counts, n = diacritic_letter_counts(text)
    return n >= 200 and (sum(counts.values()) / n) < 0.005


def _select_restore_bucket(doc_id: str, fraction: float) -> bool:
    if fraction >= 1.0:
        return True
    if fraction <= 0.0:
        return False
    bucket = int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest(), "big") / (1 << 64)
    return bucket < fraction


def _matches_selector(metadata: dict | None, selector: dict | None) -> bool:
    if not selector:
        return True
    md = metadata or {}
    return all(md.get(k) == v for k, v in selector.items())


class _Source:
    """One source's documents with their reference-token counts (+1 for the EOS the shards add), pass by
    pass. Held-out matching and counting run on pass 0; later passes reuse the per-position results, which
    are stable because iter_docs reads files in sorted order."""

    def __init__(
        self,
        name: str,
        paths: list[str],
        tok: Tokenizer,
        excluder: HeldoutExcluder,
        seed: int,
        buffer: int,
        max_passes: int,
        pool=None,
        workers: int = 1,
        *,
        diacritic_policy: str = "keep",
        restore_fraction: float = 1.0,
        restorer_spec: str = "identity",
        selector: dict | None = None,
    ):
        self.name, self.paths, self.tok, self.excluder = name, paths, tok, excluder
        self.seed, self.buffer, self.max_passes = seed, buffer, max_passes
        self.pool, self.workers = pool, workers
        self.diacritic_policy = diacritic_policy
        self.restore_fraction = restore_fraction
        self.restorer_spec = restorer_spec
        self._restorer: Restorer | None = None
        self.selector = selector
        self.counts = array("q")  # per document position: reference tokens, or _DROPPED
        self.heldout_dropped = 0
        self.diacritic_dropped = 0
        self.diacritic_restored = 0
        self.selector_dropped = 0

    def _get_restorer(self) -> Restorer:
        if self._restorer is None:
            self._restorer = build_restorer(self.restorer_spec)
        return self._restorer

    def _transform_doc(self, doc_id: str, text: str, metadata: dict | None, count_stats: bool) -> str | None:
        if self.selector and not _matches_selector(metadata, self.selector):
            if count_stats:
                self.selector_dropped += 1
            return None
        if self.diacritic_policy == "keep":
            return text
        if not _is_nearly_diacritic_free(text, metadata):
            return text
        if self.diacritic_policy == "drop":
            if count_stats:
                self.diacritic_dropped += 1
            return None
        if self.diacritic_policy == "restore":
            if _select_restore_bucket(doc_id, self.restore_fraction):
                inv, _ = restore_safe(self._get_restorer(), text)
                if count_stats:
                    self.diacritic_restored += 1
                return inv.text
            return text
        raise StreamError(f"unknown diacritic_policy: {self.diacritic_policy!r}")

    def _pass(self, p: int) -> Iterator[tuple[str, str, int]]:
        docs = iter_docs(self.paths)
        batch_size = ENCODE_BATCH * self.workers if (p == 0 and self.pool is not None) else ENCODE_BATCH
        pos = 0
        while raw_batch := list(islice(docs, batch_size)):
            if p == 0:
                # Check held-out exclusion on raw d.text BEFORE any diacritic restoration or filtering
                # so restored text can never evade held-out detection (X4 leakage guard).
                ho_flags = _check_texts([d.text for d in raw_batch], self.excluder, self.pool, self.workers)
                batch: list[tuple[str, str | None]] = []
                for d, is_ho in zip(raw_batch, ho_flags, strict=True):
                    if is_ho:
                        self.heldout_dropped += 1
                        batch.append((d.id, None))
                    else:
                        md = getattr(d, "metadata", None)
                        t = self._transform_doc(d.id, d.text, md, count_stats=True)
                        batch.append((d.id, t))
                del raw_batch
                kept_texts = [t for _, t in batch if t is not None]
                lengths = iter(len(ids) + 1 for ids in encode_raw_batch(self.tok, kept_texts)) if kept_texts else iter(())
                self.counts.extend(_DROPPED if t is None else next(lengths) for _, t in batch)
                for doc_id, text in batch:
                    n = self.counts[pos]
                    pos += 1
                    if n != _DROPPED and text is not None:
                        yield doc_id, text, n
            else:
                for d in raw_batch:
                    n = self.counts[pos]
                    pos += 1
                    if n == _DROPPED:
                        continue
                    md = getattr(d, "metadata", None)
                    t = self._transform_doc(d.id, d.text, md, count_stats=False)
                    if t is not None:
                        yield d.id, t, n
                del raw_batch

    def __iter__(self) -> Iterator[tuple[str, str, int, int]]:
        for p in range(self.max_passes):
            rng = random.Random(f"{self.seed}:{self.name}:{p}")
            buf: list[tuple[str, str, int]] = []
            for item in self._pass(p):
                if len(buf) < self.buffer:
                    buf.append(item)
                    continue
                j = rng.randrange(self.buffer)
                yield (*buf[j], p)
                buf[j] = item
            rng.shuffle(buf)
            for doc_id, text, n in buf:
                yield doc_id, text, n, p


def _input_provenance(paths: list[str], source_cfg: dict) -> dict[str, dict]:
    """Per-file sha256 plus sibling manifest.json provenance (dataset, dataset_revision, licence, verified)."""
    out = {}
    for p in paths:
        m = sibling_manifest(p) or {}
        rec = {
            "sha256": file_sha256(p),
            "dataset": m.get("dataset") or m.get("source"),
            "dataset_revision": m.get("dataset_revision"),
            "licence": m.get("licence") or source_cfg.get("licence", "per source, see ADR 0001"),
            "verified": bool(m.get("verified", source_cfg.get("verified", False))),
        }
        sib = Path(p).parent / "manifest.json"
        if sib.is_file():
            rec["manifest"] = upstream_record(sib)
        out[rel_path(p)] = rec
    return out


def _is_valid_restorer_spec(spec: str) -> bool:
    if spec in _VALID_RESTORER_EXACT:
        return True
    return any(spec.startswith(prefix) and len(spec) > len(prefix) for prefix in _VALID_RESTORER_PREFIXES)


def _validate(cfg: dict, *, release: bool = False) -> None:
    if not cfg.get("sources"):
        raise StreamError("config must define at least one source")
    shares = [float(s["share"]) for s in cfg["sources"].values()]
    if any(not 0 < s <= 1 for s in shares) or abs(sum(shares) - 1) > 1e-6:
        raise StreamError(f"source shares must be in (0, 1] and sum to 1, got {shares}")
    if (
        float(cfg["total_reference_tokens"]) <= 0
        or int(cfg["max_passes"]) < 1
        or int(cfg["shuffle_buffer_docs"]) < 1
    ):
        raise StreamError("total_reference_tokens, max_passes and shuffle_buffer_docs must be positive")
    if "heldout_files" in cfg and not isinstance(cfg["heldout_files"], list):
        raise StreamError("heldout_files must be a list of file paths")
    register = load_licence_register() if release else {}
    for name, s in cfg["sources"].items():
        policy = str(s.get("diacritic_policy", "keep"))
        if policy not in _VALID_DIACRITIC_POLICIES:
            raise StreamError(f"source {name!r}: unknown diacritic_policy {policy!r}")
        if "restore_fraction" in s:
            frac = float(s["restore_fraction"])
            if not (0.0 <= frac <= 1.0):
                raise StreamError(f"source {name!r}: restore_fraction must be in [0, 1], got {frac}")
        if policy == "restore" or "restorer" in s:
            spec = str(s.get("restorer", "identity"))
            if not _is_valid_restorer_spec(spec):
                raise StreamError(
                    f"source {name!r}: invalid restorer spec {spec!r}; expected 'identity', 'upb', "
                    "'char:<dir>', 'tagger:<model_id>', or 'seq2seq:<model_id>'"
                )
        if release:
            if not s.get("verified", False):
                raise StreamError(f"source {name!r}: licence not verified in config (required under --release)")
            if name in register and not register[name].get("verified", False):
                raise StreamError(
                    f"source {name!r}: licence not verified in docs/inventory/licences.yaml (required under --release)"
                )


def build_stream(
    cfg: dict,
    out: Path,
    cfg_path: Path | None = None,
    workers: int = 1,
    *,
    release: bool = False,
) -> dict:
    """Write out/stream-NNNNN.parquet (id, source, pass, text in emission order) and out/manifest.json.

    The next document comes from the source furthest below its share of everything emitted so far (ties in
    config order); a source stops at share × total_reference_tokens. Raises StreamError when a source runs
    out after max_passes or a pattern matches no files, HeldoutError for a bad held-out directory. Writes
    to out.tmp/ and renames it atomically, cleaning up out.tmp/ on any error.
    """
    global _FORK_EXCLUDER
    if workers < 1:
        raise StreamError(f"workers must be >= 1, got {workers}")
    _validate(cfg, release=release)
    out = Path(out)
    seed, total = int(cfg["seed"]), float(cfg["total_reference_tokens"])
    ref_dir = Path(cfg["reference_tokenizer"])
    names = list(cfg["sources"])
    expanded: dict[str, list[str]] = {}
    for n in names:
        try:
            expanded[n] = expand_each(list(cfg["sources"][n]["paths"]))
        except FileNotFoundError as e:
            raise StreamError(f"{n}: {e}") from e
    texts, heldout_record = heldout_texts(cfg["heldout"])
    extra_heldout_files = cfg.get("heldout_files") or []
    if extra_heldout_files:
        extra_record: dict[str, str] = {}
        for hp in extra_heldout_files:
            hp_path = Path(hp)
            if not hp_path.is_file():
                raise HeldoutError(f"heldout_files entry not found: {hp}")
            texts.extend(doc.text for doc in iter_docs([str(hp_path)]))
            extra_record[rel_path(hp_path)] = file_sha256(hp_path)
        heldout_record["extra_files"] = extra_record
    excluder = HeldoutExcluder(texts)

    pool = None
    if workers > 1 and "fork" in mp.get_all_start_methods():
        # Fork BEFORE loading the Rust tokenizer or reading Parquet files so workers inherit
        # the read-only excluder via copy-on-write from a single-threaded process.
        _FORK_EXCLUDER = excluder
        pool = mp.get_context("fork").Pool(workers)

    tmp = out.with_name(out.name + ".tmp")
    try:
        tok = Tokenizer.from_file(str(ref_dir / "tokenizer.json"))
        share = {n: float(cfg["sources"][n]["share"]) for n in names}
        target = {n: share[n] * total for n in names}
        sources = {
            n: _Source(
                n,
                expanded[n],
                tok,
                excluder,
                seed,
                int(cfg["shuffle_buffer_docs"]),
                int(cfg["max_passes"]),
                pool=pool,
                workers=workers if pool is not None else 1,
                diacritic_policy=str(cfg["sources"][n].get("diacritic_policy", "keep")),
                restore_fraction=float(cfg["sources"][n].get("restore_fraction", 1.0)),
                restorer_spec=str(cfg["sources"][n].get("restorer", "identity")),
                selector=cfg["sources"][n].get("selector"),
            )
            for n in names
        }
        iters = {n: iter(sources[n]) for n in names}
        stats = {n: {"docs": 0, "chars": 0, "reference_tokens": 0, "passes_used": 0} for n in names}

        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        rows: dict[str, list] = {k: [] for k in SCHEMA.names}
        files: list[str] = []

        def flush() -> None:
            if rows["id"]:
                name = f"stream-{len(files):05d}.parquet"
                pq.write_table(pa.table(rows, schema=SCHEMA), tmp / name)
                files.append(name)
                for v in rows.values():
                    v.clear()

        emitted_total = 0
        while active := [n for n in names if stats[n]["reference_tokens"] < target[n]]:
            n = max(active, key=lambda s: (share[s] * emitted_total - stats[s]["reference_tokens"], -names.index(s)))
            item = next(iters[n], None)
            if item is None:
                have = stats[n]["reference_tokens"]
                raise StreamError(f"{n}: {have} of {target[n]:.0f} reference tokens after {cfg['max_passes']} passes")
            doc_id, text, ntok, p = item
            s = stats[n]
            s["docs"] += 1
            s["chars"] += len(text)
            s["reference_tokens"] += ntok
            s["passes_used"] = max(s["passes_used"], p + 1)
            emitted_total += ntok
            rows["id"].append(doc_id)
            rows["source"].append(n)
            rows["pass"].append(p)
            rows["text"].append(text)
            if len(rows["id"]) >= ROWS_PER_FILE:
                flush()
        flush()

        for n in names:
            stats[n]["heldout_dropped"] = sources[n].heldout_dropped
            if sources[n].diacritic_policy != "keep":
                stats[n]["diacritic_policy"] = sources[n].diacritic_policy
                stats[n]["diacritic_dropped"] = sources[n].diacritic_dropped
                stats[n]["diacritic_restored"] = sources[n].diacritic_restored
            if sources[n].selector:
                stats[n]["selector_dropped"] = sources[n].selector_dropped
            stats[n]["target_reference_tokens"] = target[n]
            stats[n]["realised_share"] = stats[n]["reference_tokens"] / emitted_total
            stats[n]["inputs"] = _input_provenance(expanded[n], cfg["sources"][n])
        inputs = [f for n in names for f in expanded[n]]
        manifest = {
            "run": run_record(config=config_record(cfg_path) if cfg_path else {"resolved": cfg}, seed=seed),
            "reference_tokenizer": {"path": rel_path(ref_dir), "tokenizer_sha256": file_sha256(ref_dir / "tokenizer.json")},
            "reference_tokens": emitted_total,
            "sources": stats,
            "heldout": heldout_record,
            "inputs": files_record(inputs),
            "files": {f: file_sha256(tmp / f) for f in files},
        }
        write_manifest(tmp / "manifest.json", manifest)
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        if pool is not None:
            pool.close()
            pool.join()
            _FORK_EXCLUDER = None
