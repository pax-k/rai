"""Romanian data pipeline (ADR 0001), built on datatrove.

Stages, in order:
  prepare  per source: read -> standard metadata (with canonical URL and domain) -> normalise -> mask CNPs
           -> language ID -> diacritic and lexical signals
  dedup    MinHash across ALL sources together, before any quality filtering
  filter   line filter -> FineWeb-2-style heuristics -> decontamination against the eval sets
           -> PII masking; diacritics are not a cut
  cap      per-domain cap on the filtered text (filtered/ -> capped/)
  overlap  cross-source overlap report (experiment 1)

    uv run python data/pipeline.py configs/sample.yaml
    uv run python data/pipeline.py configs/sample.yaml --stages dedup filter cap overlap

Every stage writes Parquet under output_dir; rerunning skips completed tasks. After each stage succeeds,
output_dir/manifests/<stage>.json records the commit, config, inputs and environment, and names the
previous stage's manifest (spec 002).
Swap LocalPipelineExecutor for SlurmPipelineExecutor to run at full scale.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.dedup import (
    MinhashConfig,
    MinhashDedupBuckets,
    MinhashDedupCluster,
    MinhashDedupFilter,
    MinhashDedupSignature,
)
from datatrove.pipeline.filters import (
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
)
from datatrove.pipeline.formatters import PIIFormatter
from datatrove.pipeline.readers import (
    HuggingFaceDatasetReader,
    JsonlReader,
    ParquetReader,
)
from datatrove.pipeline.writers import ParquetWriter
from datatrove.utils.hashing import HashConfig
from datatrove.utils.typeshelper import Languages

from rai.io import iter_items
from rai.manifest import (
    config_record,
    files_record,
    hub_dataset_revision,
    rel_path,
    run_record,
    upstream_record,
    write_manifest,
)
from rai.steps import (
    RO_STOP_WORDS,
    Decontaminator,
    DiacriticAnnotator,
    DomainCap,
    LegalBoilerplateStripper,
    LexicalAnnotator,
    LineFilter,
    ParagraphDeduplicator,
    RomanianNormalizer,
    RomanianPIIMasker,
    StandardMetadata,
)

LANG = Languages.romanian__latn  # "ron_Latn"

_ALLOWED_TOP_KEYS = frozenset({
    "output_dir",
    "workers",
    "seed",
    "lid",
    "diacritics",
    "lexical",
    "dedup",
    "paragraph_dedup",
    "legal_boilerplate",
    "line_filter",
    "filters",
    "decontamination",
    "domain_cap",
    "sources",
})
_ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "lid": frozenset({"enabled", "backend", "threshold"}),
    "diacritics": frozenset({"threshold", "min_letters"}),
    "lexical": frozenset({"max_ratio", "min_words", "punct_threshold", "punct_min_chars"}),
    "dedup": frozenset({"tasks", "num_buckets", "hashes_per_bucket", "n_grams"}),
    "paragraph_dedup": frozenset({"enabled", "min_paragraph_chars", "min_doc_chars"}),
    "legal_boilerplate": frozenset({"enabled", "substrings", "sources"}),
    "line_filter": frozenset({"enabled", "min_chars", "max_nonletter", "boilerplate_max_chars", "min_doc_chars"}),
    "filters": frozenset({"tasks", "fineweb_quality", "gopher_quality"}),
    "decontamination": frozenset({"paths", "text_keys", "n", "min_words", "diacritic_folded"}),
    "domain_cap": frozenset({"max_share", "max_chars", "exempt_sources", "tasks"}),
}
_ALLOWED_SOURCE_COMMON = frozenset({"name", "kind", "enabled", "limit", "text_key", "tasks"})
_ALLOWED_SOURCE_BY_KIND: dict[str, frozenset[str]] = {
    "hf": _ALLOWED_SOURCE_COMMON | frozenset({"dataset", "options", "shuffle_files"}),
    "parquet": _ALLOWED_SOURCE_COMMON | frozenset({"path", "glob"}),
    "jsonl": _ALLOWED_SOURCE_COMMON | frozenset({"path", "glob"}),
}


def validate_config(cfg: dict) -> None:
    """Fail fast on unknown or misplaced pipeline config keys."""
    if not isinstance(cfg, dict):
        raise ValueError("pipeline config must be a YAML mapping")
    errors: list[str] = []
    unknown_top = sorted(set(cfg) - _ALLOWED_TOP_KEYS)
    if unknown_top:
        errors.append(f"unknown top-level config key(s): {unknown_top}")
    if not cfg.get("output_dir"):
        errors.append("missing required key: output_dir")
    sources = cfg.get("sources")
    if not isinstance(sources, list) or not sources:
        errors.append("sources must be a non-empty list")
    for sec, allowed in _ALLOWED_SECTION_KEYS.items():
        val = cfg.get(sec)
        if val is None:
            continue
        if not isinstance(val, dict):
            errors.append(f"section {sec!r} must be a mapping")
            continue
        unknown = sorted(set(val) - allowed)
        if unknown:
            errors.append(f"section {sec!r} has unknown key(s): {unknown}")
    if isinstance(sources, list):
        for i, src in enumerate(sources):
            if not isinstance(src, dict):
                errors.append(f"sources[{i}] must be a mapping")
                continue
            label = f"sources[{i}] ({src.get('name', '?')})"
            kind = src.get("kind")
            if not src.get("name"):
                errors.append(f"{label}: missing required key 'name'")
            if kind not in _ALLOWED_SOURCE_BY_KIND:
                errors.append(f"{label}: unknown or missing kind {kind!r}")
                continue
            unknown_src = sorted(set(src) - _ALLOWED_SOURCE_BY_KIND[kind])
            if unknown_src:
                errors.append(f"{label}: unknown key(s) {unknown_src}")
            if "limit" in src and (isinstance(src["limit"], bool) or not isinstance(src["limit"], int)):
                errors.append(f"{label}: limit must be an integer (use -1 for unlimited), got {src['limit']!r}")
            if kind == "hf":
                if not src.get("dataset"):
                    errors.append(f"{label}: kind='hf' requires 'dataset'")
                if "options" in src and not isinstance(src["options"], dict):
                    errors.append(f"{label}: 'options' must be a mapping")
            elif not src.get("path"):
                errors.append(f"{label}: kind={kind!r} requires 'path'")
    if errors:
        raise ValueError("invalid pipeline config:\n  " + "\n  ".join(errors))


def make_reader(src: dict):
    meta = {"source": src["name"]}
    common = {"limit": src.get("limit", -1), "text_key": src.get("text_key", "text"), "default_metadata": meta}
    kind = src["kind"]
    if kind == "hf":
        return HuggingFaceDatasetReader(
            src["dataset"], dataset_options=src.get("options", {}), streaming=True,
            shuffle_files=src.get("shuffle_files", False), **common
        )
    if kind == "parquet":
        return ParquetReader(src["path"], glob_pattern=src.get("glob"), **common)
    if kind == "jsonl":
        return JsonlReader(src["path"], glob_pattern=src.get("glob"), **common)
    raise ValueError(f"unknown source kind {kind!r}")


def stage_prepare(cfg: dict, out: Path) -> None:
    lid = cfg.get("lid", {})
    lb = cfg.get("legal_boilerplate", {})
    for src in cfg["sources"]:
        if not src.get("enabled", True):
            print(f"skip disabled source {src['name']}")
            continue
        steps = [make_reader(src), StandardMetadata(), RomanianNormalizer()]
        if lb.get("enabled", False):
            lb_opts = {k: v for k, v in lb.items() if k != "enabled"}
            steps.append(LegalBoilerplateStripper(**lb_opts))
        steps.append(RomanianPIIMasker())
        if lid.get("enabled", True):
            steps.append(
                LanguageFilter(
                    languages=[LANG],
                    language_threshold=lid.get("threshold", 0.65),
                    backend=lid.get("backend", "glotlid"),
                    exclusion_writer=ParquetWriter(str(out / "removed/lid" / src["name"])),
                )
            )
        steps += [
            DiacriticAnnotator(**cfg.get("diacritics", {})),
            LexicalAnnotator(**cfg.get("lexical", {})),
            ParquetWriter(str(out / "prepared"), output_filename=f"{src['name']}_${{rank}}.parquet"),
        ]
        LocalPipelineExecutor(
            steps,
            tasks=src.get("tasks", 1),
            workers=cfg.get("workers", -1),
            logging_dir=str(out / "logs/prepare" / src["name"]),
        ).run()


def stage_dedup(cfg: dict, out: Path) -> None:
    d = cfg.get("dedup", {})
    mh = MinhashConfig(
        hash_config=HashConfig(precision=64),
        num_buckets=d.get("num_buckets", 14),
        hashes_per_bucket=d.get("hashes_per_bucket", 8),
        n_grams=d.get("n_grams", 5),
    )
    tasks = d.get("tasks", 4)
    workers = cfg.get("workers", -1)
    mh_dir = out / "minhash"
    pd = cfg.get("paragraph_dedup", {})
    if pd.get("enabled", False):
        pd_opts = {k: v for k, v in pd.items() if k != "enabled"}
        LocalPipelineExecutor(
            [
                ParquetReader(str(out / "prepared"), glob_pattern="*.parquet"),
                ParagraphDeduplicator(**pd_opts),
                ParquetWriter(str(out / "para_deduped")),
            ],
            tasks=1,
            workers=1,
            logging_dir=str(out / "logs/para_dedup"),
        ).run()
        dedup_in = out / "para_deduped"
    else:
        dedup_in = out / "prepared"

    def reader():
        return ParquetReader(str(dedup_in), glob_pattern="*.parquet")

    sigs = LocalPipelineExecutor(
        [reader(), MinhashDedupSignature(str(mh_dir / "signatures"), config=mh, language=LANG)],
        tasks=tasks, workers=workers, logging_dir=str(out / "logs/minhash/signatures"),
    )
    buckets = LocalPipelineExecutor(
        [MinhashDedupBuckets(str(mh_dir / "signatures"), str(mh_dir / "buckets"), config=mh)],
        tasks=mh.num_buckets, workers=workers, logging_dir=str(out / "logs/minhash/buckets"), depends=sigs,
    )
    clusters = LocalPipelineExecutor(
        [MinhashDedupCluster(str(mh_dir / "buckets"), str(mh_dir / "remove_ids"), config=mh,
                             save_cluster_id=True, save_cluster_size=True)],
        tasks=1, logging_dir=str(out / "logs/minhash/clusters"), depends=buckets,
    )
    LocalPipelineExecutor(
        [
            reader(),
            MinhashDedupFilter(
                str(mh_dir / "remove_ids"),
                exclusion_writer=ParquetWriter(str(out / "removed/dedup")),
                load_cluster_ids=True,
                load_cluster_sizes=True,  # kept for rehydration when mixing
            ),
            ParquetWriter(str(out / "deduped")),
        ],
        tasks=tasks, workers=workers, logging_dir=str(out / "logs/minhash/filter"), depends=clusters,
    ).run()


def stage_filter(cfg: dict, out: Path) -> None:
    f = cfg.get("filters", {})
    rm = out / "removed"
    steps = [ParquetReader(str(out / "deduped"), glob_pattern="*.parquet")]
    lines = cfg.get("line_filter", {})
    if lines.get("enabled", True):
        opts = {k: v for k, v in lines.items() if k != "enabled"}
        steps.append(LineFilter(exclusion_writer=ParquetWriter(str(rm / "lines")), **opts))
    steps += [
        GopherRepetitionFilter(language=LANG, exclusion_writer=ParquetWriter(str(rm / "gopher_rep"))),
        FineWebQualityFilter(language=LANG, exclusion_writer=ParquetWriter(str(rm / "fineweb_qual")),
                             **f.get("fineweb_quality", {})),
        GopherQualityFilter(language=LANG, stop_words=RO_STOP_WORDS,
                            exclusion_writer=ParquetWriter(str(rm / "gopher_qual")),
                            **f.get("gopher_quality", {})),
        # No C4 bad-word filter: it removes medical and legal text (ADR 0001).
    ]
    dc = cfg.get("decontamination", {})
    if dc.get("paths"):
        deco = Decontaminator(
            iter_items(dc["paths"], dc.get("text_keys")),
            n=dc.get("n", 13),
            min_words=dc.get("min_words", 6),
            diacritic_folded=dc.get("diacritic_folded", True),
            exclusion_writer=ParquetWriter(str(rm / "decontamination")),
        )
        if not deco.ngrams:
            raise SystemExit(f"decontamination: no word sequences from {dc['paths']}; check paths and text_keys")
        print(f"decontamination: {deco.items:,} items, {deco.unchecked:,} under {dc.get('min_words', 6)} words unchecked")
        steps.append(deco)
    else:
        print("decontamination: no evaluation sets configured, skipped")
    steps += [PIIFormatter(), ParquetWriter(str(out / "filtered"))]
    LocalPipelineExecutor(
        steps, tasks=f.get("tasks", 4), workers=cfg.get("workers", -1), logging_dir=str(out / "logs/filter"),
    ).run()


def domain_chars(folder: Path, exempt_sources: set[str] = frozenset()) -> tuple[dict[str, int], int]:
    """Characters per domain in a stage's Parquet output, and characters of all documents.

    Documents of `exempt_sources` count toward the total but not toward a domain.
    Streams Parquet batches and computes character lengths in Arrow so large shards fit in RAM.
    """
    counts: dict[str, int] = defaultdict(int)
    total = 0
    for path in sorted(glob.glob(str(folder / "**/*.parquet"), recursive=True)):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=["text", "metadata"], batch_size=4096):
            lengths = pc.fill_null(pc.utf8_length(batch.column("text")), 0).to_pylist()
            metas = batch.column("metadata").to_pylist()
            for n, meta in zip(lengths, metas, strict=True):
                total += n
                if not meta:
                    continue
                if isinstance(meta, str):
                    meta = json.loads(meta)
                if meta.get("domain") and meta.get("source") not in exempt_sources:
                    counts[meta["domain"]] += n
    return dict(counts), total


def stage_cap(cfg: dict, out: Path) -> None:
    """Cap each domain at a share of all filtered characters (filtered/ -> capped/)."""
    c = cfg.get("domain_cap", {})
    src = out / "filtered"
    if not glob.glob(str(src / "**/*.parquet"), recursive=True):
        raise SystemExit(f"domain cap: nothing under {src}; run the filter stage first")
    exempt = set(c.get("exempt_sources", []))
    counts, total = domain_chars(src, exempt)
    max_chars = int(c.get("max_chars") or c.get("max_share", 0.01) * total)
    over = sorted((n for n in counts.values() if n > max_chars), reverse=True)
    if not counts:
        print("domain cap: no documents with a domain; copied without a cap")
    else:
        print(f"domain cap: {max_chars:,} of {total:,} chars per domain; {len(over)} of {len(counts)} domains over it")
    LocalPipelineExecutor(
        [
            ParquetReader(str(src), glob_pattern="*.parquet"),
            DomainCap(counts, max_chars, exempt_sources=exempt,
                      exclusion_writer=ParquetWriter(str(out / "removed/domain_cap"))),
            ParquetWriter(str(out / "capped")),
        ],
        tasks=c.get("tasks", cfg.get("filters", {}).get("tasks", 4)), workers=cfg.get("workers", -1),
        logging_dir=str(out / "logs/cap"),
    ).run()


def stage_overlap(cfg: dict, out: Path) -> None:
    script = Path(__file__).with_name("overlap.py")
    subprocess.run([sys.executable, str(script), str(out)], check=True)


STAGES = {
    "prepare": stage_prepare,
    "dedup": stage_dedup,
    "filter": stage_filter,
    "cap": stage_cap,
    "overlap": stage_overlap,
}


# What each stage reads: the previous stage's output, or the sources for prepare.
STAGE_INPUT = {"dedup": ("prepare", "prepared"), "filter": ("dedup", "deduped"), "cap": ("filter", "filtered"),
               "overlap": ("cap", "capped")}
STAGE_OUTPUT = {"prepare": "prepared", "dedup": "deduped", "filter": "filtered", "cap": "capped",
                "overlap": "overlap.md"}


def local_files(src: dict) -> list[str]:
    root = Path(src["path"])
    if root.is_file():
        return [str(root)]
    return sorted(str(p) for p in root.rglob(src.get("glob") or "*") if p.is_file())


def source_inputs(cfg: dict) -> dict:
    """Per source: file hashes for local sources; dataset id, options and resolved revision for Hub ones."""
    out = {}
    for src in cfg["sources"]:
        if src.get("enabled", True) is False:
            continue
        if src["kind"] == "hf":
            out[src["name"]] = {"kind": "hf", "dataset": src["dataset"], "options": src.get("options", {}),
                                "limit": src.get("limit", -1), **hub_dataset_revision(src["dataset"])}
        else:
            out[src["name"]] = {"kind": src["kind"], "path": rel_path(src["path"]), "files": files_record(local_files(src))}
    return out


def stage_manifest(name: str, cfg: dict, config: dict, out: Path) -> dict:
    m = {"stage": name, "run": run_record(config=config, seed=cfg.get("seed")),
         "outputs": rel_path(out / STAGE_OUTPUT[name])}
    if name == "prepare":
        m["inputs"] = source_inputs(cfg)
    else:
        prev, folder = STAGE_INPUT[name]
        m["inputs"] = {"folder": rel_path(out / folder)}
        m["upstream"] = upstream_record(out / "manifests" / f"{prev}.json")
    if name == "filter" and (paths := cfg.get("decontamination", {}).get("paths")):
        m["decontamination_files"] = files_record(p for pat in paths for p in sorted(glob.glob(pat, recursive=True)))
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    validate_config(cfg)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    config = config_record(args.config)
    for name in args.stages:
        print(f"=== stage: {name}")
        STAGES[name](cfg, out)
        write_manifest(out / "manifests" / f"{name}.json", stage_manifest(name, cfg, config, out))


if __name__ == "__main__":
    main()
