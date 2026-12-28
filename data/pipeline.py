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
    CNPMasker,
    Decontaminator,
    DiacriticAnnotator,
    DomainCap,
    LexicalAnnotator,
    LineFilter,
    RomanianNormalizer,
    StandardMetadata,
)

LANG = Languages.romanian__latn  # "ron_Latn"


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
    for src in cfg["sources"]:
        if not src.get("enabled", True):
            print(f"skip disabled source {src['name']}")
            continue
        steps = [make_reader(src), StandardMetadata(), RomanianNormalizer(), CNPMasker()]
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

    def reader():
        return ParquetReader(str(out / "prepared"), glob_pattern="*.parquet")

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
        deco = Decontaminator(iter_items(dc["paths"], dc.get("text_keys")), n=dc.get("n", 13),
                              min_words=dc.get("min_words", 6),
                              exclusion_writer=ParquetWriter(str(rm / "decontamination")))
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
    """
    counts: dict[str, int] = defaultdict(int)
    total = 0
    for path in sorted(glob.glob(str(folder / "**/*.parquet"), recursive=True)):
        for r in pq.read_table(path, columns=["text", "metadata"]).to_pylist():
            meta = r.get("metadata") or {}
            if isinstance(meta, str):
                meta = json.loads(meta)
            n = len(r.get("text") or "")
            total += n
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
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    config = config_record(args.config)
    for name in args.stages:
        print(f"=== stage: {name}")
        STAGES[name](cfg, out)
        write_manifest(out / "manifests" / f"{name}.json", stage_manifest(name, cfg, config, out))


if __name__ == "__main__":
    main()
