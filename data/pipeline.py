"""Romanian data pipeline (ADR 0001), built on datatrove.

Stages, in order:
  prepare  per source: read -> standard metadata -> normalise -> mask CNPs -> language ID -> diacritic annotation
  dedup    MinHash across ALL sources together, before any quality filtering
  filter   FineWeb-2-style heuristics + PII masking; diacritics are not a cut
  overlap  cross-source overlap report (experiment 1)

    uv run python data/pipeline.py configs/sample.yaml
    uv run python data/pipeline.py configs/sample.yaml --stages dedup filter overlap

Every stage writes Parquet under output_dir; rerunning skips completed tasks.
Swap LocalPipelineExecutor for SlurmPipelineExecutor to run at full scale.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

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

from rollm.steps import (
    RO_STOP_WORDS,
    CNPMasker,
    DiacriticAnnotator,
    HeapsAnnotator,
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
            HeapsAnnotator(**cfg.get("heaps", {})),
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
    LocalPipelineExecutor(
        [
            ParquetReader(str(out / "deduped"), glob_pattern="*.parquet"),
            GopherRepetitionFilter(language=LANG, exclusion_writer=ParquetWriter(str(rm / "gopher_rep"))),
            FineWebQualityFilter(language=LANG, exclusion_writer=ParquetWriter(str(rm / "fineweb_qual")),
                                 **f.get("fineweb_quality", {})),
            GopherQualityFilter(language=LANG, stop_words=RO_STOP_WORDS,
                                exclusion_writer=ParquetWriter(str(rm / "gopher_qual")),
                                **f.get("gopher_quality", {})),
            # No C4 bad-word filter: it removes medical and legal text (ADR 0001).
            PIIFormatter(),
            ParquetWriter(str(out / "filtered")),
        ],
        tasks=f.get("tasks", 4), workers=cfg.get("workers", -1), logging_dir=str(out / "logs/filter"),
    ).run()


def stage_overlap(cfg: dict, out: Path) -> None:
    script = Path(__file__).with_name("overlap.py")
    subprocess.run([sys.executable, str(script), str(out)], check=True)


STAGES = {"prepare": stage_prepare, "dedup": stage_dedup, "filter": stage_filter, "overlap": stage_overlap}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name in args.stages:
        print(f"=== stage: {name}")
        STAGES[name](cfg, out)


if __name__ == "__main__":
    main()
