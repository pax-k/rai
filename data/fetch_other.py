"""Fetch small English, code and maths samples for the tokenizer mix.

Streams each dataset with shuffled files, keeps --chars characters for
training plus --heldout-chars for scoring, and writes
corpora/other/<name>/{train.parquet,heldout.jsonl,manifest.json}.

    uv run python data/fetch_other.py --ro-chars 96.6e6

--ro-chars sizes the others from the tokenizer_sample shares in the mix config,
so the result is the 47.5% Romanian mix. Or pass --chars name=N explicitly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rai.manifest import hub_dataset_revision, run_record
from rai.mix import load_mix

PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}

# Mix-config source name -> what to stream. `code` is a stand-in: Stack-Edu
# ships file ids only, so Python files with a permissive licence from
# codeparrot-clean are used until Stack-Edu contents are fetched.
SPECS = {
    "en_edu": {"dataset": "HuggingFaceFW/fineweb-edu", "options": {"name": "sample-10BT"},
               "text_key": "text", "licence": "ODC-By 1.0"},
    # The Hub's Parquet conversion: the original JSON files hold documents too big for pyarrow's parser.
    "code": {"dataset": "parquet",
             "options": {"data_files": [
                 "hf://datasets/codeparrot/codeparrot-clean@refs%2Fconvert%2Fparquet/default/partial-train/"
                 f"{i:04d}.parquet" for i in range(10)]},
             "text_key": "content", "licence": "per file; permissive only (MIT, Apache-2.0, BSD, ISC, ...)",
             "keep": lambda r: r.get("license") in PERMISSIVE},
    "maths": {"dataset": "HuggingFaceTB/finemath", "options": {"name": "finemath-4plus"},
              "text_key": "text", "licence": "ODC-By 1.0"},
}


def fetch(name: str, chars: int, heldout_chars: int, out: Path, seed: int) -> dict:
    from datasets import load_dataset

    spec = SPECS[name]
    ds = load_dataset(spec["dataset"], split="train", streaming=True, **spec["options"])
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    keep = spec.get("keep", lambda r: True)
    held, train, n_held, n_train = [], [], 0, 0
    for row in ds:
        text = row.get(spec["text_key"])
        if not text or not keep(row):
            continue
        if n_held < heldout_chars:
            held.append(text)
            n_held += len(text)
        elif n_train < chars:
            train.append(text)
            n_train += len(text)
        else:
            break

    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": train}), d / "train.parquet")
    with open(d / "heldout.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in held)
    manifest = {"source": name, "dataset": spec["dataset"], "options": spec["options"],
                "licence": spec["licence"], "seed": seed,
                "train_docs": len(train), "train_chars": n_train,
                "heldout_docs": len(held), "heldout_chars": n_held,
                "dataset_revision": hub_dataset_revision(spec["dataset"]),
                "run": run_record(seed=seed)}  # spec 002
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", default="configs/mix/prototype.yaml")
    ap.add_argument("--ro-chars", type=float, help="Romanian training chars; sizes the rest by the mix shares")
    ap.add_argument("--chars", nargs="*", default=[], help="explicit sizes, e.g. code=3e7")
    ap.add_argument("--heldout-chars", type=float, default=1e6)
    ap.add_argument("--out", type=Path, default=Path("corpora/other"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sizes = {k: float(v) for k, v in (c.split("=") for c in args.chars)}
    if args.ro_chars:
        shares = load_mix(args.mix)["tokenizer_sample"]["shares"]
        ro = sum(v for k, v in shares.items() if k.startswith("ro_"))
        total = args.ro_chars / ro
        for name in SPECS:
            sizes.setdefault(name, total * shares[name])
    if not sizes:
        raise SystemExit("pass --ro-chars or --chars")

    for name, chars in sizes.items():
        m = fetch(name, int(chars), int(args.heldout_chars), args.out, args.seed)
        print(f"{name}: {m['train_docs']:,} docs, {m['train_chars'] / 1e6:.1f}M chars "
              f"(+{m['heldout_chars'] / 1e6:.1f}M held out) from {m['dataset']}")


if __name__ == "__main__":
    main()
