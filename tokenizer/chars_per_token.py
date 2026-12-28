"""Tokenizer gate report: characters per token per domain, against the baselines (ADR 0002, ADR 0006).

Each --tokenizer is a candidate directory written by tokenizer/train.py (it must hold a manifest.json,
so older candidates are not scored by accident; globs are expanded, quote them). Each --baseline or
--reference may also be a Hugging Face model id (gated ones such as meta-llama/Meta-Llama-3-8B need
`hf auth login` and the model's licence accepted on the Hub).

    uv run python tokenizer/chars_per_token.py \
        --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" \
                 "legal=eval/tokenizer/legal.jsonl" "web=artifacts/heldout/web.jsonl" \
                 "en=artifacts/heldout/en.jsonl" \
        --tokenizer "artifacts/tokenizers/bpe-*-ro*" \
        --json reports/tokenizer/gate.json --markdown reports/tokenizer/gate.md

wiki, legal and books form the curated set the 20% bar is measured on; other domains are reported for
token reduction, though round-trip failures and lost diacritics fail a candidate on any domain.
The curated domains are also scored with whitespace runs collapsed (reported, not gated; see
rai.tokenizer_gate). Literal special-token strings in the texts are encoded as ordinary text by every tokenizer. Texts are
normalised (NFC, cedilla -> comma-below) before scoring, so the comparison is fair to every tokenizer.
The report embeds the held-out and candidate manifests and the commit. A run with --max-docs, another
--gate or other baselines is marked "not for the gate".

Exit 1 on a glob that matches nothing, a domain with no documents or named "curated", a candidate
without manifest.json or tokenizer.json, or a tokenizer given in two roles; exit 2 if a tokenizer
cannot be loaded (for a baseline, usually Hub access); exit 0 otherwise, whether or not candidates pass.

A baseline given as NAME=SOURCE is loaded from SOURCE and reported as NAME, for a gated model whose
access is pending: --baseline meta-llama/Meta-Llama-3-8B=NousResearch/Meta-Llama-3-8B. The report records
each baseline's source, Hub revision and tokenizer.json SHA-256, and marks a copied baseline "not for the
gate" unless its tokenizer files (tokenizer.json, tokenizer_config.json, special_tokens_map.json,
added_tokens.json, tokenizer.model) have the same hashes as the official repo's, which the Hub publishes
even for gated repos.

Neurograf's 80k tokenizer (--reference) is published as a pickle (Neurograf/Neurograf-160M-Base,
tokenizer.pkl); tokenizer/neurograf_to_json.py converts it without running it:
--reference neurograf-80k=artifacts/references/neurograf-80k.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rai.io import iter_texts
from rai.manifest import run_record
from rai.text import normalize
from rai.tokenizer_gate import GATE, gate_report, render_markdown
from rai.tokenizer_sample import expand_each, file_sha256, git_commit

BASELINES = ["meta-llama/Meta-Llama-3-8B", "google/gemma-3-4b-pt", "utter-project/EuroLLM-9B"]


def load(source: str):
    """(tokenizer, record): a tokenizer.json file, a directory holding one, or a Hugging Face model id.

    The record says where the tokenizer came from: the file's SHA-256, and for a Hub model the
    revision (commit) that was loaded.
    """
    from tokenizers import Tokenizer

    p = Path(source)
    if p.is_file() or (p / "tokenizer.json").is_file():
        f = p if p.is_file() else p / "tokenizer.json"
        return Tokenizer.from_file(str(f)), {"source": source, "tokenizer_sha256": file_sha256(f)}
    from huggingface_hub import hf_hub_download, model_info
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(source).backend_tokenizer
    rec = {"source": source, "revision": model_info(source).sha}
    try:
        rec["tokenizer_sha256"] = file_sha256(hf_hub_download(source, "tokenizer.json", revision=rec["revision"]))
    except Exception:  # noqa: BLE001 - a repo without tokenizer.json (built from a slow tokenizer)
        rec["tokenizer_sha256"] = None
    return tok, rec


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "tokenizer.model")


def verify_copy(official: str, copy: str) -> dict:
    """Compare a copy's tokenizer files with the official repo's, by the hashes the Hub publishes.

    The Hub lists file hashes (git blob id, or SHA-256 for LFS files) even for gated repos, so a copy can
    be checked without access to the original. `identical` is True when every tokenizer file the
    official repo has is in the copy with the same hash, and tokenizer.json is among them.
    """
    from huggingface_hub import model_info

    def hashes(repo):
        i = model_info(repo, files_metadata=True)
        return i.sha, {s.rfilename: (s.lfs.sha256 if s.lfs else s.blob_id)
                       for s in i.siblings if s.rfilename in TOKENIZER_FILES}

    try:
        orev, off = hashes(official)
        crev, cop = hashes(copy)
    except Exception as e:  # noqa: BLE001 - a local copy, or no network: not verified
        return {"identical": False, "error": f"{type(e).__name__}: {e}"}
    files = {f: off[f] == cop.get(f) for f in off}
    return {"identical": "tokenizer.json" in off and all(files.values()), "official_revision": orev,
            "copy_revision": crev, "files": files}


def parse_named(specs: list[str]) -> dict[str, str]:
    """NAME=SOURCE (loaded from SOURCE, reported as NAME) or a bare SOURCE (its own name)."""
    out = {}
    for s in specs:
        name, sep, source = s.partition("=")
        name, source = (name, source) if sep else (s, s)
        if not name or not source:
            sys.exit(f"error: expected NAME=SOURCE or SOURCE, got {s!r}")
        if name in out:
            sys.exit(f"error: {name!r} given twice")
        out[name] = source
    return out


def load_all(named: dict[str, str], role: str) -> tuple[dict, dict]:
    toks, records = {}, {}
    for name, source in named.items():
        try:
            toks[name], records[name] = load(source)
        except Exception as e:  # noqa: BLE001 - any load failure stops the report
            sys.stderr.write(
                f"error: cannot load {role} tokenizer {name!r} from {source!r} ({type(e).__name__}: {e}).\n"
                "For a gated Hugging Face model, run `hf auth login` and accept its licence on the Hub, or load\n"
                "it from a copy: --baseline NAME=MIRROR_ID_OR_DIR.\n"
            )
            sys.exit(2)
    return toks, records


def candidate_dirs(patterns: list[str]) -> list[str]:
    try:
        dirs = sorted({str(Path(p)) for p in expand_each(patterns)})
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    for d in dirs:
        if not (Path(d) / "manifest.json").is_file():
            sys.exit(f"error: candidate {d} has no manifest.json; only tokenizer/train.py candidates are scored")
        if not (Path(d) / "tokenizer.json").is_file():
            sys.exit(f"error: candidate {d} has no tokenizer.json (an interrupted training run?)")
    return dirs


def parse_domains(specs: list[str], texts: list[str] | None, max_docs: int | None) -> tuple[dict, dict]:
    groups: dict[str, list[str]] = {}
    for s in specs:
        name, sep, pattern = s.partition("=")
        if not sep or not name or not pattern:
            sys.exit(f"error: --domain expects NAME=GLOB, got {s!r}")
        if name == "curated":
            sys.exit('error: "curated" is the pooled wiki+legal+books set; name the domain otherwise')
        groups.setdefault(name, []).append(pattern)
    if texts:
        groups.setdefault("all", []).extend(texts)
    if not groups:
        sys.exit("error: give --domain NAME=GLOB or --texts")
    domains, files = {}, {}
    for d, pats in groups.items():
        try:
            paths = expand_each(pats)
        except FileNotFoundError as e:
            sys.exit(f"error: domain {d!r}: {e}")
        domains[d] = [normalize(t) for t in iter_texts(paths)][:max_docs]
        if not domains[d]:
            sys.exit(f"error: domain {d!r} has no documents")
        files[d] = {p: file_sha256(p) for p in paths}
    return domains, files


def manifests_for(files: dict, candidates: list[str]) -> dict:
    held = {}
    for paths in files.values():
        for p in paths:
            m = Path(p).parent / "manifest.json"
            if m.is_file():
                held[str(m)] = json.loads(m.read_text())
    cands = {c: json.loads((Path(c) / "manifest.json").read_text()) | {
        "tokenizer_sha256": file_sha256(Path(c) / "tokenizer.json")} for c in candidates}
    return {"heldout": held, "candidates": cands}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", nargs="+", default=[], help="NAME=GLOB, repeatable")
    ap.add_argument("--texts", nargs="+", default=None, help="one domain named 'all'")
    ap.add_argument("--tokenizer", nargs="+", required=True, help="candidate dirs or globs (quoted)")
    ap.add_argument("--baseline", nargs="+", default=BASELINES,
                    help="Hub ids or dirs; NAME=SOURCE loads SOURCE (e.g. an ungated copy) and reports it as NAME")
    ap.add_argument("--reference", nargs="*", default=[], help="reported, not gated (e.g. Neurograf's 80k)")
    ap.add_argument("--gate", type=float, default=GATE)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--max-docs", type=int, default=None, help="per domain; marks the report not for the gate")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--markdown", type=Path, default=None)
    args = ap.parse_args(argv)

    domains, files = parse_domains(args.domain, args.texts, args.max_docs)
    cand_dirs = candidate_dirs(args.tokenizer)
    base_named, ref_named = parse_named(args.baseline), parse_named(args.reference)
    roles = [*cand_dirs, *base_named, *ref_named]
    if dup := sorted({n for n in roles if roles.count(n) > 1}):
        sys.exit(f"error: given in two roles (candidate, baseline, reference): {dup}")
    candidates, _ = load_all({d: d for d in cand_dirs}, "candidate")
    baselines, base_rec = load_all(base_named, "baseline")
    references, ref_rec = load_all(ref_named, "reference")
    report = gate_report(candidates, baselines, references, domains, args.gate, args.resamples)

    not_for_gate = []
    if args.max_docs is not None:
        not_for_gate.append(f"--max-docs {args.max_docs} truncates the held-out set")
    if args.gate != GATE:
        not_for_gate.append(f"gate {args.gate:.0%} is not the April gate's {GATE:.0%}")
    if sorted(base_named) != sorted(BASELINES):
        not_for_gate.append("baselines differ from Llama 3, Gemma 3 and EuroLLM-9B")
    for n in sorted(n for n, s in base_named.items() if n != s):
        base_rec[n]["verified_copy_of"] = {"official": n, **verify_copy(n, base_named[n])}
    if unverified := [n for n in sorted(base_named) if n != base_named[n] and n in BASELINES
                      and not base_rec[n]["verified_copy_of"]["identical"]]:
        not_for_gate.append(
            "baselines loaded from copies not verified identical to the official repos: "
            + ", ".join(f"{n} from {base_named[n]}" for n in unverified)
        )
    report["not_for_gate"] = not_for_gate
    report["baseline_sources"] = base_rec
    report["reference_sources"] = ref_rec
    report["commit"] = git_commit()
    report["run"] = run_record(argv=sys.argv if argv is None else [sys.argv[0], *argv])  # spec 002
    report["inputs"] = {"domains": args.domain, "texts": args.texts, "files": files, "max_docs": args.max_docs,
                        "resamples": args.resamples}
    report["manifests"] = manifests_for(files, cand_dirs)
    md = render_markdown(report)
    print(md)
    for path, content in ((args.json, json.dumps(report, indent=2, ensure_ascii=False)), (args.markdown, md)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content + ("\n" if not content.endswith("\n") else ""))


if __name__ == "__main__":
    main()
