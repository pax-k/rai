"""Experiment 2 vocabulary decision rule on held-out bits per byte (ADR 0002, ADR 0003; B4).

    uv run python eval/compare_bpb.py \
        --arm bpe-64k-ro70=outputs/eval/150m-bpe-64k-ro70-s0/ro_bpb \
        --arm bpe-64k-ro70=outputs/eval/150m-bpe-64k-ro70-s1/ro_bpb \
        --arm bpe-96k-ro70=outputs/eval/150m-bpe-96k-ro70-s0/ro_bpb \
        --arm bpe-128k-ro70=outputs/eval/150m-bpe-128k-ro70-s0/ro_bpb \
        --out reports/exp2/bpb

Fixed decision rule (pre-registered before Exp 2 runs):
- Seed-averaged BPB per `(arm, domain)` (averaging per-document bits across seeds of each arm).
- Decision domains: `web`, `wiki`, `legal_ws_collapsed` (reported only: `legal`, `books`, `en`, `code`, `maths`).
  Whitespace-collapsed `legal_ws_collapsed` decides for legal because raw `eval/tokenizer/legal.jsonl`
  contains Wikisource ASCII tables (up to 61% spaces) that blow up raw BPB by >4x on baselines.
- On each decision domain `d`, `best_d` is the arm with the lowest seed-averaged BPB (tie-break:
  smallest vocabulary). Practical margin `margin_d = max(margin_abs, margin_rel * bpb(best_d, d))`.
- Paired-document bootstrap (`10,000` resamples, decoupled per-domain/pair RNG seed) with
  Holm-Bonferroni step-down correction across the 3 decision domains at family-wise `alpha = 0.05`.
- Arm `a` is within noise / practical equivalence on `d` iff `a == best_d`, OR `diff <= margin_d`,
  OR `p_holm >= alpha` (Holm-adjusted CI includes 0).
- Choice: smallest vocabulary within noise/equivalence on all three of `web`, `wiki`, `legal`
  (`rule_branch: "all_three"`, `split: false`, `needs_team_ratification: false`).
- Split branch: if none qualifies on all three, smallest vocabulary within noise/equivalence on
  `wiki` and `legal` (`rule_branch: "split_wiki_legal"`); if none, lowest seed-averaged pooled
  byte-weighted `wiki + legal` BPB (`rule_branch: "split_pooled_wiki_legal"`). Both split branches
  set `split: true`, `needs_team_ratification: true`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from rai.bpb import (
    DECISION_DOMAINS,
    REPORTED_DOMAINS,
    bootstrap_bpb_diffs,
    holm_bonferroni,
    holm_intervals,
    kish_n_eff,
    pair_seed,
)
from rai.manifest import file_sha256, rel_path, run_record

VOCAB_RE = re.compile(r"(\d+)k(?:\b|-|_)", re.IGNORECASE)
SEED_RE = re.compile(r"(?:^|[-_/])(s\d+|seed[_-]?\d+)(?:$|[-_/])", re.IGNORECASE)


def _infer_vocab_size(candidate: str, scores: dict, manifest: dict | None) -> int:
    for src in (scores, manifest or {}):
        v = src.get("vocab_size")
        if isinstance(v, int) and v > 0:
            return v
    m = VOCAB_RE.search(candidate)
    if m:
        return int(m.group(1)) * 1000
    raise ValueError(f"cannot determine vocab_size for arm {candidate!r}")


def _infer_seed_label(path: Path, explicit: str | None, existing: set[str], idx: int) -> str:
    if explicit:
        label = explicit
    else:
        probe = path.parent.name if path.name in ("scores.json", "ro_bpb") else path.name
        m = SEED_RE.search(str(path))
        label = m.group(1).lower() if m else (probe if probe and probe not in existing else f"s{idx}")
    if label in existing:
        suffix = idx
        while f"{label}_{suffix}" in existing:
            suffix += 1
        label = f"{label}_{suffix}"
    return label


def parse_arm_spec(spec: str) -> tuple[str, str | None, Path]:
    """Parse `<candidate>[:<seed_label>]=<score_dir_or_json>` into `(canonical_id, seed_label, path)`."""
    if "=" not in spec:
        raise ValueError(f"invalid --arm spec {spec!r}: expected '<candidate>=<score_dir_or_json>'")
    lhs, rhs = spec.split("=", 1)
    lhs, rhs = lhs.strip(), rhs.strip()
    if not lhs or not rhs:
        raise ValueError(f"invalid --arm spec {spec!r}: empty candidate or path")
    if ":" in lhs:
        cand_raw, seed_label = lhs.split(":", 1)
        seed_label = seed_label.strip() or None
    else:
        cand_raw, seed_label = lhs, None
    candidate = Path(cand_raw.strip()).name
    if not candidate:
        raise ValueError(f"invalid --arm candidate in {spec!r}")
    return candidate, seed_label, Path(rhs)


def load_arm_seed(path: Path) -> tuple[dict, Path, dict | None, Path | None]:
    scores_path = path / "scores.json" if path.is_dir() else path
    if not scores_path.is_file():
        raise FileNotFoundError(f"scores file not found: {scores_path}")
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    manifest_path = scores_path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    return scores, scores_path, manifest, manifest_path if manifest is not None else None


def _average_seed_docs(arm: str, domain: str, seed_docs_list: list[list[dict]]) -> list[dict]:
    """Average per-document bits across seeds of one arm, asserting identical doc IDs and byte counts."""
    ref = seed_docs_list[0]
    if not ref:
        raise ValueError(f"arm {arm!r} domain {domain!r} has no documents")
    ref_ids = [str(d["id"]) for d in ref]
    ref_bytes = [int(d["bytes"]) for d in ref]
    for s_idx, docs in enumerate(seed_docs_list[1:], start=1):
        if len(docs) != len(ref):
            raise ValueError(f"arm {arm!r} domain {domain!r}: seed {s_idx} doc count {len(docs)} != {len(ref)}")
        for i, d in enumerate(docs):
            if str(d["id"]) != ref_ids[i]:
                raise ValueError(
                    f"arm {arm!r} domain {domain!r}: seed {s_idx} doc ID mismatch at {i}: {d['id']!r} != {ref_ids[i]!r}"
                )
            if int(d["bytes"]) != ref_bytes[i]:
                raise ValueError(
                    f"arm {arm!r} domain {domain!r}: seed {s_idx} byte length mismatch at {ref_ids[i]!r}"
                )
    n_seeds = len(seed_docs_list)
    return [
        {
            "id": ref_ids[i],
            "bits": sum(float(docs[i]["bits"]) for docs in seed_docs_list) / n_seeds,
            "bytes": ref_bytes[i],
        }
        for i in range(len(ref))
    ]


DEFAULT_TITLE = "Experiment 2: Vocabulary choice (BPB comparison)"


def compare_arms(
    arm_seeds: dict[str, list[dict]],
    *,
    title: str = DEFAULT_TITLE,
    margin_abs: float = 0.005,
    margin_rel: float = 0.005,
    alpha: float = 0.05,
    resamples: int = 10_000,
    seed: int = 0,
    argv: list[str] | None = None,
) -> dict:
    """Apply the Experiment 2 decision rule to loaded per-arm seed score entries.

    Each entry in `arm_seeds[candidate]` is a dict with keys:
    `label`, `scores` (parsed `scores.json`), `vocab_size`, and optional provenance fields
    (`scores_path`, `scores_sha256`, `manifest_path`, `manifest_sha256`).
    """
    if not arm_seeds:
        raise ValueError("at least one arm is required")

    vocab_sizes: dict[str, int] = {}
    for cand, entries in arm_seeds.items():
        if not entries:
            raise ValueError(f"arm {cand!r} has no seed scores")
        vs = {int(e["vocab_size"]) for e in entries}
        if len(vs) != 1:
            raise ValueError(f"arm {cand!r} has inconsistent vocab_size across seeds: {sorted(vs)}")
        vocab_sizes[cand] = next(iter(vs))
        for e in entries:
            doms = e["scores"].get("domains", {})
            missing = [d for d in DECISION_DOMAINS if d not in doms]
            if missing:
                raise ValueError(f"arm {cand!r} seed {e['label']!r} missing decision domain(s): {missing}")

    ordered_arms = sorted(arm_seeds, key=lambda c: (vocab_sizes[c], c))
    all_seed_domains = [set(e["scores"]["domains"]) for entries in arm_seeds.values() for e in entries]
    common_domains = set.intersection(*all_seed_domains)
    reported_domains = [d for d in REPORTED_DOMAINS if d in common_domains]
    all_domains = [*DECISION_DOMAINS, *reported_domains]

    avg_docs: dict[str, dict[str, list[dict]]] = {}
    arm_bpb: dict[str, dict[str, float]] = {}
    for cand in ordered_arms:
        avg_docs[cand] = {}
        arm_bpb[cand] = {}
        for d in all_domains:
            docs_per_seed = [e["scores"]["domains"][d]["docs"] for e in arm_seeds[cand]]
            avg = _average_seed_docs(cand, d, docs_per_seed)
            avg_docs[cand][d] = avg
            tot_bits = sum(x["bits"] for x in avg)
            tot_bytes = sum(x["bytes"] for x in avg)
            if tot_bytes <= 0:
                raise ValueError(f"arm {cand!r} domain {d!r} has non-positive total_bytes")
            arm_bpb[cand][d] = tot_bits / tot_bytes

    # Verify every arm scored the exact same document IDs on each common domain.
    ref_arm = ordered_arms[0]
    for d in all_domains:
        ref_ids = [x["id"] for x in avg_docs[ref_arm][d]]
        for cand in ordered_arms[1:]:
            cand_ids = [x["id"] for x in avg_docs[cand][d]]
            if cand_ids != ref_ids:
                raise ValueError(f"domain {d!r}: document IDs differ between {ref_arm!r} and {cand!r}")

    # Domain summaries + best arm + practical margin per domain
    domains_summary: dict[str, dict] = {}
    best_arm_by_domain: dict[str, str] = {}
    margin_by_domain: dict[str, float] = {}
    for d in all_domains:
        best = min(ordered_arms, key=lambda c: (arm_bpb[c][d], vocab_sizes[c], c))
        best_bpb = arm_bpb[best][d]
        margin_d = max(margin_abs, margin_rel * best_bpb)
        best_arm_by_domain[d] = best
        margin_by_domain[d] = margin_d
        ref_docs = avg_docs[ordered_arms[0]][d]
        domains_summary[d] = {
            "num_docs": len(ref_docs),
            "total_bytes": int(sum(x["bytes"] for x in ref_docs)),
            "n_eff": kish_n_eff([x["bytes"] for x in ref_docs]),
            "best_arm": best,
            "best_bpb": best_bpb,
            "margin": margin_d,
            "is_decision": d in DECISION_DOMAINS,
        }

    # Pairwise paired-document bootstrap + Holm-Bonferroni across the 3 decision domains per arm
    pairwise: dict[str, dict[str, dict]] = {d: {} for d in DECISION_DOMAINS}
    within_noise_by_arm: dict[str, dict[str, bool]] = {c: {} for c in ordered_arms}

    for cand in ordered_arms:
        raw_p: dict[str, float] = {}
        boot_map: dict[str, np.ndarray] = {}
        stats_map: dict[str, tuple[float, float, float]] = {}

        for d in DECISION_DOMAINS:
            best = best_arm_by_domain[d]
            if cand == best:
                stats_map[d] = (0.0, 0.0, 0.0)
                raw_p[d] = 1.0
                boot_map[d] = np.zeros(resamples, dtype=np.float64)
            else:
                s = pair_seed(seed, d, cand, best)
                diff, boot = bootstrap_bpb_diffs(avg_docs[cand][d], avg_docs[best][d], resamples=resamples, seed=s)
                lo = float(np.quantile(boot, 0.025))
                hi = float(np.quantile(boot, 0.975))
                n_le = int(np.count_nonzero(boot <= 0.0))
                n_ge = int(np.count_nonzero(boot >= 0.0))
                p_val = float(min(1.0, 2.0 * min((1 + n_le) / (resamples + 1), (1 + n_ge) / (resamples + 1))))
                stats_map[d] = (diff, lo, hi)
                raw_p[d] = p_val
                boot_map[d] = boot

        p_holm = holm_bonferroni(raw_p)
        h_ci = holm_intervals(boot_map, raw_p, alpha=alpha)

        for d in DECISION_DOMAINS:
            best = best_arm_by_domain[d]
            diff, lo, hi = stats_map[d]
            holm_lo, holm_hi = h_ci[d]
            margin_d = margin_by_domain[d]
            within_margin = (cand == best) or (diff <= margin_d)
            holm_sig = (cand != best) and (p_holm[d] < alpha)
            within_noise = (cand == best) or within_margin or (not holm_sig)
            within_noise_by_arm[cand][d] = within_noise
            pairwise[d][cand] = {
                "vs": best,
                "diff": diff,
                "lo": lo,
                "hi": hi,
                "holm_lo": holm_lo,
                "holm_hi": holm_hi,
                "p_value": raw_p[d],
                "p_holm": p_holm[d],
                "margin": margin_d,
                "within_margin": within_margin,
                "holm_significant": holm_sig,
                "within_noise": within_noise,
            }

    legal_dom = "legal_ws_collapsed"
    pooled_wl: dict[str, float] = {}
    pooled_decision: dict[str, float] = {}
    for cand in ordered_arms:
        bits_wl = sum(x["bits"] for x in avg_docs[cand]["wiki"]) + sum(x["bits"] for x in avg_docs[cand][legal_dom])
        bytes_wl = sum(x["bytes"] for x in avg_docs[cand]["wiki"]) + sum(x["bytes"] for x in avg_docs[cand][legal_dom])
        pooled_wl[cand] = bits_wl / bytes_wl
        bits_dec = sum(sum(x["bits"] for x in avg_docs[cand][d]) for d in DECISION_DOMAINS)
        bytes_dec = sum(sum(x["bytes"] for x in avg_docs[cand][d]) for d in DECISION_DOMAINS)
        pooled_decision[cand] = bits_dec / bytes_dec

    # Decision rule with explicit tie-break order: (vocab_size, pooled BPB, candidate).
    same_vocab = len(set(vocab_sizes.values())) == 1
    all_three = sorted(
        [c for c in ordered_arms if all(within_noise_by_arm[c][d] for d in DECISION_DOMAINS)],
        key=lambda c: (vocab_sizes[c], pooled_decision[c], c),
    )
    wiki_legal = sorted(
        [c for c in ordered_arms if within_noise_by_arm[c]["wiki"] and within_noise_by_arm[c][legal_dom]],
        key=lambda c: (vocab_sizes[c], pooled_wl[c], c),
    )

    if all_three:
        chosen = all_three[0]
        reason = (
            "lowest pooled decision BPB among arms within noise/practical equivalence on web, wiki, and legal_ws_collapsed (equal vocabularies)"
            if same_vocab
            else "smallest vocabulary within noise/practical equivalence on web, wiki, and legal_ws_collapsed"
        )
        choice = {
            "candidate": chosen,
            "vocab_size": vocab_sizes[chosen],
            "rule_branch": "all_three",
            "split": False,
            "needs_team_ratification": False,
            "tie_break_order": ["vocab_size", "pooled_decision_bpb", "candidate"],
            "reason": reason,
        }
    elif wiki_legal:
        chosen = wiki_legal[0]
        reason = (
            "domains split; lowest pooled wiki+legal_ws_collapsed BPB among arms within noise/practical equivalence on wiki and legal_ws_collapsed (equal vocabularies)"
            if same_vocab
            else "domains split; smallest vocabulary within noise/practical equivalence on wiki and legal_ws_collapsed"
        )
        choice = {
            "candidate": chosen,
            "vocab_size": vocab_sizes[chosen],
            "rule_branch": "split_wiki_legal",
            "split": True,
            "needs_team_ratification": True,
            "tie_break_order": ["vocab_size", "pooled_wiki_legal_bpb", "candidate"],
            "reason": reason,
        }
    else:
        chosen = min(ordered_arms, key=lambda c: (pooled_wl[c], vocab_sizes[c], c))
        choice = {
            "candidate": chosen,
            "vocab_size": vocab_sizes[chosen],
            "rule_branch": "split_pooled_wiki_legal",
            "split": True,
            "needs_team_ratification": True,
            "tie_break_order": ["pooled_wiki_legal_bpb", "vocab_size", "candidate"],
            "reason": "domains split with no arm within noise on both wiki and legal_ws_collapsed; lowest pooled wiki+legal_ws_collapsed BPB",
        }

    arms_out: dict[str, dict] = {}
    all_for_report = True
    for cand in ordered_arms:
        seeds_out = []
        arm_for_report = True
        for e in arm_seeds[cand]:
            seed_for_report = bool(e["scores"].get("for_report", True))
            arm_for_report = arm_for_report and seed_for_report
            all_for_report = all_for_report and seed_for_report
            seeds_out.append(
                {
                    "label": e["label"],
                    "scores_path": e.get("scores_path"),
                    "scores_sha256": e.get("scores_sha256"),
                    "manifest_path": e.get("manifest_path"),
                    "manifest_sha256": e.get("manifest_sha256"),
                    "for_report": seed_for_report,
                    "bpb": {d: float(e["scores"]["domains"][d]["bpb"]) for d in all_domains},
                }
            )
        arms_out[cand] = {
            "candidate": cand,
            "vocab_size": vocab_sizes[cand],
            "num_seeds": len(seeds_out),
            "for_report": arm_for_report,
            "seeds": seeds_out,
            "bpb": {d: arm_bpb[cand][d] for d in all_domains},
            "within_noise": dict(within_noise_by_arm[cand]),
            "qualifies_all_three": cand in all_three,
            "qualifies_wiki_legal": cand in wiki_legal,
            "pooled_wiki_legal_bpb": pooled_wl[cand],
        }

    windows = {
        int(e["scores"]["window"])
        for entries in arm_seeds.values()
        for e in entries
        if isinstance(e["scores"].get("window"), int)
    }
    strides = {
        int(e["scores"]["stride"])
        for entries in arm_seeds.values()
        for e in entries
        if isinstance(e["scores"].get("stride"), int)
    }

    return {
        "title": title,
        "window": next(iter(windows)) if len(windows) == 1 else None,
        "stride": next(iter(strides)) if len(strides) == 1 else None,
        "choice": choice,
        "settings": {
            "margin_abs": margin_abs,
            "margin_rel": margin_rel,
            "alpha": alpha,
            "resamples": resamples,
            "seed": seed,
        },
        "decision_domains": list(DECISION_DOMAINS),
        "reported_domains": reported_domains,
        "domains": domains_summary,
        "arms": arms_out,
        "pairwise": pairwise,
        "for_report": all_for_report,
        "run": run_record(seed=seed, argv=argv),
    }


def render_markdown(report: dict) -> str:
    choice = report["choice"]
    dec = report["decision_domains"]
    rep = report["reported_domains"]
    all_doms = [*dec, *rep]
    arms = report["arms"]
    domains = report["domains"]

    title = report.get("title") or DEFAULT_TITLE
    lines = [f"# {title}\n"]
    if not report.get("for_report", True):
        lines.append("**Not for report:** one or more input score files were truncated with `--limit`.\n")

    rat_note = " (**team ratification required**)" if choice["needs_team_ratification"] else ""
    lines += [
        "## Decision\n",
        f"- **Choice:** `{choice['candidate']}` (vocab `{choice['vocab_size']:,}`){rat_note}",
        (
            f"- **Rule branch:** `{choice['rule_branch']}` (`split={str(choice['split']).lower()}`, "
            f"`needs_team_ratification={str(choice['needs_team_ratification']).lower()}`)"
        ),
        f"- **Reason:** {choice['reason']}\n",
    ]

    lines += [
        "## Seed-averaged BPB\n",
        "| candidate | vocab | seeds |" + "".join(
            f" {d}{'' if d in dec else ' (rep)'} |" for d in all_doms
        ),
        "|---|---:|---:|" + "---:|" * len(all_doms),
    ]
    for cand, a in arms.items():
        lines.append(
            f"| {cand} | {a['vocab_size']:,} | {a['num_seeds']} | "
            + " | ".join(f"{a['bpb'][d]:.4f}" for d in all_doms)
            + " |"
        )

    lines += [
        "\n## Per-seed BPB\n",
        "| candidate | seed |" + "".join(f" {d} |" for d in all_doms),
        "|---|---|" + "---:|" * len(all_doms),
    ]
    for cand, a in arms.items():
        for s in a["seeds"]:
            lines.append(
                f"| {cand} | {s['label']} | " + " | ".join(f"{s['bpb'][d]:.4f}" for d in all_doms) + " |"
            )

    lines += [
        "\n## Domains and effective sample size\n",
        "| domain | role | docs | bytes | Kish N_eff | best arm | best BPB | margin |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for d in all_doms:
        info = domains[d]
        role = "decision" if info["is_decision"] else "reported"
        lines.append(
            f"| {d} | {role} | {info['num_docs']:,} | {info['total_bytes']:,} | {info['n_eff']:.1f} "
            f"| {info['best_arm']} | {info['best_bpb']:.4f} | {info['margin']:.4f} |"
        )

    lines += [
        "\n## Pairwise decision checks (vs domain best, Holm-corrected across 3 decision domains)\n",
        "| domain | candidate | vs | diff | 95% CI | Holm CI | p | p_holm | margin | within_margin | within_noise |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for d in dec:
        for cand in arms:
            p = report["pairwise"][d][cand]
            lines.append(
                f"| {d} | {cand} | {p['vs']} | {p['diff']:+.4f} "
                f"| [{p['lo']:+.4f}, {p['hi']:+.4f}] | [{p['holm_lo']:+.4f}, {p['holm_hi']:+.4f}] "
                f"| {p['p_value']:.4f} | {p['p_holm']:.4f} | {p['margin']:.4f} "
                f"| {str(p['within_margin']).lower()} | {str(p['within_noise']).lower()} |"
            )
    lines.append("")
    return "\n".join(lines)


def _output_paths(out_prefix: Path) -> tuple[Path, Path]:
    s = str(out_prefix)
    if s.endswith(".json"):
        base = s[:-5]
    elif s.endswith(".md"):
        base = s[:-3]
    else:
        base = s
    return Path(base + ".json"), Path(base + ".md")


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--arm",
        action="append",
        required=True,
        help="repeatable `<candidate>[:<seed_label>]=<score_dir_or_json>`; repeat `<candidate>` for multiple seeds",
    )
    ap.add_argument("--out", type=Path, required=True, help="output prefix (writes <prefix>.json and <prefix>.md)")
    ap.add_argument("--title", default=DEFAULT_TITLE, help="report heading title")
    ap.add_argument("--margin-abs", type=float, default=0.005)
    ap.add_argument("--margin-rel", type=float, default=0.005)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    arm_seeds: dict[str, list[dict]] = {}
    seen_labels: dict[str, set[str]] = {}
    try:
        for spec in args.arm:
            cand, explicit_label, path = parse_arm_spec(spec)
            scores, scores_path, manifest, manifest_path = load_arm_seed(path)
            vocab_size = _infer_vocab_size(cand, scores, manifest)
            used = seen_labels.setdefault(cand, set())
            idx = len(arm_seeds.get(cand, []))
            label = _infer_seed_label(path, explicit_label, used, idx)
            used.add(label)
            arm_seeds.setdefault(cand, []).append(
                {
                    "label": label,
                    "vocab_size": vocab_size,
                    "scores": scores,
                    "scores_path": rel_path(scores_path),
                    "scores_sha256": file_sha256(scores_path),
                    "manifest_path": rel_path(manifest_path) if manifest_path is not None else None,
                    "manifest_sha256": file_sha256(manifest_path) if manifest_path is not None else None,
                }
            )
        report = compare_arms(
            arm_seeds,
            title=args.title,
            margin_abs=args.margin_abs,
            margin_rel=args.margin_rel,
            alpha=args.alpha,
            resamples=args.resamples,
            seed=args.seed,
            argv=None if argv is None else [sys.argv[0], *argv],
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    json_path, md_path = _output_paths(args.out)
    _write_atomic(json_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    _write_atomic(md_path, render_markdown(report))
    c = report["choice"]
    print(f"choice={c['candidate']} branch={c['rule_branch']} ratification={c['needs_team_ratification']}")


if __name__ == "__main__":
    main()
