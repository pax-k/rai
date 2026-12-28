"""Tokenizer gate report (ADR 0002, ADR 0006; specs/001-tokenizer-candidates).

Per domain: characters and bytes per token, round-trip failures and diacritics kept. Against each
baseline: token reduction 1 - tokens(candidate) / tokens(baseline), with a 95% paired-bootstrap interval
over documents. A candidate passes when
- on the curated set (Wikipedia, legal text and books pooled, token-weighted) its point reduction is at
  least the gate (20%) against every baseline, with all three curated domains present; and
- it round-trips every document and keeps every diacritic on every held-out domain, curated or not.
Web and English text are not gated for token reduction; they are reported.

The report also scores the curated domains with runs of two or more spaces, tabs or no-break spaces
collapsed to one space (reported, not gated). Layout whitespace, such as the space-aligned tables in
legal annexes, costs a tokenizer without whitespace-run tokens one token per space, so this check
shows how much of a lead comes from layout rather than from the language.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from rai.text import RO_DIACRITICS
from rai.tokenization import encode_raw

CURATED = ("wiki", "legal", "books")
GATE = 0.20
WHITESPACE_RUN = re.compile(r"[ \t\u00a0]{2,}")


def collapse_whitespace(text: str) -> str:
    """Runs of two or more spaces, tabs or no-break spaces become one space; newlines are kept."""
    return WHITESPACE_RUN.sub(" ", text)


@dataclass
class DocCounts:
    chars: list[int]
    nbytes: list[int]
    tokens: list[int]
    roundtrip_failures: int
    dia_in: int
    dia_out: int


def count(tok, texts: list[str]) -> DocCounts:
    """Per-document counts for one tokenizer (a `tokenizers.Tokenizer`); texts are already normalised."""
    c = DocCounts([], [], [], 0, 0, 0)
    for t in texts:
        ids = encode_raw(tok, t)
        dec = tok.decode(ids, skip_special_tokens=False)
        c.chars.append(len(t))
        c.nbytes.append(len(t.encode("utf-8")))
        c.tokens.append(len(ids))
        c.roundtrip_failures += dec != t
        c.dia_in += sum(ch in RO_DIACRITICS for ch in t)
        c.dia_out += sum(ch in RO_DIACRITICS for ch in dec)
    return c


def summary(c: DocCounts) -> dict:
    ntok, chars, nbytes = sum(c.tokens), sum(c.chars), sum(c.nbytes)
    return {
        "docs": len(c.tokens),
        "chars": chars,
        "tokens": ntok,
        "chars_per_token": chars / ntok if ntok else 0.0,
        "bytes_per_token": nbytes / ntok if ntok else 0.0,
        "roundtrip_failures": c.roundtrip_failures,
        "diacritics_kept": c.dia_out / c.dia_in if c.dia_in else 1.0,
    }


def reduction(cand: list[int], base: list[int], resamples: int = 1000, seed: int = 0) -> dict:
    """1 - sum(cand) / sum(base), with a 95% paired-bootstrap interval over documents."""
    if len(cand) != len(base) or not cand:
        raise ValueError("paired counts must be non-empty and of equal length")
    point = 1 - sum(cand) / sum(base)
    rng, n, stats = random.Random(seed), len(cand), []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        b = sum(base[i] for i in idx)
        stats.append(1 - sum(cand[i] for i in idx) / b if b else 0.0)
    stats.sort()
    lo = stats[int(0.025 * (resamples - 1))] if stats else point
    hi = stats[int(0.975 * (resamples - 1))] if stats else point
    return {"reduction": point, "lo": lo, "hi": hi}


def _pool(counts: dict[str, DocCounts], domains) -> DocCounts | None:
    parts = [counts[d] for d in domains if d in counts]
    if not parts:
        return None
    return DocCounts(
        [x for p in parts for x in p.chars], [x for p in parts for x in p.nbytes], [x for p in parts for x in p.tokens],
        sum(p.roundtrip_failures for p in parts), sum(p.dia_in for p in parts), sum(p.dia_out for p in parts),
    )


def gate_report(
    candidates: dict[str, object], baselines: dict[str, object], references: dict[str, object],
    domains: dict[str, list[str]], gate: float = GATE, resamples: int = 1000,
) -> dict:
    """Score every tokenizer on every domain; compare candidates with baselines; decide pass or fail.

    `domains` maps a domain name to its texts, already normalised with `rai.text.normalize`: our
    tokenizers normalise, so raw cedilla text would count as a round-trip failure. ValueError if a name
    is given in two roles (it would be compared with itself) or a domain is named "curated".
    """
    names = [*candidates, *baselines, *references]
    if dup := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"tokenizers given in two roles (candidate, baseline, reference): {dup}")
    if "curated" in domains:
        raise ValueError('"curated" is the pooled wiki+legal+books set; name the domain otherwise')
    every = {**candidates, **baselines, **references}
    counts = {name: {d: count(tok, texts) for d, texts in domains.items()} for name, tok in every.items()}
    for name in every:
        if (pooled := _pool(counts[name], CURATED)) is not None:
            counts[name]["curated"] = pooled
    report = {"gate": gate, "curated_domains": [d for d in CURATED if d in domains], "tokenizers": {}}
    for name in every:
        role = "candidate" if name in candidates else "baseline" if name in baselines else "reference"
        entry = {"role": role, "domains": {d: summary(c) for d, c in counts[name].items()}}
        if role == "candidate":
            vs = {
                b: {d: reduction(counts[name][d].tokens, counts[b][d].tokens, resamples) for d in counts[name]}
                for b in [*baselines, *references]
            }
            entry["vs"] = vs
            reasons = []
            if not baselines:
                reasons.append("no baselines given")
            if missing := [d for d in CURATED if d not in domains]:
                reasons.append(f"curated set incomplete: missing {', '.join(missing)}")
            for b in baselines:
                r = vs[b].get("curated")
                if r is not None and r["reduction"] < gate:
                    reasons.append(f"curated reduction vs {b} is {r['reduction']:.2%}, below {gate:.0%}")
            for d, c in counts[name].items():
                if d == "curated":  # repeats its parts
                    continue
                if c.roundtrip_failures:
                    reasons.append(f"{c.roundtrip_failures} round-trip failures on {d}")
                if c.dia_out != c.dia_in:
                    reasons.append(f"diacritics not kept on {d}")
            entry["pass"] = not reasons
            entry["fail_reasons"] = sorted(set(reasons))
        report["tokenizers"][name] = entry
    report["whitespace_collapsed"] = _collapsed_report(candidates, baselines, references, domains, resamples)
    return report


def _collapsed_report(candidates, baselines, references, domains, resamples) -> dict:
    """The curated domains with whitespace runs collapsed: characters per token and, for candidates,
    token reduction against every baseline and reference. Reported, not gated."""
    curated = [d for d in CURATED if d in domains]
    if not curated:
        return {"domains": [], "runs": {}, "tokenizers": {}}
    collapsed = {d: [collapse_whitespace(t) for t in domains[d]] for d in curated}
    runs = {d: {"runs": sum(len(WHITESPACE_RUN.findall(t)) for t in domains[d]),
                "chars_removed": sum(len(t) for t in domains[d]) - sum(len(t) for t in collapsed[d])}
            for d in curated}
    every = {**candidates, **baselines, **references}
    counts = {name: {d: count(tok, collapsed[d]) for d in curated} for name, tok in every.items()}
    for name in every:
        counts[name]["curated"] = _pool(counts[name], curated)
    out = {}
    for name in every:
        entry = {"chars_per_token": {d: summary(c)["chars_per_token"] for d, c in counts[name].items()}}
        if name in candidates:
            entry["vs"] = {b: {d: reduction(counts[name][d].tokens, counts[b][d].tokens, resamples)
                               for d in counts[name]} for b in [*baselines, *references]}
        out[name] = entry
    return {"domains": [*curated, "curated"], "runs": runs, "tokenizers": out}


def render_markdown(report: dict) -> str:
    toks = report["tokenizers"]
    domains = list(next(iter(toks.values()))["domains"]) if toks else []
    curated = set(report["curated_domains"]) | {"curated"}
    lines = [
        "# Tokenizer gate report\n",
        (f"Gate: at least {report['gate']:.0%} fewer tokens than each baseline on the curated set "
        f"({', '.join(report['curated_domains']) or 'none'}), and no round-trip failure or lost diacritic on any "
        "domain. Domains marked (not gated) are reported for token reduction only.\n"),
    ]
    if report.get("not_for_gate"):
        lines.append(f"**Not for the gate:** {'; '.join(report['not_for_gate'])}.\n")
    head = [d + ("" if d in curated else " (not gated)") for d in domains]
    lines += ["## Characters per token\n", "| tokenizer | role |" + "".join(f" {h} |" for h in head),
              "|---|---|" + "---:|" * len(domains)]
    order = {"candidate": 0, "baseline": 1, "reference": 2}
    ranked = sorted(toks.items(), key=lambda kv: (order[kv[1]["role"]], kv[0]))
    for name, e in ranked:
        lines.append(f"| {name} | {e['role']} | " + " | ".join(
            f"{e['domains'][d]['chars_per_token']:.3f}" for d in domains) + " |")
    lines += ["\n## Counts and checks\n",
              "| tokenizer | domain | docs | tokens | bytes/token | round-trip failures | diacritics kept |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name, e in ranked:
        for d in domains:
            r = e["domains"][d]
            lines.append(f"| {name} | {d} | {r['docs']:,} | {r['tokens']:,} | {r['bytes_per_token']:.3f} "
                         f"| {r['roundtrip_failures']} | {r['diacritics_kept']:.4f} |")
    lines.append("\n## Token reduction against baselines (95% paired-bootstrap interval)\n")
    if not any(e["role"] == "candidate" for e in toks.values()):
        lines.append("No candidates scored.\n")
    for name, e in ranked:
        if e["role"] != "candidate":
            continue
        verdict = "**pass**" if e["pass"] else "**fail**: " + "; ".join(e["fail_reasons"])
        lines += [f"### {name}: {verdict}\n", "| vs |" + "".join(f" {d} |" for d in domains), "|---|" + "---:|" * len(domains)]
        for b, rows in e["vs"].items():
            role = toks[b]["role"]
            lines.append(f"| {b}{' (reference)' if role == 'reference' else ''} | " + " | ".join(
                f"{rows[d]['reduction']:+.1%} [{rows[d]['lo']:+.1%}, {rows[d]['hi']:+.1%}]" for d in domains) + " |")
        lines.append("")
    lines += _render_collapsed(report, ranked)
    return "\n".join(lines) + "\n"


def _render_collapsed(report: dict, ranked: list) -> list[str]:
    wc = report.get("whitespace_collapsed")
    if not wc or not wc["domains"]:
        return []
    doms = wc["domains"]
    lines = [
        "## Whitespace-collapsed check (reported, not gated)\n",
        ("The curated domains again, with every run of two or more spaces, tabs or no-break spaces collapsed to "
         "one space. A tokenizer without whitespace-run tokens spends one token per space, so layout (for "
         "example the space-aligned tables in legal annexes) can make a lead look larger than it is on the "
         "language itself. Runs collapsed: " + "; ".join(
            f"{d} {r['runs']:,} runs, {r['chars_removed']:,} characters removed" for d, r in wc["runs"].items())
         + ".\n"),
        "| tokenizer | role |" + "".join(f" {d} |" for d in doms), "|---|---|" + "---:|" * len(doms),
    ]
    toks = report["tokenizers"]
    for name, e in ranked:
        cpt = wc["tokenizers"][name]["chars_per_token"]
        lines.append(f"| {name} | {e['role']} | " + " | ".join(f"{cpt[d]:.3f}" for d in doms) + " |")
    others = [n for n, e in ranked if e["role"] != "candidate"]
    if any(e["role"] == "candidate" for _, e in ranked):
        lines += ["\nCurated token reduction, whitespace collapsed (95% paired-bootstrap interval):\n",
                  "| candidate |" + "".join(
                      f" vs {b}{' (reference)' if toks[b]['role'] == 'reference' else ''} |" for b in others),
                  "|---|" + "---:|" * len(others)]
        for name, e in ranked:
            if e["role"] != "candidate":
                continue
            vs = wc["tokenizers"][name]["vs"]
            lines.append(f"| {name} | " + " | ".join(
                f"{vs[b]['curated']['reduction']:+.1%} [{vs[b]['curated']['lo']:+.1%}, {vs[b]['curated']['hi']:+.1%}]"
                for b in others) + " |")
    lines.append("")
    return lines
