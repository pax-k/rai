"""Tokenizer gate report (ADR 0002, ADR 0006; specs/001-tokenizer-candidates).

Per domain: characters and bytes per token, round-trip failures and diacritics kept. Against each
baseline: token reduction 1 - tokens(candidate) / tokens(baseline), with a 95% paired-bootstrap interval
over documents. A candidate passes when, on the curated set (Wikipedia, legal text and books pooled),
its reduction is at least the gate (20%) against every baseline, and it has no round-trip failure and
keeps every diacritic. Web text is reported, not gated.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from rai.text import RO_DIACRITICS
from rai.tokenization import encode_raw

CURATED = ("wiki", "legal", "books")
GATE = 0.20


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
    tokenizers normalise, so raw cedilla text would count as a round-trip failure.
    """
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
            if "curated" not in counts[name]:
                reasons.append("no curated domain (wiki, legal, books) given")
            for b in baselines:
                r = vs[b].get("curated")
                if r is not None and r["reduction"] < gate:
                    reasons.append(f"curated reduction vs {b} is {r['reduction']:.1%}, below {gate:.0%}")
            for d, c in counts[name].items():
                if c.roundtrip_failures:
                    reasons.append(f"{c.roundtrip_failures} round-trip failures on {d}")
                if c.dia_out != c.dia_in:
                    reasons.append(f"diacritics not kept on {d}")
            entry["pass"] = not reasons
            entry["fail_reasons"] = sorted(set(reasons))
        report["tokenizers"][name] = entry
    return report


def render_markdown(report: dict) -> str:
    toks = report["tokenizers"]
    domains = list(next(iter(toks.values()))["domains"]) if toks else []
    curated = set(report["curated_domains"]) | {"curated"}
    intro = (f"# Tokenizer gate report\n\nGate: at least {report['gate']:.0%} fewer tokens than each baseline on "
             f"the curated set ({', '.join(report['curated_domains']) or 'none'}). Other domains are not gated.\n")
    lines = [intro]
    lines += ["## Characters per token\n", "| tokenizer | role | " + " | ".join(
        d + ("" if d in curated else " (not gated)") for d in domains) + " |",
        "|---|---|" + "---:|" * len(domains)]
    for name, e in sorted(toks.items(), key=lambda kv: kv[1]["role"]):
        lines.append(f"| {name} | {e['role']} | " + " | ".join(
            f"{e['domains'][d]['chars_per_token']:.3f}" for d in domains) + " |")
    lines.append("\n## Token reduction against baselines (95% paired-bootstrap interval)\n")
    for name, e in toks.items():
        if e["role"] != "candidate":
            continue
        verdict = "**pass**" if e["pass"] else "**fail**: " + "; ".join(e["fail_reasons"])
        lines += [f"### {name}: {verdict}\n", "| vs | " + " | ".join(domains) + " |", "|---|" + "---:|" * len(domains)]
        for b, rows in e["vs"].items():
            role = toks[b]["role"]
            lines.append(f"| {b}{' (reference)' if role == 'reference' else ''} | " + " | ".join(
                f"{rows[d]['reduction']:+.1%} [{rows[d]['lo']:+.1%}, {rows[d]['hi']:+.1%}]" for d in domains) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"
