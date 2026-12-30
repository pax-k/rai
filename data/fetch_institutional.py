"""Rate-limited, robots/TDM-respecting institutional text fetcher (roadmap S2 / S3, ADR 0001).

Writes corpora/institutional/<publisher>.jsonl + manifest.json recording URL, fetch date,
reuse terms, and sha256. Never fetches live pages unless explicitly invoked with URLs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rai.manifest import file_sha256, run_record, write_manifest
from rai.text import mask_pii, normalize

DEFAULT_USER_AGENT = "RaiResearchBot/0.1 (+https://github.com/pax-k/rai; Romanian open LLM research)"

PUBLISHERS: dict[str, dict[str, str]] = {
    "legislatie_just": {
        "base_url": "https://legislatie.just.ro",
        "licence": "Public sector legislation (Legea 8/1996 art. 9 — official legislative texts)",
    },
    "monitorul_oficial": {
        "base_url": "https://monitoruloficial.ro",
        "licence": "Official Gazette public-sector texts (check per-series reuse terms)",
    },
    "parlament": {
        "base_url": "https://www.cdep.ro",
        "licence": "Parliamentary transcripts (public-sector reuse; verify TDM headers)",
    },
}


@dataclass(frozen=True)
class FetchedRecord:
    id: str
    url: str
    publisher: str
    text: str
    fetched_at: str
    reuse_terms: str
    sha256: str


def has_tdm_opt_out(headers: dict[str, str], html: str = "") -> bool:
    """Return True if HTTP headers or HTML meta tags declare a TDM / AI opt-out."""
    lower_headers = {k.lower(): v.lower() for k, v in headers.items()}
    if lower_headers.get("tdm-reservation") == "1":
        return True
    x_robots = lower_headers.get("x-robots-tag", "")
    if any(tok in x_robots for tok in ("noai", "noimageai", "noindex")):
        return True
    low_html = html[:4096].lower()
    return any(tok in low_html for tok in ('name="tdm-reservation" content="1"', 'content="noai"', "noai, noimageai"))


def check_robots_allowed(url: str, robots_txt: str, user_agent: str = DEFAULT_USER_AGENT) -> bool:
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(robots_txt.splitlines())
    return rp.can_fetch(user_agent, url)


def process_institutional_html(
    url: str,
    html: str,
    publisher: str,
    headers: dict[str, str] | None = None,
    *,
    fetched_at: str | None = None,
) -> FetchedRecord | None:
    """Extract, normalize, and PII-mask one institutional HTML page; returns None on TDM opt-out or empty text."""
    import trafilatura

    if has_tdm_opt_out(headers or {}, html):
        return None
    extracted = trafilatura.extract(html, include_tables=True, favor_recall=True, include_comments=False)
    if not extracted or not extracted.strip():
        return None
    clean, _ = mask_pii(normalize(extracted))
    ts = fetched_at or datetime.now(UTC).isoformat()
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    reuse = PUBLISHERS.get(publisher, {}).get("licence", "public-sector reuse; verify terms")
    rec_id = f"{publisher}:{digest[:16]}"
    return FetchedRecord(
        id=rec_id,
        url=url,
        publisher=publisher,
        text=clean,
        fetched_at=ts,
        reuse_terms=reuse,
        sha256=digest,
    )


def fetch_urls(
    publisher: str,
    urls: list[str],
    out_dir: Path,
    *,
    delay_s: float = 2.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Path:
    """Download URLs for one institutional publisher with rate limiting and robots/TDM checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{publisher}.jsonl"
    robots_cache: dict[str, str] = {}
    records: list[FetchedRecord] = []

    for i, url in enumerate(urls):
        if i > 0 and delay_s > 0:
            time.sleep(delay_s)
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in robots_cache:
            try:
                req = urllib.request.Request(f"{origin}/robots.txt", headers={"User-Agent": user_agent})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    robots_cache[origin] = resp.read().decode("utf-8", errors="ignore")
            except Exception:
                robots_cache[origin] = ""
        if robots_cache[origin] and not check_robots_allowed(url, robots_cache[origin], user_agent):
            continue
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(req, timeout=30) as resp:
            headers = dict(resp.headers.items())
            html = resp.read().decode("utf-8", errors="replace")
        rec = process_institutional_html(url, html, publisher, headers)
        if rec is not None:
            records.append(rec)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(
                json.dumps(
                    {
                        "id": r.id,
                        "text": r.text,
                        "metadata": {
                            "source": "institutional",
                            "publisher": r.publisher,
                            "url": r.url,
                            "fetched_at": r.fetched_at,
                            "reuse_terms": r.reuse_terms,
                            "sha256": r.sha256,
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    write_manifest(
        out_dir / f"{publisher}.manifest.json",
        {
            "publisher": publisher,
            "licence": PUBLISHERS.get(publisher, {}).get("licence", "public-sector reuse"),
            "verified": False,
            "docs": len(records),
            "output_sha256": file_sha256(out_jsonl),
            "run": run_record(),
        },
    )
    return out_jsonl


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--publisher", choices=sorted(PUBLISHERS), required=True)
    ap.add_argument("--urls-file", type=Path, required=True, help="Newline-separated list of URLs to fetch")
    ap.add_argument("--out", type=Path, default=Path("corpora/institutional"))
    ap.add_argument("--delay", type=float, default=2.0)
    args = ap.parse_args(argv)
    urls = [u.strip() for u in args.urls_file.read_text(encoding="utf-8").splitlines() if u.strip() and not u.startswith("#")]
    out = fetch_urls(args.publisher, urls, args.out, delay_s=args.delay)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
