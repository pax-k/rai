"""Rate-limited, robots/TDM-respecting institutional text fetcher (roadmap S2 / S3, ADR 0001).

Writes corpora/institutional/<publisher>.jsonl + manifest.json recording URL, fetch date,
reuse terms, and sha256. Never fetches live pages unless explicitly invoked with URLs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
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


_CHARSET_HEADER_RE = re.compile(r"charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", re.IGNORECASE)
_META_CHARSET_RE = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", re.IGNORECASE)
_OPT_OUT_ROBOTS_TOKENS = frozenset({"noai", "noimageai", "noindex"})


class _MetaTagParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.metas: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "meta":
            self.metas.append({k.lower(): (v or "") for k, v in attrs})


def decode_html_bytes(raw: bytes, headers: dict[str, str] | None = None) -> str:
    """Decode raw HTML bytes honouring HTTP Content-Type and HTML <meta> charset before fallback."""
    candidates: list[str] = []
    if headers:
        for k, v in headers.items():
            if k.lower() == "content-type":
                m = _CHARSET_HEADER_RE.search(v)
                if m:
                    candidates.append(m.group(1).strip())
    m_meta = _META_CHARSET_RE.search(raw[:4096])
    if m_meta:
        candidates.append(m_meta.group(1).decode("ascii", errors="ignore").strip())
    candidates.append("utf-8")

    seen: set[str] = set()
    for enc in candidates:
        low = enc.lower()
        if not low or low in seen:
            continue
        seen.add(low)
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue

    try:
        from charset_normalizer import from_bytes

        best = from_bytes(raw).best()
        if best is not None:
            return str(best)
    except Exception:
        pass
    return raw.decode("utf-8", errors="replace")


def has_tdm_opt_out(headers: dict[str, str], html: str = "") -> bool:
    """Return True if HTTP headers or HTML <meta> tags declare a TDM / AI opt-out."""
    lower_headers = {k.lower(): v.strip().lower() for k, v in headers.items()}
    if lower_headers.get("tdm-reservation") == "1":
        return True
    x_robots = lower_headers.get("x-robots-tag", "")
    header_tokens = {tok.strip() for tok in re.split(r"[,;\s]+", x_robots) if tok.strip()}
    if header_tokens & _OPT_OUT_ROBOTS_TOKENS:
        return True
    if not html:
        return False
    parser = _MetaTagParser()
    try:
        parser.feed(html)
    except Exception:
        pass
    for meta in parser.metas:
        name = meta.get("name", "").strip().lower()
        content = meta.get("content", "").strip().lower()
        if name == "tdm-reservation" and content == "1":
            return True
        if name in {"robots", "googlebot", "bingbot", "gptbot"}:
            tokens = {tok.strip() for tok in re.split(r"[,;\s]+", content) if tok.strip()}
            if tokens & _OPT_OUT_ROBOTS_TOKENS:
                return True
    return False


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
            html = decode_html_bytes(resp.read(), headers)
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
    manifest_path = out_dir / "manifest.json"
    publishers_map: dict[str, dict] = {}
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("publishers"), dict):
                publishers_map.update(prev["publishers"])
        except Exception:
            pass
    pub_entry = {
        "publisher": publisher,
        "licence": PUBLISHERS.get(publisher, {}).get("licence", "public-sector reuse"),
        "verified": False,
        "docs": len(records),
        "output": out_jsonl.name,
        "output_sha256": file_sha256(out_jsonl),
    }
    publishers_map[publisher] = pub_entry
    write_manifest(
        manifest_path,
        {
            **pub_entry,
            "publishers": publishers_map,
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
