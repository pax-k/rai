"""Private fresh Romanian question set loader and validator (roadmap E5, ADR 0003).

Strictly enforces that fresh questions are loaded ONLY from a local private path,
never from a Hugging Face Hub repo ID or tracked public directory.
"""

from __future__ import annotations

import json
import os
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rai.text import cedilla_count

DEFAULT_PRIVATE_PATH = Path("eval/private/ro_fresh.jsonl")
REQUIRED_FIELDS = ("id", "domain", "question", "choices", "answer_idx")


@dataclass(frozen=True)
class FreshQuestion:
    id: str
    domain: str
    question: str
    choices: tuple[str, ...]
    answer_idx: int


def _is_git_tracked(path: Path) -> bool:
    """Return True if `path` is tracked by git in its containing repository."""
    try:
        resolved = path.resolve()
        res = subprocess.run(
            ["git", "-C", str(resolved.parent), "ls-files", "--error-unmatch", resolved.name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def resolve_private_path(path: str | Path | None = None) -> Path:
    raw = str(path) if path is not None else os.getenv("RAI_FRESH_EVAL_PATH", str(DEFAULT_PRIVATE_PATH))
    # Refuse Hub repo IDs or URLs
    if raw.startswith(("http://", "https://", "hf://")):
        raise ValueError(f"E5 fresh questions must be local private files, never remote URLs: {raw!r}")
    p = Path(raw)
    if not p.is_file():
        raise FileNotFoundError(
            f"private fresh question file not found at {p}; set RAI_FRESH_EVAL_PATH to a local private JSONL"
        )
    parts_lower = [part.lower() for part in p.resolve().parts]
    if "public" in parts_lower:
        raise ValueError(f"refusing to load private fresh questions from a public path: {p}")
    for i in range(len(parts_lower) - 1):
        if parts_lower[i] == "eval" and parts_lower[i + 1] == "tasks":
            raise ValueError(f"refusing to load private fresh questions from tracked eval/tasks directory: {p}")
    if _is_git_tracked(p):
        raise ValueError(f"refusing to load private fresh questions from a git-tracked file: {p}")
    return p


def load_fresh_questions(path: str | Path | None = None) -> list[FreshQuestion]:
    p = resolve_private_path(path)
    out: list[FreshQuestion] = []
    seen: set[str] = set()
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        for k in REQUIRED_FIELDS:
            if k not in row:
                raise ValueError(f"{p}:{lineno}: missing required field {k!r}")
        qid = str(row["id"]).strip()
        if not qid or qid in seen:
            raise ValueError(f"{p}:{lineno}: invalid or duplicate id {qid!r}")
        seen.add(qid)
        choices = tuple(str(c) for c in row["choices"])
        idx = int(row["answer_idx"])
        if len(choices) < 2 or not (0 <= idx < len(choices)):
            raise ValueError(f"{p}:{lineno}: invalid choices/answer_idx ({len(choices)} choices, idx={idx})")
        for text in (str(row["question"]), *choices):
            if unicodedata.normalize("NFC", text) != text:
                raise ValueError(f"{p}:{lineno}: non-NFC text in {qid}")
            if cedilla_count(text) > 0:
                raise ValueError(f"{p}:{lineno}: legacy cedilla ş/ţ in {qid}")
        out.append(
            FreshQuestion(
                id=qid,
                domain=str(row["domain"]).strip(),
                question=str(row["question"]),
                choices=choices,
                answer_idx=idx,
            )
        )
    return out
