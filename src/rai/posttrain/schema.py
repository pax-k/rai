"""Canonical SFT and DPO record schemas and JSONL helpers.

Every post-training data source — external datasets, third-party synthetic generators
(sdg_hub, curator, DataDesigner, distilabel, synthetic-data-kit, CuratorKIT), the built-in
OpenAI-compatible generator, or hand-curated local files — normalises into these two
schemas before entering `prepare` and `train`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
VALID_METHODS = frozenset({"sft", "dpo"})


class SchemaError(ValueError):
    """Raised when a post-training record violates the canonical SFT or DPO contract."""


def canonical_record_id(payload: dict[str, Any], prefix: str = "") -> str:
    """Deterministic content hash ID for resumable generation and deduplication."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()[:16]
    return f"{prefix}-{digest}" if prefix else digest


def validate_messages(
    messages: Any,
    *,
    field: str = "messages",
    allowed_roles: frozenset[str] = VALID_ROLES,
    min_turns: int = 1,
) -> list[dict[str, Any]]:
    """Validate a list of chat messages and return a shallow-normalized copy."""
    if not isinstance(messages, list) or len(messages) < min_turns:
        raise SchemaError(f"{field} must be a list with at least {min_turns} message(s)")

    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise SchemaError(f"{field}[{idx}] must be a JSON object")
        role = msg.get("role")
        if role not in allowed_roles:
            raise SchemaError(f"{field}[{idx}].role={role!r} not in {sorted(allowed_roles)}")
        content = msg.get("content")
        tool_calls = msg.get("tool_calls")
        if content is None and not tool_calls:
            raise SchemaError(f"{field}[{idx}] must have string 'content' or 'tool_calls'")
        if content is not None and not isinstance(content, str):
            raise SchemaError(f"{field}[{idx}].content must be a string")
        if isinstance(content, str) and not content.strip() and not tool_calls:
            raise SchemaError(f"{field}[{idx}].content is empty")

        clean: dict[str, Any] = {"role": role, "content": content or ""}
        if msg.get("reasoning_content") is not None:
            if not isinstance(msg["reasoning_content"], str):
                raise SchemaError(f"{field}[{idx}].reasoning_content must be a string")
            clean["reasoning_content"] = msg["reasoning_content"]
        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise SchemaError(f"{field}[{idx}].tool_calls must be a list")
            clean["tool_calls"] = tool_calls
        out.append(clean)
    return out


def _validate_common_fields(record: Any) -> tuple[str, str, str, dict[str, Any]]:
    if not isinstance(record, dict):
        raise SchemaError("record must be a JSON object")
    source = record.get("source")
    if not isinstance(source, str) or not source.strip():
        raise SchemaError("record.source must be a non-empty string")
    licence = record.get("licence")
    if not isinstance(licence, str) or not licence.strip():
        raise SchemaError("record.licence must be a non-empty string")
    meta = record.get("meta")
    if meta is None:
        meta = {}
    elif not isinstance(meta, dict):
        raise SchemaError("record.meta must be a JSON object when present")
    rec_id = record.get("id")
    if rec_id is not None and (not isinstance(rec_id, str) or not rec_id.strip()):
        raise SchemaError("record.id must be a non-empty string when present")
    return rec_id or "", source.strip(), licence.strip(), dict(meta)


def validate_sft_record(record: Any) -> dict[str, Any]:
    """Validate and normalize a canonical SFT record."""
    rec_id, source, licence, meta = _validate_common_fields(record)
    messages = validate_messages(record.get("messages"), field="messages", min_turns=2)
    roles = [m["role"] for m in messages]
    if "assistant" not in roles:
        raise SchemaError("SFT record must include at least one 'assistant' message")
    if "user" not in roles:
        raise SchemaError("SFT record must include at least one 'user' message")
    if roles[-1] != "assistant":
        raise SchemaError("SFT record must end with an 'assistant' message")

    out: dict[str, Any] = {
        "id": rec_id or canonical_record_id({"messages": messages, "source": source}, prefix="sft"),
        "messages": messages,
        "source": source,
        "licence": licence,
        "meta": meta,
    }
    if "tools" in record and record["tools"] is not None:
        if not isinstance(record["tools"], list):
            raise SchemaError("record.tools must be a list when present")
        out["tools"] = record["tools"]
    return out


def validate_dpo_record(record: Any) -> dict[str, Any]:
    """Validate and normalize a canonical DPO preference record."""
    rec_id, source, licence, meta = _validate_common_fields(record)
    prompt = validate_messages(
        record.get("prompt"),
        field="prompt",
        allowed_roles=frozenset({"system", "user", "assistant", "tool"}),
        min_turns=1,
    )
    if prompt[-1]["role"] != "user":
        raise SchemaError("DPO record.prompt must end with a 'user' message")

    chosen = validate_messages(
        record.get("chosen"),
        field="chosen",
        allowed_roles=frozenset({"assistant"}),
        min_turns=1,
    )
    rejected = validate_messages(
        record.get("rejected"),
        field="rejected",
        allowed_roles=frozenset({"assistant"}),
        min_turns=1,
    )
    if chosen == rejected:
        raise SchemaError("DPO record.chosen and record.rejected must differ")

    return {
        "id": rec_id or canonical_record_id({"prompt": prompt, "chosen": chosen, "rejected": rejected}, prefix="dpo"),
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "source": source,
        "licence": licence,
        "meta": meta,
    }


def validate_record(record: Any, method: str) -> dict[str, Any]:
    """Validate a record against the requested post-training method ('sft' or 'dpo')."""
    if method == "sft":
        return validate_sft_record(record)
    if method == "dpo":
        return validate_dpo_record(record)
    raise SchemaError(f"unsupported method {method!r}; expected one of {sorted(VALID_METHODS)}")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from a .jsonl or .jsonl.gz file."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as e:
                raise SchemaError(f"{p}:{line_no}: invalid JSON: {e}") from e
            if not isinstance(obj, dict):
                raise SchemaError(f"{p}:{line_no}: expected JSON object, got {type(obj).__name__}")
            yield obj


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]], *, append: bool = False) -> int:
    """Write JSONL atomically (or append when resuming), returning the count written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    if append:
        with open(p, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        return count

    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, p)
    return count
