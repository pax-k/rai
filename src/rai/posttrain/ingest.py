"""Schema adapters for ingesting external datasets and third-party synthetic generators.

Supports outputs from any open-source generator or dataset repository:
- `canonical`: already in Rai SFT or DPO schema
- `messages`: OpenAI / TRL chat messages (`{"messages": [...]}`)
- `sharegpt`: ShareGPT conversations (`{"conversations": [{"from": "human", "value": ...}]}`)
- `alpaca`: Alpaca-style (`instruction`, optional `input`, `output`, optional `system`)
- `qa`: Document-QA / CoT outputs (`question`/`prompt`, `answer`/`response`, optional `context`) —
  matches `meta-llama/synthetic-data-kit`, `Red-Hat-AI-Innovation-Team/sdg_hub`, `bespokelabsai/curator`
- `dpo_strings`: `prompt`, `chosen`, `rejected` as plain strings or message lists —
  matches `argilla-io/distilabel`, `NVIDIA-NeMo/DataDesigner`, `Lexsi-Labs/CuratorKIT`, TRL

Any custom column layout can be mapped via `column_map` in the source YAML config without writing code.
"""

from __future__ import annotations

import glob
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rai.posttrain.schema import SchemaError, iter_jsonl, validate_record, write_jsonl

SUPPORTED_FORMATS = frozenset({"canonical", "messages", "sharegpt", "alpaca", "qa", "dpo_strings"})

_RAI_PILOT_META_KEYS = (
    "schema_version",
    "language",
    "domain",
    "author",
    "creation_method",
    "requires_specialist",
    "specialist_approved",
    "review_status",
    "reviews",
)

_SHAREGPT_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "tool": "tool",
    "observation": "tool",
}


def _iter_raw_rows(
    path: str,
    *,
    split: str | None = None,
    config_name: str | None = None,
    strict_json: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield raw dict rows from local .jsonl(.gz), .parquet, .json, glob patterns, or `hf://` datasets."""
    if path.startswith("hf://"):
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise RuntimeError("reading hf:// sources requires the `posttrain` extra (`uv sync --extra posttrain`)") from e
        repo_id = path[len("hf://") :]
        ds = load_dataset(repo_id, name=config_name, split=split or "train")
        for row in ds:
            yield dict(row)
        return

    matched = sorted(glob.glob(path, recursive=True))
    if not matched and Path(path).is_file():
        matched = [path]
    if not matched:
        raise FileNotFoundError(f"no files match source path: {path}")

    for file_path in matched:
        p = Path(file_path)
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            for row in pq.read_table(p).to_pylist():
                yield dict(row)
        elif p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for row in data:
                    if isinstance(row, dict):
                        yield row
            elif isinstance(data, dict):
                yield data
            else:
                raise SchemaError(f"{p}: expected JSON array or object")
        else:
            yield from iter_jsonl(p, strict=strict_json)


def _apply_column_map(row: dict[str, Any], column_map: dict[str, str]) -> dict[str, Any]:
    if not column_map:
        return row
    out = dict(row)
    for target_key, source_key in column_map.items():
        if source_key in row:
            out[target_key] = row[source_key]
    return out


def _as_messages(value: Any, *, default_role: str) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"role": default_role, "content": value}]
    if isinstance(value, dict) and "role" in value and "content" in value:
        return [value]
    if isinstance(value, list):
        return value
    raise SchemaError(f"cannot coerce {type(value).__name__} to chat messages")


def map_row(
    row: dict[str, Any],
    *,
    method: str,
    fmt: str,
    source: str,
    licence: str,
    column_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Map one raw dict row from an external dataset/generator into a validated canonical record."""
    if fmt not in SUPPORTED_FORMATS:
        raise SchemaError(f"unsupported source format {fmt!r}; expected one of {sorted(SUPPORTED_FORMATS)}")
    r = _apply_column_map(row, column_map or {})
    meta = dict(r.get("meta") or {}) if isinstance(r.get("meta"), dict) else {}
    for k in _RAI_PILOT_META_KEYS:
        if k in r and k not in meta:
            meta[k] = r[k]

    # Interop with `sft-quality-toolkit` (US `license` spelling): explicit null/empty
    # must never silently inherit a permissive source-level fallback licence.
    if "license" in r and "licence" not in r:
        raw_lic = r["license"]
        if not isinstance(raw_lic, str) or not raw_lic.strip():
            raise SchemaError("record.license is null or empty")
        resolved_licence = raw_lic.strip()
    elif "licence" in r:
        raw_lic = r["licence"]
        if not isinstance(raw_lic, str) or not raw_lic.strip():
            raise SchemaError("record.licence is null or empty")
        resolved_licence = raw_lic.strip()
    else:
        resolved_licence = licence

    if fmt == "canonical":
        candidate = {
            **r,
            "source": r.get("source") or source,
            "licence": resolved_licence,
            "meta": meta,
        }
        return validate_record(candidate, method)

    if method == "sft":
        if fmt == "messages":
            messages = r.get("messages")
        elif fmt == "sharegpt":
            conv = r.get("conversations")
            if not isinstance(conv, list):
                raise SchemaError("sharegpt row missing 'conversations' list")
            messages = []
            for turn in conv:
                if not isinstance(turn, dict):
                    raise SchemaError("sharegpt turn must be an object")
                raw_role = str(turn.get("from", turn.get("role", ""))).lower()
                role = _SHAREGPT_ROLE_MAP.get(raw_role)
                if not role:
                    raise SchemaError(f"unrecognized sharegpt role {raw_role!r}")
                content = turn.get("value", turn.get("content", ""))
                messages.append({"role": role, "content": str(content)})
        elif fmt == "alpaca":
            inst = str(r.get("instruction", "")).strip()
            inp = str(r.get("input", "") or "").strip()
            out_text = str(r.get("output", "")).strip()
            user_content = f"{inst}\n\n{inp}" if inp else inst
            messages = []
            if sys_text := str(r.get("system", "") or "").strip():
                messages.append({"role": "system", "content": sys_text})
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": out_text})
        elif fmt == "qa":
            q = str(r.get("question", r.get("prompt", "")) or "").strip()
            ctx = str(r.get("context", "") or "").strip()
            a = str(r.get("answer", r.get("response", "")) or "").strip()
            user_content = f"{ctx}\n\n{q}" if ctx and q else (q or ctx)
            messages = []
            if sys_text := str(r.get("system", "") or "").strip():
                messages.append({"role": "system", "content": sys_text})
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": a})
        else:
            raise SchemaError(f"format {fmt!r} is not valid for method='sft'")

        candidate = {
            "id": r.get("id"),
            "messages": messages,
            "source": r.get("source") or source,
            "licence": resolved_licence,
            "meta": meta,
        }
        if "tools" in r and r["tools"] is not None:
            candidate["tools"] = r["tools"]
        return validate_record(candidate, "sft")

    if method == "dpo":
        if fmt != "dpo_strings":
            raise SchemaError(f"format {fmt!r} is not valid for method='dpo'; use 'canonical' or 'dpo_strings'")
        prompt = _as_messages(r.get("prompt"), default_role="user")
        if (sys_text := str(r.get("system", "") or "").strip()) and (
            not prompt or prompt[0].get("role") != "system"
        ):
            prompt = [{"role": "system", "content": sys_text}, *prompt]
        chosen = _as_messages(r.get("chosen"), default_role="assistant")
        rejected = _as_messages(r.get("rejected"), default_role="assistant")
        candidate = {
            "id": r.get("id"),
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "source": r.get("source") or source,
            "licence": resolved_licence,
            "meta": meta,
        }
        return validate_record(candidate, "dpo")

    raise SchemaError(f"unsupported method {method!r}")


def ingest_source(
    source_cfg: dict[str, Any],
    *,
    method: str,
    on_error: str = "skip",
    strict_json: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load and normalize one source entry into canonical records + drop counters."""
    records: list[dict[str, Any]] = []
    stats = {"read": 0, "kept": 0, "dropped_schema": 0}
    max_rows = source_cfg.get("max_rows")

    for raw in _iter_raw_rows(
        source_cfg["path"],
        split=source_cfg.get("split"),
        config_name=source_cfg.get("dataset_config"),
        strict_json=strict_json,
    ):
        stats["read"] += 1
        try:
            rec = map_row(
                raw,
                method=method,
                fmt=source_cfg.get("format", "canonical"),
                source=source_cfg["name"],
                licence=source_cfg["licence"],
                column_map=source_cfg.get("column_map"),
            )
        except SchemaError:
            if on_error == "raise":
                raise
            stats["dropped_schema"] += 1
            continue
        records.append(rec)
        stats["kept"] += 1
        if max_rows is not None and stats["kept"] >= max_rows:
            break

    return records, stats


def ingest_to_jsonl(
    source_cfg: dict[str, Any],
    out_path: str | Path,
    *,
    method: str,
    on_error: str = "skip",
    strict_json: bool = False,
) -> dict[str, Any]:
    """Ingest a source and write canonical JSONL to `out_path`, returning stats."""
    records, stats = ingest_source(source_cfg, method=method, on_error=on_error, strict_json=strict_json)
    write_jsonl(out_path, records)
    return {"source": source_cfg["name"], "output": str(out_path), **stats}
