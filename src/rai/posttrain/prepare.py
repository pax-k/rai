"""Mandatory hygiene, decontamination, length-filtering, and splitting gate before training.

Every SFT or DPO dataset passes through `prepare_dataset` before entering `train.py`:
1. Ingest all configured sources (via `rai.posttrain.ingest`) with optional `max_rows` & `repeat`.
2. Licence gate: every source must declare a licence; `strict_release=True` fails on unverified sources.
3. Text hygiene: `rai.text.normalize` (NFC, cedilla -> comma-below) and `rai.text.mask_cnp` on every turn.
4. Prompt deduplication (normalized prompt hash, keeping first occurrence).
5. Decontamination against configured eval paths using BOTH exact and diacritic-folded word n-grams.
6. Chat template rendering check + tokenizer `max_seq_len` gate.
7. Deterministic source-stratified train/val split + `stats.json` + `manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from rai.io import iter_items
from rai.manifest import config_record, run_record, write_manifest
from rai.posttrain.ingest import ingest_source
from rai.posttrain.schema import SchemaError, validate_record, write_jsonl
from rai.text import cedilla_count, mask_cnp, normalize, word_ngrams
from rai.tokenization import CHAT_TEMPLATE_PATH


class LicenceGateError(ValueError):
    """Raised when `--strict-release` encounters a source without a verified licence."""


def fold_diacritics(text: str) -> str:
    """Strip combining diacritical marks after NFKD decomposition for diacritic-folded decontamination."""
    decomposed = unicodedata.normalize("NFKD", normalize(text))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _build_decontam_index(
    paths: list[str],
    *,
    text_keys: list[str] | None,
    n: int,
) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]], int]:
    """Build exact and diacritic-folded n-gram sets from configured evaluation benchmark files."""
    if not paths:
        return set(), set(), 0
    exact_grams: set[tuple[str, ...]] = set()
    folded_grams: set[tuple[str, ...]] = set()
    item_count = 0
    for text in iter_items(paths, text_keys=text_keys or None):
        item_count += 1
        exact_grams.update(word_ngrams(text, n))
        folded_grams.update(word_ngrams(fold_diacritics(text), n))
    return exact_grams, folded_grams, item_count


def _record_all_text(record: dict[str, Any], method: str) -> str:
    if method == "sft":
        return "\n".join(m.get("content", "") for m in record["messages"])
    parts = [m.get("content", "") for m in record["prompt"]]
    parts.extend(m.get("content", "") for m in record["chosen"])
    parts.extend(m.get("content", "") for m in record["rejected"])
    return "\n".join(parts)


def _prompt_dedup_key(record: dict[str, Any], method: str) -> str:
    if method == "sft":
        prompt_turns = [m for m in record["messages"] if m["role"] != "assistant"]
        # Use all non-final assistant turns + user turns so multi-turn chats with distinct follow-ups survive.
        basis = record["messages"][:-1] if len(record["messages"]) > 1 else prompt_turns
    else:
        basis = record["prompt"]
    normalized = [(m["role"], " ".join(normalize(m.get("content", "")).casefold().split())) for m in basis]
    blob = json.dumps(normalized, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _clean_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    """Normalize NFC/comma-below and mask CNPs across all turns; return (cleaned, cedillas, cnps)."""
    cleaned: list[dict[str, Any]] = []
    total_cedillas = 0
    total_cnps = 0
    for msg in messages:
        content = msg.get("content", "")
        total_cedillas += cedilla_count(content)
        norm = normalize(content)
        masked, n_cnp = mask_cnp(norm)
        total_cnps += n_cnp
        new_msg = {**msg, "content": masked}
        if msg.get("reasoning_content"):
            rc = msg["reasoning_content"]
            total_cedillas += cedilla_count(rc)
            rc_masked, rc_cnp = mask_cnp(normalize(rc))
            total_cnps += rc_cnp
            new_msg["reasoning_content"] = rc_masked
        cleaned.append(new_msg)
    return cleaned, total_cedillas, total_cnps


def _load_template_and_tokenizer(model_cfg: dict[str, Any]):
    """Load HF tokenizer if configured, else a lightweight Jinja2 renderer for chat_template checks."""
    tok_path = model_cfg.get("tokenizer") or model_cfg.get("base")
    template_path = Path(model_cfg.get("chat_template") or CHAT_TEMPLATE_PATH)
    template_text = template_path.read_text(encoding="utf-8") if template_path.is_file() else None

    if tok_path and Path(str(tok_path)).exists():
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(tok_path))
        if template_text and not hf_tok.chat_template:
            hf_tok.chat_template = template_text
        return hf_tok, None

    # Offline fallback when no local tokenizer directory is configured (e.g. smoke tests).
    import jinja2

    env = jinja2.Environment(autoescape=False)
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    compiled = env.from_string(template_text or CHAT_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return None, compiled


def _render_and_count_tokens(
    record: dict[str, Any],
    *,
    method: str,
    hf_tok: Any,
    jinja_tpl: Any,
) -> int:
    """Render record with chat_template and return token count (exact if HF tokenizer, word estimate else)."""
    if method == "sft":
        conversations = [(record["messages"], record.get("tools"))]
    else:
        conversations = [
            (record["prompt"] + record["chosen"], None),
            (record["prompt"] + record["rejected"], None),
        ]

    max_len = 0
    for msgs, tools in conversations:
        if hf_tok is not None:
            kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": False}
            if tools:
                kwargs["tools"] = tools
            ids = hf_tok.apply_chat_template(msgs, **kwargs)
            length = len(ids["input_ids"]) if isinstance(ids, dict) else len(ids)
        else:
            rendered = jinja_tpl.render(messages=msgs, tools=tools, add_generation_prompt=False)
            # Conservative offline approximation (~1 token per 3.5 chars) when tokenizer is absent.
            length = max(1, int(len(rendered) / 3.5) + 1)
        max_len = max(max_len, length)
    return max_len


def _stratified_split(
    records: list[dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic train/val split stratified by `source`."""
    if val_ratio <= 0.0 or len(records) < 2:
        rng = random.Random(seed)
        shuffled = list(records)
        rng.shuffle(shuffled)
        return shuffled, []

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_source[rec["source"]].append(rec)

    rng = random.Random(seed)
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for src in sorted(by_source):
        bucket = list(by_source[src])
        rng.shuffle(bucket)
        n_val = max(1, round(len(bucket) * val_ratio)) if len(bucket) >= 2 else 0
        val.extend(bucket[:n_val])
        train.extend(bucket[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def prepare_dataset(
    recipe: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    strict_release: bool | None = None,
) -> dict[str, Any]:
    """Run the full prepare gate on a validated recipe and write train.jsonl, val.jsonl, stats & manifest."""
    method = recipe["method"]
    seed = int(recipe["seed"])
    sources = recipe["sources"]
    prep_cfg = recipe["prepare"]
    model_cfg = recipe["model"]
    max_seq_len = int(model_cfg["max_seq_len"])
    enforce_strict = prep_cfg["strict_release"] if strict_release is None else strict_release

    if not sources:
        raise ValueError("recipe.sources is empty; provide at least one source to prepare")

    if enforce_strict:
        unverified = [s["name"] for s in sources if not s.get("verified", False)]
        if unverified:
            raise LicenceGateError(
                f"strict_release enabled, refusing unverified source(s): {', '.join(unverified)}"
            )

    exact_grams, folded_grams, decontam_items = _build_decontam_index(
        prep_cfg["decontam_paths"],
        text_keys=prep_cfg.get("decontam_text_keys"),
        n=int(prep_cfg["decontam_ngram"]),
    )
    decontam_n = int(prep_cfg["decontam_ngram"])
    hf_tok, jinja_tpl = _load_template_and_tokenizer(model_cfg)

    seen_prompts: set[str] = set()
    kept_records: list[dict[str, Any]] = []
    per_source_stats: dict[str, dict[str, Any]] = {}
    counters = {
        "total_ingested": 0,
        "dropped_schema": 0,
        "dropped_review_status": 0,
        "dropped_fixture": 0,
        "dropped_duplicate": 0,
        "dropped_decontam_exact": 0,
        "dropped_decontam_folded": 0,
        "dropped_template_error": 0,
        "dropped_over_max_len": 0,
        "cedillas_normalized": 0,
        "cnps_masked": 0,
    }

    for src_cfg in sources:
        raw_records, ingest_stats = ingest_source(src_cfg, method=method, on_error="skip")
        counters["dropped_schema"] += ingest_stats["dropped_schema"]
        counters["total_ingested"] += len(raw_records)

        src_kept = 0
        repeat = int(src_cfg.get("repeat", 1))

        for rec in raw_records:
            if method == "sft":
                clean_msgs, ced, cnp = _clean_messages(rec["messages"])
                rec = {**rec, "messages": clean_msgs}
            else:
                p_msgs, c1, n1 = _clean_messages(rec["prompt"])
                ch_msgs, c2, n2 = _clean_messages(rec["chosen"])
                rj_msgs, c3, n3 = _clean_messages(rec["rejected"])
                ced, cnp = c1 + c2 + c3, n1 + n2 + n3
                rec = {**rec, "prompt": p_msgs, "chosen": ch_msgs, "rejected": rj_msgs}

            counters["cedillas_normalized"] += ced
            counters["cnps_masked"] += cnp

            try:
                rec = validate_record(rec, method)
            except SchemaError:
                counters["dropped_schema"] += 1
                continue

            if enforce_strict:
                meta = rec.get("meta") or {}
                if (
                    meta.get("creation_method") == "synthetic_software_fixture"
                    or rec.get("source") == "synthetic_software_fixture"
                ):
                    counters["dropped_fixture"] += 1
                    continue
                if "review_status" in meta and meta["review_status"] != "accepted":
                    counters["dropped_review_status"] += 1
                    continue
                if meta.get("requires_specialist") is True and meta.get("specialist_approved") is False:
                    counters["dropped_review_status"] += 1
                    continue

            if prep_cfg["dedup_prompts"]:
                key = _prompt_dedup_key(rec, method)
                if key in seen_prompts:
                    counters["dropped_duplicate"] += 1
                    continue
                seen_prompts.add(key)

            if exact_grams or folded_grams:
                full_text = _record_all_text(rec, method)
                if word_ngrams(full_text, decontam_n) & exact_grams:
                    counters["dropped_decontam_exact"] += 1
                    continue
                if word_ngrams(fold_diacritics(full_text), decontam_n) & folded_grams:
                    counters["dropped_decontam_folded"] += 1
                    continue

            try:
                tok_len = _render_and_count_tokens(rec, method=method, hf_tok=hf_tok, jinja_tpl=jinja_tpl)
            except Exception:  # noqa: BLE001
                counters["dropped_template_error"] += 1
                continue

            if prep_cfg["drop_over_max_len"] and tok_len > max_seq_len:
                counters["dropped_over_max_len"] += 1
                continue

            rec["meta"] = {**rec["meta"], "seq_len": tok_len}
            for rep_idx in range(repeat):
                if rep_idx == 0:
                    kept_records.append(rec)
                else:
                    kept_records.append({**rec, "id": f"{rec['id']}-r{rep_idx}"})
                src_kept += 1

        per_source_stats[src_cfg["name"]] = {
            "licence": src_cfg["licence"],
            "verified": bool(src_cfg.get("verified", False)),
            "repeat": repeat,
            **ingest_stats,
            "kept_after_gates": src_kept,
        }

    train_records, val_records = _stratified_split(
        kept_records,
        val_ratio=float(prep_cfg["val_ratio"]),
        seed=seed,
    )

    out_dir = Path(recipe["output_dir"]) / "prepared"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    write_jsonl(train_path, train_records)
    write_jsonl(val_path, val_records)

    summary = {
        "stage": "posttrain_prepare",
        "name": recipe["name"],
        "method": method,
        "strict_release": enforce_strict,
        "tokenizer_used": "hf" if hf_tok is not None else "jinja_fallback",
        "max_seq_len": max_seq_len,
        "decontam_items": decontam_items,
        "train_count": len(train_records),
        "val_count": len(val_records),
        "counters": counters,
        "sources": per_source_stats,
        "outputs": {
            "train": str(train_path),
            "val": str(val_path),
        },
        "run": run_record(
            config=config_record(config_path) if config_path else {"resolved": recipe},
            seed=seed,
        ),
    }

    (out_dir / "stats.json").write_text(json.dumps(summary["counters"], indent=2) + "\n", encoding="utf-8")
    write_manifest(out_dir / "manifest.json", summary)
    return summary
