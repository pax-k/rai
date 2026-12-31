"""Mandatory hygiene, decontamination, length-filtering, and splitting gate before training.

Every SFT or DPO dataset passes through `prepare_dataset` before entering `train.py`:
1. Ingest all configured sources (via `rai.posttrain.ingest`) with optional `max_rows` & `repeat`.
2. Licence gate: every source must declare a licence; `strict_release=True` fails on unverified sources.
3. Text hygiene: `rai.text.normalize` (NFC, cedilla -> comma-below) and Romanian PII masking (`mask_pii`
   by default: CNP, IBAN, email, Romanian phone; configurable via `mask_pii_mode`) on every turn.
4. Optional Karina Issue #2 pilot rubric validation (`validate_pilot_rubric`).
5. Prompt deduplication (normalized prompt hash) + optional pure-Python MinHashLSH near-dedup.
6. Decontamination against raw eval paths (exact + diacritic-folded n-grams with short-item fallback)
   and/or opaque G4 blind evaluation indexes (`blind_decontam_paths`).
7. Chat template rendering check + tokenizer `max_seq_len` gate.
8. Deterministic source-stratified train/val split + `stats.json` + `manifest.json`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from rai.io import iter_items
from rai.manifest import config_record, run_record, write_manifest
from rai.posttrain.ingest import ingest_source
from rai.posttrain.quality import (
    BlindDecontamIndex,
    MinHashLSH,
    PilotRubricConfig,
    validate_pilot_record,
)
from rai.posttrain.schema import SchemaError, validate_record, write_jsonl
from rai.text import cedilla_count, fold_diacritics, mask_cnp, mask_pii, ngram_words, normalize
from rai.tokenization import CHAT_TEMPLATE_PATH


class LicenceGateError(ValueError):
    """Raised when `--strict-release` encounters a source or record without a verified/allowed licence."""


_DISALLOWED_STRICT_LICENCES = frozenset(
    {"", "unknown", "proprietary", "all-rights-reserved", "unspecified", "none", "null"}
)


def _is_disallowed_strict_licence(licence: Any) -> bool:
    if not isinstance(licence, str):
        return True
    return licence.strip().lower() in _DISALLOWED_STRICT_LICENCES


def _build_decontam_index(
    paths: list[str],
    *,
    text_keys: list[str] | None,
    n: int,
    min_words: int = 6,
) -> tuple[dict[int, set[tuple[str, ...]]], dict[int, set[tuple[str, ...]]], int]:
    """Build exact and diacritic-folded n-gram maps from evaluation files (with short-item fallback)."""
    if not paths:
        return {}, {}, 0
    exact_grams: dict[int, set[tuple[str, ...]]] = defaultdict(set)
    folded_grams: dict[int, set[tuple[str, ...]]] = defaultdict(set)
    item_count = 0
    for text in iter_items(paths, text_keys=text_keys or None, independent=True):
        item_count += 1
        words = ngram_words(text)
        if len(words) >= n:
            exact_grams[n].update(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
        elif len(words) >= min_words:
            exact_grams[len(words)].add(tuple(words))

        fwords = ngram_words(fold_diacritics(text))
        if len(fwords) >= n:
            folded_grams[n].update(tuple(fwords[i : i + n]) for i in range(len(fwords) - n + 1))
        elif len(fwords) >= min_words:
            folded_grams[len(fwords)].add(tuple(fwords))
    return dict(exact_grams), dict(folded_grams), item_count


def _has_ngram_match(text: str, grams_by_k: dict[int, set[tuple[str, ...]]]) -> bool:
    if not grams_by_k:
        return False
    words = ngram_words(text)
    for k, grams in grams_by_k.items():
        if len(words) < k:
            continue
        if any(tuple(words[i : i + k]) in grams for i in range(len(words) - k + 1)):
            return True
    return False


def _load_blind_decontam_index(paths: list[str], *, salt: str = "") -> BlindDecontamIndex | None:
    """Load and merge one or more `.blind_index.json` files (supports glob patterns)."""
    if not paths:
        return None
    merged: BlindDecontamIndex | None = None
    matched: list[str] = []
    for pat in paths:
        hits = sorted(glob.glob(pat, recursive=True))
        if not hits and Path(pat).is_file():
            hits = [pat]
        if not hits:
            raise FileNotFoundError(f"blind_decontam_paths pattern matched no files: {pat}")
        matched.extend(hits)
    for file_path in matched:
        idx = BlindDecontamIndex.load(file_path, salt=salt)
        if merged is None:
            merged = idx
        else:
            merged.merge(idx)
    return merged


def _build_pilot_rubric_config(raw: dict[str, Any]) -> PilotRubricConfig:
    kwargs: dict[str, Any] = {}
    if "criteria" in raw:
        kwargs["criteria"] = tuple(raw["criteria"])
    if "eliminatory_flags" in raw:
        kwargs["eliminatory_flags"] = tuple(raw["eliminatory_flags"])
    for key in ("allowed_licenses", "allowed_domains", "allowed_sources", "allowed_creation_methods"):
        if key in raw:
            kwargs[key] = frozenset(raw[key]) if raw[key] is not None else None
    for key in (
        "min_score",
        "max_score",
        "accept_min_score",
        "revision_min_score",
        "allow_fixtures",
        "require_reviews_for_non_pending",
        "conservative_eliminatory",
        "min_reviewers_for_accepted",
    ):
        if key in raw:
            kwargs[key] = raw[key]
    return PilotRubricConfig(**kwargs)


def _message_text_parts(msg: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str) and content:
        parts.append(content)
    rc = msg.get("reasoning_content")
    if isinstance(rc, str) and rc:
        parts.append(rc)
    tc = msg.get("tool_calls")
    if tc:
        parts.append(json.dumps(tc, ensure_ascii=False, sort_keys=True))
    return parts


def _record_all_text(record: dict[str, Any], method: str) -> str:
    if method == "sft":
        parts = [p for m in record["messages"] for p in _message_text_parts(m)]
        return "\n".join(parts)
    parts: list[str] = []
    for key in ("prompt", "chosen", "rejected"):
        for m in record[key]:
            parts.extend(_message_text_parts(m))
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


def _mask_text(text: str, mode: str) -> tuple[str, dict[str, int]]:
    if mode == "off":
        return text, {"cnp": 0, "iban": 0, "email": 0, "phone_ro": 0}
    if mode == "cnp_only":
        out, n_cnp = mask_cnp(text)
        return out, {"cnp": n_cnp, "iban": 0, "email": 0, "phone_ro": 0}
    return mask_pii(text)


def _clean_nested_value(
    value: Any,
    mask_pii_mode: str,
) -> tuple[Any, int, dict[str, int]]:
    """Recursively normalize and mask PII in strings nested inside tool_calls structures."""
    pii_totals = {"cnp": 0, "iban": 0, "email": 0, "phone_ro": 0}
    if isinstance(value, str):
        ced = cedilla_count(value)
        masked, counts = _mask_text(normalize(value), mask_pii_mode)
        return masked, ced, counts
    if isinstance(value, list):
        out_list = []
        total_ced = 0
        for item in value:
            cleaned_item, c, counts = _clean_nested_value(item, mask_pii_mode)
            out_list.append(cleaned_item)
            total_ced += c
            for k, v in counts.items():
                pii_totals[k] += v
        return out_list, total_ced, pii_totals
    if isinstance(value, dict):
        out_dict = {}
        total_ced = 0
        for dk, dv in value.items():
            cleaned_val, c, counts = _clean_nested_value(dv, mask_pii_mode)
            out_dict[dk] = cleaned_val
            total_ced += c
            for k, v in counts.items():
                pii_totals[k] += v
        return out_dict, total_ced, pii_totals
    return value, 0, pii_totals


def _clean_messages(
    messages: list[dict[str, Any]],
    *,
    mask_pii_mode: str = "all",
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """Normalize NFC/comma-below and mask Romanian PII across all turns (content, reasoning_content, tool_calls)."""
    cleaned: list[dict[str, Any]] = []
    total_cedillas = 0
    pii_totals = {"cnp": 0, "iban": 0, "email": 0, "phone_ro": 0}
    for msg in messages:
        content = msg.get("content", "")
        total_cedillas += cedilla_count(content)
        norm = normalize(content)
        masked, counts = _mask_text(norm, mask_pii_mode)
        for k, v in counts.items():
            pii_totals[k] += v
        new_msg = {**msg, "content": masked}
        if msg.get("reasoning_content"):
            rc = msg["reasoning_content"]
            total_cedillas += cedilla_count(rc)
            rc_masked, rc_counts = _mask_text(normalize(rc), mask_pii_mode)
            for k, v in rc_counts.items():
                pii_totals[k] += v
            new_msg["reasoning_content"] = rc_masked
        if msg.get("tool_calls"):
            tc_cleaned, tc_ced, tc_counts = _clean_nested_value(msg["tool_calls"], mask_pii_mode)
            total_cedillas += tc_ced
            for k, v in tc_counts.items():
                pii_totals[k] += v
            new_msg["tool_calls"] = tc_cleaned
        cleaned.append(new_msg)
    return cleaned, total_cedillas, pii_totals


def _strip_trl_generation_tags(template_text: str) -> str:
    """Strip TRL `{% generation %}` / `{% endgeneration %}` tags for plain Jinja2 offline rendering."""
    return template_text.replace("{% generation %}", "").replace("{% endgeneration %}", "")


def _load_template_and_tokenizer(model_cfg: dict[str, Any]):
    """Load HF tokenizer if configured, else a lightweight Jinja2 renderer for chat_template checks."""
    tok_path = model_cfg.get("tokenizer") or model_cfg.get("base")
    explicit_tpl = model_cfg.get("chat_template")
    template_path = Path(explicit_tpl) if explicit_tpl else CHAT_TEMPLATE_PATH
    if explicit_tpl and not template_path.is_file():
        raise FileNotFoundError(f"configured chat_template not found: {template_path}")
    template_text = template_path.read_text(encoding="utf-8") if template_path.is_file() else None

    if tok_path and Path(str(tok_path)).exists():
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(tok_path))
        if template_text:
            hf_tok.chat_template = template_text
        return hf_tok, None

    # Offline fallback when no local tokenizer directory is configured (e.g. smoke tests).
    import jinja2

    env = jinja2.Environment(autoescape=False)
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    raw_tpl = template_text or CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    compiled = env.from_string(_strip_trl_generation_tags(raw_tpl))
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

    mask_pii_mode = str(prep_cfg.get("mask_pii_mode", "all"))
    if enforce_strict:
        if mask_pii_mode == "off":
            raise ValueError("strict_release enabled, refusing mask_pii_mode='off'")
        unverified = [s["name"] for s in sources if not s.get("verified", False)]
        if unverified:
            raise LicenceGateError(
                f"strict_release enabled, refusing unverified source(s): {', '.join(unverified)}"
            )
        bad_src_lics = [s["name"] for s in sources if _is_disallowed_strict_licence(s.get("licence"))]
        if bad_src_lics:
            raise LicenceGateError(
                f"strict_release enabled, refusing unknown/disallowed source licence(s): {', '.join(bad_src_lics)}"
            )

    decontam_n = int(prep_cfg["decontam_ngram"])
    decontam_min_words = int(prep_cfg.get("decontam_min_words", min(6, decontam_n)))
    exact_grams, folded_grams, decontam_items = _build_decontam_index(
        prep_cfg["decontam_paths"],
        text_keys=prep_cfg.get("decontam_text_keys"),
        n=decontam_n,
        min_words=decontam_min_words,
    )
    blind_index = _load_blind_decontam_index(
        prep_cfg.get("blind_decontam_paths") or [],
        salt=str(prep_cfg.get("blind_decontam_salt") or ""),
    )
    strict_json = bool(prep_cfg.get("strict_json", False))
    validate_rubric = bool(prep_cfg.get("validate_pilot_rubric", False))
    rubric_cfg = _build_pilot_rubric_config(prep_cfg.get("pilot_rubric") or {}) if validate_rubric else None

    near_cfg = prep_cfg.get("near_dedup") or {}
    near_lsh = (
        MinHashLSH(
            num_perm=int(near_cfg.get("num_perm", 128)),
            num_bands=int(near_cfg.get("num_bands", 16)),
            shingle_n=int(near_cfg.get("shingle_n", 5)),
            threshold=float(near_cfg.get("threshold", 0.8)),
            seed=seed,
        )
        if near_cfg.get("enabled")
        else None
    )
    near_action = str(near_cfg.get("action", "warn"))

    hf_tok, jinja_tpl = _load_template_and_tokenizer(model_cfg)

    seen_prompts: set[str] = set()
    kept_records: list[dict[str, Any]] = []
    rec_repeats: dict[int, int] = {}
    per_source_stats: dict[str, dict[str, Any]] = {}
    counters = {
        "total_ingested": 0,
        "dropped_schema": 0,
        "dropped_review_status": 0,
        "dropped_rubric_error": 0,
        "dropped_fixture": 0,
        "dropped_duplicate": 0,
        "flagged_near_duplicate": 0,
        "dropped_near_duplicate": 0,
        "dropped_decontam_exact": 0,
        "dropped_decontam_folded": 0,
        "dropped_decontam_blind": 0,
        "dropped_template_error": 0,
        "dropped_over_max_len": 0,
        "cedillas_normalized": 0,
        "cnps_masked": 0,
        "ibans_masked": 0,
        "emails_masked": 0,
        "phones_masked": 0,
        "pii_masked": 0,
    }

    for src_cfg in sources:
        raw_records, ingest_stats = ingest_source(
            src_cfg, method=method, on_error="skip", strict_json=strict_json
        )
        counters["dropped_schema"] += ingest_stats["dropped_schema"]
        counters["total_ingested"] += len(raw_records)

        src_kept = 0
        repeat = int(src_cfg.get("repeat", 1))

        for rec_idx, rec in enumerate(raw_records):
            if method == "sft":
                clean_msgs, ced, pii = _clean_messages(rec["messages"], mask_pii_mode=mask_pii_mode)
                rec = {**rec, "messages": clean_msgs}
            else:
                p_msgs, c1, p1 = _clean_messages(rec["prompt"], mask_pii_mode=mask_pii_mode)
                ch_msgs, c2, p2 = _clean_messages(rec["chosen"], mask_pii_mode=mask_pii_mode)
                rj_msgs, c3, p3 = _clean_messages(rec["rejected"], mask_pii_mode=mask_pii_mode)
                ced = c1 + c2 + c3
                pii = {k: p1[k] + p2[k] + p3[k] for k in p1}
                rec = {**rec, "prompt": p_msgs, "chosen": ch_msgs, "rejected": rj_msgs}

            counters["cedillas_normalized"] += ced
            counters["cnps_masked"] += pii["cnp"]
            counters["ibans_masked"] += pii["iban"]
            counters["emails_masked"] += pii["email"]
            counters["phones_masked"] += pii["phone_ro"]
            counters["pii_masked"] += sum(pii.values())

            try:
                rec = validate_record(rec, method)
            except SchemaError:
                counters["dropped_schema"] += 1
                continue

            if enforce_strict:
                if _is_disallowed_strict_licence(rec.get("licence")):
                    raise LicenceGateError(
                        f"strict_release enabled, refusing record {rec['id']!r} with disallowed licence {rec.get('licence')!r}"
                    )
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
                if meta.get("requires_specialist") is True and meta.get("specialist_approved") is not True:
                    counters["dropped_review_status"] += 1
                    continue

            if rubric_cfg is not None:
                rubric_findings = validate_pilot_record(rec, rubric_cfg)
                if any(f.severity == "error" for f in rubric_findings):
                    counters["dropped_rubric_error"] += 1
                    continue

            if prep_cfg["dedup_prompts"]:
                key = _prompt_dedup_key(rec, method)
                if key in seen_prompts:
                    counters["dropped_duplicate"] += 1
                    continue
                seen_prompts.add(key)

            full_text = _record_all_text(rec, method)

            if near_lsh is not None:
                lsh_key = f"{src_cfg['name']}:{rec['id']}:{rec_idx}"
                near_hits = near_lsh.add(lsh_key, full_text)
                if near_hits:
                    best = max(near_hits, key=lambda h: h.approx_jaccard)
                    if near_action == "drop":
                        counters["dropped_near_duplicate"] += 1
                        continue
                    counters["flagged_near_duplicate"] += 1
                    rec["meta"] = {
                        **rec["meta"],
                        "near_duplicate_of": best.first_id,
                        "near_duplicate_jaccard": best.approx_jaccard,
                    }

            if exact_grams or folded_grams:
                if _has_ngram_match(full_text, exact_grams):
                    counters["dropped_decontam_exact"] += 1
                    continue
                if _has_ngram_match(fold_diacritics(full_text), folded_grams):
                    counters["dropped_decontam_folded"] += 1
                    continue

            if blind_index is not None:
                if method == "sft":
                    b_hits = blind_index.check_messages(rec["messages"])
                else:
                    b_hits = (
                        blind_index.check_messages(rec["prompt"] + rec["chosen"])
                        + blind_index.check_messages(rec["prompt"] + rec["rejected"])
                    )
                if b_hits:
                    counters["dropped_decontam_blind"] += 1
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
            kept_records.append(rec)
            rec_repeats[id(rec)] = repeat
            src_kept += 1

        per_source_stats[src_cfg["name"]] = {
            "licence": src_cfg["licence"],
            "verified": bool(src_cfg.get("verified", False)),
            "repeat": repeat,
            **ingest_stats,
            "kept_after_gates": src_kept,
        }

    # Split unique kept records FIRST so repeated copies never leak across train/val.
    raw_train, val_records = _stratified_split(
        kept_records,
        val_ratio=float(prep_cfg["val_ratio"]),
        seed=seed,
    )
    train_records: list[dict[str, Any]] = []
    any_repeated = False
    for rec in raw_train:
        rep = rec_repeats.get(id(rec), 1)
        if rep > 1:
            any_repeated = True
        for rep_idx in range(rep):
            if rep_idx == 0:
                train_records.append(rec)
            else:
                train_records.append({**rec, "id": f"{rec['id']}-r{rep_idx}"})
    if any_repeated:
        random.Random(seed).shuffle(train_records)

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
        "mask_pii_mode": mask_pii_mode,
        "decontam_items": decontam_items,
        "blind_decontam_sources": blind_index.sources if blind_index is not None else [],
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
