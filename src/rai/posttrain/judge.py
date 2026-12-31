"""Deterministic quality filters, optional LLM-as-a-judge, and DPO preference pair builder.

Applies cheap deterministic checks first (length, repetition/degenerate vocab, optional
Romanian diacritic rate, valid JSON when required, dangling special tokens), optionally scores
candidates with a configured OpenAI-compatible judge endpoint, and emits either:
- filtered canonical SFT JSONL, or
- paired canonical DPO `(prompt, chosen, rejected)` JSONL with margin and length-bias guards.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from rai.posttrain.generate import EndpointError, _extract_json_object, call_openai_chat
from rai.posttrain.schema import (
    SchemaError,
    canonical_record_id,
    iter_jsonl,
    validate_dpo_record,
    validate_sft_record,
    write_jsonl,
)
from rai.text import diacritic_rate, is_degenerate_vocab, normalize, word_counts

_DANGLING_TOKENS = ("<|im_start|>", "<|im_end|>", "<|end_of_text|>", "<|begin_of_text|>")


def _has_repeated_ngram_loop(text: str, *, n: int = 6, max_repeats: int = 4) -> bool:
    """Detect degenerate repetition loops (e.g., a 6-word span repeated >4 times)."""
    words = re.findall(r"\w+", text.casefold())
    if len(words) < n * max_repeats:
        return False
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] += 1
        if counts[gram] > max_repeats:
            return True
    return False


def deterministic_issues(text: str, rules: dict[str, Any] | None = None, *, expect_json: bool = False) -> list[str]:
    """Return a list of deterministic failure codes for an assistant response (empty = passes)."""
    cfg = rules or {}
    issues: list[str] = []
    cleaned = text.strip()
    if not cleaned:
        return ["empty"]

    min_chars = int(cfg.get("min_chars", 12))
    max_chars = int(cfg.get("max_chars", 16000))
    if len(cleaned) < min_chars:
        issues.append("too_short")
    if len(cleaned) > max_chars:
        issues.append("too_long")

    for tok in _DANGLING_TOKENS:
        if tok in cleaned:
            issues.append("dangling_special_token")
            break

    if cleaned.count("<tool_call>") != cleaned.count("</tool_call>"):
        issues.append("unbalanced_tool_call")

    unique, total = word_counts(cleaned)
    if is_degenerate_vocab(unique, total, max_ratio=float(cfg.get("min_unique_word_ratio", 0.15)), min_words=100):
        issues.append("degenerate_vocab")
    if _has_repeated_ngram_loop(
        cleaned,
        n=int(cfg.get("repeat_ngram", 6)),
        max_repeats=int(cfg.get("max_ngram_repeats", 4)),
    ):
        issues.append("repetition_loop")

    min_diacritic = cfg.get("min_diacritic_rate")
    min_diacritic_letters = int(cfg.get("min_diacritic_letters", 40))
    if min_diacritic is not None:
        norm = normalize(cleaned)
        letters = sum(c.isalpha() for c in norm)
        if letters >= min_diacritic_letters and diacritic_rate(norm) < float(min_diacritic):
            issues.append("low_diacritic_rate")

    if expect_json:
        try:
            json.loads(cleaned)
        except json.JSONDecodeError:
            issues.append("invalid_json")

    return issues


def score_with_judge(
    endpoint: dict[str, Any],
    prompt_messages: list[dict[str, str]],
    response_text: str,
    *,
    rubric: str | None = None,
) -> tuple[float, str]:
    """Ask a configured OpenAI-compatible judge to score a response in [0.0, 1.0]."""
    rubric_text = rubric or (
        "Score the assistant response from 0.0 to 1.0 for helpfulness, factual grounding, "
        'instruction following, and natural language quality. Return JSON: {"score": <float>, "reason": "<brief>"}.'
    )
    prompt_rendered = "\n".join(f"[{m['role']}] {m['content']}" for m in prompt_messages)
    messages = [
        {"role": "system", "content": rubric_text},
        {
            "role": "user",
            "content": f"Conversation prompt:\n{prompt_rendered}\n\nAssistant response:\n{response_text}",
        },
    ]
    raw, _ = call_openai_chat(endpoint, messages, temperature=0.0, max_tokens=256)
    obj = _extract_json_object(raw)
    score = float(obj["score"])
    score = max(0.0, min(1.0, score))
    reason = str(obj.get("reason", ""))
    return score, reason


def filter_sft_records(
    in_path: str | Path,
    out_path: str | Path,
    judge_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Filter canonical SFT JSONL with deterministic rules and optional rubric judge."""
    cfg = judge_cfg or {}
    rules = cfg.get("rules") or {}
    endpoint = cfg.get("endpoint")
    min_score = float(cfg.get("min_score", 0.6))
    rubric = cfg.get("rubric")

    kept: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "mode": "filter_sft",
        "read": 0,
        "kept": 0,
        "dropped_deterministic": 0,
        "dropped_judge": 0,
        "judge_errors": 0,
        "issue_counts": defaultdict(int),
        "output": str(out_path),
    }

    for raw in iter_jsonl(in_path):
        stats["read"] += 1
        rec = validate_sft_record(raw)
        assistant_turns = [m["content"] for m in rec["messages"] if m["role"] == "assistant"]
        expect_json = bool(rec["meta"].get("expect_json", False))
        issues: list[str] = []
        for turn in assistant_turns:
            issues.extend(deterministic_issues(turn, rules, expect_json=expect_json))
        if issues:
            stats["dropped_deterministic"] += 1
            for code in set(issues):
                stats["issue_counts"][code] += 1
            continue

        if endpoint is not None:
            prompt_msgs = rec["messages"][:-1]
            reply = rec["messages"][-1]["content"]
            try:
                score, reason = score_with_judge(endpoint, prompt_msgs, reply, rubric=rubric)
            except (EndpointError, SchemaError, KeyError, ValueError):
                stats["judge_errors"] += 1
                continue
            if score < min_score:
                stats["dropped_judge"] += 1
                continue
            rec["meta"] = {**rec["meta"], "judge_score": score, "judge_reason": reason}

        kept.append(rec)
        stats["kept"] += 1

    write_jsonl(out_path, kept)
    stats["issue_counts"] = dict(stats["issue_counts"])
    return stats


def build_dpo_pairs(
    candidates_path: str | Path,
    out_path: str | Path,
    judge_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical DPO `(prompt, chosen, rejected)` pairs from multi-sample candidates.

    Applies deterministic checks, optional judge scoring, a minimum score margin, and a
    length-bias guard (`max_length_ratio`) so DPO does not reward verbosity over quality.
    """
    cfg = judge_cfg or {}
    rules = cfg.get("rules") or {}
    endpoint = cfg.get("endpoint")
    rubric = cfg.get("rubric")
    min_chosen_score = float(cfg.get("min_chosen_score", 0.6))
    min_margin = float(cfg.get("min_margin", 0.2))
    max_length_ratio = float(cfg.get("max_length_ratio", 2.5))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_candidates = 0
    for rec in iter_jsonl(candidates_path):
        total_candidates += 1
        pid = str(rec.get("prompt_id") or canonical_record_id({"prompt": rec.get("prompt")}))
        grouped[pid].append(rec)

    pairs: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "mode": "build_dpo_pairs",
        "candidates_read": total_candidates,
        "prompts_seen": len(grouped),
        "pairs_built": 0,
        "skipped_single_candidate": 0,
        "skipped_no_passing_chosen": 0,
        "skipped_low_margin": 0,
        "skipped_length_bias": 0,
        "judge_errors": 0,
        "output": str(out_path),
    }

    for pid, cands in grouped.items():
        if len(cands) < 2:
            stats["skipped_single_candidate"] += 1
            continue

        scored: list[tuple[float, list[str], dict[str, Any]]] = []
        for cand in cands:
            resp = str(cand.get("response", ""))
            expect_json = bool((cand.get("meta") or {}).get("expect_json", False))
            issues = deterministic_issues(resp, rules, expect_json=expect_json)
            if endpoint is not None:
                try:
                    score, reason = score_with_judge(endpoint, cand["prompt"], resp, rubric=rubric)
                except (EndpointError, SchemaError, KeyError, ValueError):
                    stats["judge_errors"] += 1
                    continue
                if issues:
                    score = min(score, 0.25)
                cand = {**cand, "meta": {**(cand.get("meta") or {}), "judge_reason": reason}}
            else:
                # Pure deterministic scoring: 1.0 if clean, else degraded by number of issues.
                score = 1.0 if not issues else max(0.0, 0.4 - 0.15 * len(issues))
            scored.append((score, issues, cand))

        if len(scored) < 2:
            stats["skipped_single_candidate"] += 1
            continue

        scored.sort(key=lambda x: (len(x[1]) == 0, x[0]), reverse=True)
        best_score, best_issues, best_cand = scored[0]
        worst_score, worst_issues, worst_cand = scored[-1]

        if best_issues or best_score < min_chosen_score:
            stats["skipped_no_passing_chosen"] += 1
            continue
        if (best_score - worst_score) < min_margin:
            stats["skipped_low_margin"] += 1
            continue

        chosen_text = str(best_cand["response"]).strip()
        rejected_text = str(worst_cand["response"]).strip()
        if chosen_text == rejected_text:
            stats["skipped_low_margin"] += 1
            continue

        len_ratio = max(len(chosen_text), 1) / max(len(rejected_text), 1)
        if len_ratio > max_length_ratio:
            stats["skipped_length_bias"] += 1
            continue

        pair = validate_dpo_record(
            {
                "id": canonical_record_id({"prompt_id": pid, "chosen": chosen_text, "rejected": rejected_text}, prefix="dpo"),
                "prompt": best_cand["prompt"],
                "chosen": [{"role": "assistant", "content": chosen_text}],
                "rejected": [{"role": "assistant", "content": rejected_text}],
                "source": str(best_cand.get("source", "dpo_pairs")),
                "licence": str(best_cand.get("licence", "unknown")),
                "meta": {
                    "prompt_id": pid,
                    "chosen_score": round(best_score, 4),
                    "rejected_score": round(worst_score, 4),
                    "margin": round(best_score - worst_score, 4),
                    "rejected_issues": worst_issues,
                    "length_ratio": round(len_ratio, 3),
                },
            }
        )
        pairs.append(pair)
        stats["pairs_built"] += 1

    write_jsonl(out_path, pairs)
    return stats
