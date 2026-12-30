"""Resumable OpenAI-compatible synthetic generator for SFT and DPO candidates.

Talks to *any* OpenAI-compatible `/v1/chat/completions` endpoint configured via YAML +
environment variable (local inference server or remote API) using only the Python standard
library so the base `rai` environment needs zero extra HTTP packages.

Two modes:
- `sft_from_seeds`: samples passages from any configured seed corpus (Parquet/JSONL/TXT via
  `rai.io.iter_texts`), pairs each seed with configured task templates, and writes canonical
  SFT JSONL.
- `dpo_candidates`: reads prompt records and samples `n_samples` completions per prompt (e.g.,
  on-policy sampling from an SFT checkpoint or multi-temperature sampling) into candidate JSONL
  for `rai.posttrain.judge`.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rai.io import iter_texts
from rai.posttrain.schema import SchemaError, canonical_record_id, iter_jsonl, validate_sft_record, write_jsonl


class EndpointError(RuntimeError):
    """Raised when an OpenAI-compatible completion request fails after retries."""


def _chat_completion_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def call_openai_chat(
    endpoint: dict[str, Any],
    messages: list[dict[str, str]],
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Call an OpenAI-compatible `/v1/chat/completions` endpoint with retries and backoff."""
    url = _chat_completion_url(endpoint["base_url"])
    api_key = ""
    if key_env := endpoint.get("api_key_env"):
        api_key = os.environ.get(key_env, "")
    payload: dict[str, Any] = {
        "model": endpoint["model"],
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if response_format is not None:
        payload["response_format"] = response_format

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    timeout = float(endpoint.get("timeout_s", 120.0))
    max_retries = int(endpoint.get("max_retries", 3))
    backoff_base = float(endpoint.get("retry_backoff_s", 0.5))

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            choices = parsed.get("choices") or []
            if not choices:
                raise EndpointError(f"response contained no choices: {raw[:200]}")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if not isinstance(content, str):
                raise EndpointError(f"choice message missing string content: {raw[:200]}")
            usage = parsed.get("usage") or {}
            return content, usage
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, EndpointError) as e:
            last_err = e
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429):
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:300]
                except OSError:
                    err_body = ""
                raise EndpointError(f"HTTP {e.code} from {url}: {err_body}") from e
            if attempt < max_retries:
                time.sleep(backoff_base * (2**attempt))

    raise EndpointError(f"request to {url} failed after {max_retries + 1} attempts: {last_err}") from last_err


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output (handles optional ```json fences)."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise SchemaError("generator output does not contain a JSON object")
    try:
        obj = json.loads(s[start : end + 1])
    except json.JSONDecodeError as e:
        raise SchemaError(f"invalid JSON in generator output: {e}") from e
    if not isinstance(obj, dict):
        raise SchemaError("generator output JSON must be an object")
    return obj


def _existing_ids(out_path: Path) -> set[str]:
    if not out_path.is_file():
        return set()
    ids: set[str] = set()
    for rec in iter_jsonl(out_path):
        if isinstance(rec.get("id"), str):
            ids.add(rec["id"])
    return ids


def generate_sft_from_seeds(
    gen_cfg: dict[str, Any],
    out_path: str | Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate canonical SFT records grounded in configured seed passages, resumable by record ID."""
    out_p = Path(out_path)
    endpoint = gen_cfg["endpoint"]
    seed_patterns = list(gen_cfg["seed_paths"])
    text_key = str(gen_cfg.get("seed_text_key", "text"))
    max_seeds = int(gen_cfg.get("max_seeds", 100))
    max_seed_chars = int(gen_cfg.get("max_seed_chars", 3000))
    tasks = list(gen_cfg.get("tasks") or [])
    if not tasks:
        raise ValueError("generate.tasks must list at least one task template")

    source_name = str(gen_cfg.get("source_name", "synthetic_sft"))
    licence = str(gen_cfg["licence"])
    concurrency = max(1, int(gen_cfg.get("concurrency", 4)))
    temperature = float(gen_cfg.get("temperature", 0.7))
    max_tokens = int(gen_cfg.get("max_tokens", 1024))
    system_prompt = str(
        gen_cfg.get(
            "generator_system_prompt",
            (
                "Generate one grounded training conversation based strictly on the provided passage. "
                'Return a JSON object with keys "user" (the user request) and "assistant" (the reply), '
                'or "messages" (a list of {"role", "content"} objects).'
            ),
        )
    )
    use_json_mode = bool(gen_cfg.get("json_mode", False))

    passages: list[str] = []
    for text in iter_texts(seed_patterns, text_key=text_key):
        clipped = text.strip()[:max_seed_chars]
        if clipped:
            passages.append(clipped)
        if len(passages) >= max_seeds:
            break

    rng = random.Random(seed)
    work_items: list[tuple[str, str, dict[str, Any]]] = []
    for idx, passage in enumerate(passages):
        task = tasks[idx % len(tasks)] if gen_cfg.get("round_robin_tasks", True) else rng.choice(tasks)
        task_name = str(task["name"])
        rec_id = canonical_record_id(
            {"seed_idx": idx, "passage_hash": canonical_record_id({"t": passage}), "task": task_name},
            prefix="gen-sft",
        )
        work_items.append((rec_id, passage, task))

    done_ids = _existing_ids(out_p)
    pending = [item for item in work_items if item[0] not in done_ids]

    stats = {
        "mode": "sft_from_seeds",
        "seeds_loaded": len(passages),
        "total_planned": len(work_items),
        "skipped_existing": len(work_items) - len(pending),
        "generated": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "output": str(out_p),
    }

    lock = threading.Lock()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _run_one(item: tuple[str, str, dict[str, Any]]) -> None:
        rec_id, passage, task = item
        prompt_tpl = str(task["prompt_template"])
        rendered_prompt = prompt_tpl.format(passage=passage, task=task["name"])
        req_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": rendered_prompt},
        ]
        try:
            content, usage = call_openai_chat(
                endpoint,
                req_messages,
                temperature=float(task.get("temperature", temperature)),
                max_tokens=int(task.get("max_tokens", max_tokens)),
                response_format={"type": "json_object"} if use_json_mode else None,
            )
            obj = _extract_json_object(content)
            if "messages" in obj and isinstance(obj["messages"], list):
                msgs = obj["messages"]
            else:
                user_msg = obj.get("user") or obj.get("prompt") or obj.get("question")
                asst_msg = obj.get("assistant") or obj.get("response") or obj.get("answer")
                msgs = []
                if task.get("target_system_prompt"):
                    msgs.append({"role": "system", "content": str(task["target_system_prompt"])})
                msgs.extend(
                    [
                        {"role": "user", "content": str(user_msg or "")},
                        {"role": "assistant", "content": str(asst_msg or "")},
                    ]
                )
            record = validate_sft_record(
                {
                    "id": rec_id,
                    "messages": msgs,
                    "source": source_name,
                    "licence": licence,
                    "meta": {
                        "task": task["name"],
                        "teacher_model": endpoint["model"],
                        "seed_hash": canonical_record_id({"t": passage}),
                    },
                }
            )
        except (EndpointError, SchemaError, KeyError, ValueError):
            with lock:
                stats["failed"] += 1
            return

        with lock:
            write_jsonl(out_p, [record], append=True)
            stats["generated"] += 1
            stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            stats["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_run_one, item) for item in pending]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    return stats


def generate_dpo_candidates(
    gen_cfg: dict[str, Any],
    out_path: str | Path,
) -> dict[str, Any]:
    """Sample N candidate assistant completions per prompt for downstream judging & DPO pairing.

    Works for both on-policy sampling (endpoint pointing at your own SFT model) and
    multi-temperature / teacher sampling. Resumable by deterministic candidate ID.
    """
    out_p = Path(out_path)
    endpoint = gen_cfg["endpoint"]
    prompt_path = Path(gen_cfg["prompt_path"])
    max_prompts = int(gen_cfg.get("max_prompts", 500))
    n_samples = int(gen_cfg.get("n_samples", 2))
    if n_samples < 1:
        raise ValueError("generate.n_samples must be >= 1")

    temperatures = list(gen_cfg.get("temperatures") or [float(gen_cfg.get("temperature", 0.8))])
    max_tokens = int(gen_cfg.get("max_tokens", 1024))
    concurrency = max(1, int(gen_cfg.get("concurrency", 4)))
    source_name = str(gen_cfg.get("source_name", "dpo_candidates"))
    licence = str(gen_cfg["licence"])

    prompts: list[tuple[str, list[dict[str, str]], dict[str, Any]]] = []
    for idx, rec in enumerate(iter_jsonl(prompt_path)):
        if "prompt" in rec and isinstance(rec["prompt"], list):
            p_msgs = rec["prompt"]
        elif "prompt" in rec and isinstance(rec["prompt"], str):
            p_msgs = [{"role": "user", "content": rec["prompt"]}]
        elif "messages" in rec and isinstance(rec["messages"], list):
            # Take all messages up to and including the last user turn.
            user_indices = [i for i, m in enumerate(rec["messages"]) if m.get("role") == "user"]
            if not user_indices:
                continue
            p_msgs = rec["messages"][: user_indices[-1] + 1]
        else:
            continue
        pid = str(rec.get("id") or canonical_record_id({"prompt": p_msgs, "idx": idx}, prefix="prm"))
        prompts.append((pid, p_msgs, dict(rec.get("meta") or {})))
        if len(prompts) >= max_prompts:
            break

    work_items: list[tuple[str, str, int, float, list[dict[str, str]], dict[str, Any]]] = []
    for pid, p_msgs, meta in prompts:
        for s_idx in range(n_samples):
            temp = float(temperatures[s_idx % len(temperatures)])
            cid = canonical_record_id(
                {"prompt_id": pid, "sample_idx": s_idx, "model": endpoint["model"]},
                prefix="cand",
            )
            work_items.append((cid, pid, s_idx, temp, p_msgs, meta))

    done_ids = _existing_ids(out_p)
    pending = [item for item in work_items if item[0] not in done_ids]

    stats = {
        "mode": "dpo_candidates",
        "prompts_loaded": len(prompts),
        "total_planned": len(work_items),
        "skipped_existing": len(work_items) - len(pending),
        "generated": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "output": str(out_p),
    }

    lock = threading.Lock()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _run_one(item: tuple[str, str, int, float, list[dict[str, str]], dict[str, Any]]) -> None:
        cid, pid, s_idx, temp, p_msgs, meta = item
        try:
            content, usage = call_openai_chat(
                endpoint,
                p_msgs,
                temperature=temp,
                max_tokens=max_tokens,
            )
        except EndpointError:
            with lock:
                stats["failed"] += 1
            return

        rec = {
            "id": cid,
            "prompt_id": pid,
            "prompt": p_msgs,
            "response": content,
            "source": source_name,
            "licence": licence,
            "meta": {
                **meta,
                "sample_idx": s_idx,
                "temperature": temp,
                "generator_model": endpoint["model"],
            },
        }
        with lock:
            write_jsonl(out_p, [rec], append=True)
            stats["generated"] += 1
            stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            stats["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_run_one, item) for item in pending]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    return stats
