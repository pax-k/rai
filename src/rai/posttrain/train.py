"""Config-driven SFT and DPO training runner + assistant-only loss masking.

Supports both `sft` and `dpo`, `lora` (with optional merge into plain safetensors) and `full`
fine-tuning, completely parameterized by `configs/posttrain/*.yaml`.

Offline-safe:
- `build_assistant_loss_mask` is pure Python and unit-tested without torch/GPU.
- `run_training(..., dry_run=True)` validates recipe, prepared dataset, tokenizer/chat template,
  and emits the resolved training plan without requiring a GPU or the optional `posttrain` extra.
- Real training uses Hugging Face TRL (`SFTTrainer` / `DPOTrainer`) + PEFT (`LoraConfig`) when
  `uv sync --extra posttrain` is installed, normalizes `tokenizer_config.json` for vLLM /
  Transformers 4.x & 5.x compatibility, verifies the output directory, and writes `manifest.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rai.manifest import config_record, run_record, upstream_record, write_manifest
from rai.posttrain.schema import iter_jsonl, write_jsonl
from rai.tokenization import (
    CHAT_TEMPLATE_PATH,
    IM_END,
    IM_START,
    check_tokenizer_dir,
    normalize_tokenizer_config_for_compat,
)

IGNORE_INDEX = -100


def template_supports_trl_generation_mask(template_text: str | None) -> bool:
    """Return True if a Jinja chat template declares TRL's `{% generation %}` blocks."""
    if not template_text:
        return False
    return "{% generation %}" in template_text and "{% endgeneration %}" in template_text


def build_assistant_loss_mask(
    input_ids: list[int],
    *,
    response_prefix_ids: list[int],
    end_turn_id: int,
) -> list[int]:
    """Return labels matching `input_ids` with `IGNORE_INDEX` everywhere outside assistant turns.

    Every token after `response_prefix_ids` (e.g., tokenization of `<|im_start|>assistant\\n`)
    up to and including `end_turn_id` (`<|im_end|>`) is supervised; system, user, and tool turns
    are masked out with `-100`.
    """
    if not response_prefix_ids:
        raise ValueError("response_prefix_ids must be non-empty")

    labels = [IGNORE_INDEX] * len(input_ids)
    plen = len(response_prefix_ids)
    i = 0
    n = len(input_ids)
    while i <= n - plen:
        if input_ids[i : i + plen] == response_prefix_ids:
            j = i + plen
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == end_turn_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels


def build_assistant_mask_collator(tokenizer: Any, base_collator: Any):
    """Build a collator that masks non-assistant tokens, failing closed if IM_END is absent or any row is all-masked."""
    resp_prefix_ids = tokenizer.encode(f"{IM_START}assistant\n", add_special_tokens=False)
    end_turn_id = tokenizer.convert_tokens_to_ids(IM_END)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if not resp_prefix_ids or end_turn_id is None or (unk_id is not None and end_turn_id == unk_id):
        raise ValueError(
            f"cannot enable assistant-only collator_mask: tokenizer is missing {IM_START!r}/{IM_END!r} "
            f"(resp_prefix_ids={resp_prefix_ids!r}, end_turn_id={end_turn_id!r})"
        )

    def _assistant_mask_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        masked = []
        for idx, feat in enumerate(features):
            ids = list(feat["input_ids"])
            labels = build_assistant_loss_mask(
                ids,
                response_prefix_ids=resp_prefix_ids,
                end_turn_id=int(end_turn_id),
            )
            if not any(lbl != IGNORE_INDEX for lbl in labels):
                raise ValueError(
                    f"assistant-only loss mask produced 0 unmasked label tokens for batch item {idx}; "
                    "check chat_template and max_seq_len"
                )
            masked.append({**feat, "labels": labels})
        return base_collator(masked)

    return _assistant_mask_collator


def project_training_columns(in_path: Path, out_path: Path, method: str) -> Path:
    """Project only TRL-required columns to avoid heterogeneous `meta` Arrow schema errors in `load_dataset`."""
    rows = list(iter_jsonl(in_path))
    if method == "sft":
        has_tools = any(r.get("tools") is not None for r in rows)
        projected = [
            ({"messages": r["messages"], "tools": r.get("tools")} if has_tools else {"messages": r["messages"]})
            for r in rows
        ]
    else:
        projected = [
            {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
            for r in rows
        ]
    write_jsonl(out_path, projected)
    return out_path


def _resolve_prepared_paths(recipe: dict[str, Any]) -> tuple[Path, Path, Path]:
    prep_dir = Path(recipe["output_dir"]) / "prepared"
    return prep_dir / "train.jsonl", prep_dir / "val.jsonl", prep_dir / "manifest.json"


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for _ in iter_jsonl(path))


def _ensure_posttrain_deps():
    missing = []
    for mod in ("torch", "datasets", "trl", "peft"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"missing post-training dependencies ({', '.join(missing)}); "
            "install them with `uv sync --extra posttrain`"
        )


def _finalize_tokenizer_compat(model_out_dir: Path, chat_template_path: Path) -> None:
    """Write chat_template.jinja and normalize tokenizer_config.json for vLLM / Transformers 4.x+5.x."""
    if chat_template_path.is_file():
        (model_out_dir / "chat_template.jinja").write_text(
            chat_template_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    tok_cfg_path = model_out_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        compat = normalize_tokenizer_config_for_compat(cfg)
        tok_cfg_path.write_text(json.dumps(compat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_training(
    recipe: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate and run SFT or DPO training from a prepared dataset, returning the run manifest."""
    method = recipe["method"]
    seed = int(recipe["seed"])
    model_cfg = recipe["model"]
    train_cfg = recipe["train"]
    train_path, val_path, prep_manifest = _resolve_prepared_paths(recipe)

    if not train_path.is_file():
        raise FileNotFoundError(f"prepared training file not found: {train_path} (run posttrain/prepare.py first)")

    train_count = _count_jsonl(train_path)
    val_count = _count_jsonl(val_path)
    if train_count == 0:
        raise ValueError(f"prepared training file is empty: {train_path}")

    out_dir = Path(recipe["output_dir"]) / "model"
    base_model = model_cfg.get("base")
    if not base_model:
        raise ValueError("recipe.model.base must be set before training")

    batch_size = int(train_cfg["batch_size"])
    micro_batch = int(train_cfg["micro_batch_size"])
    if batch_size < 1 or micro_batch < 1:
        raise ValueError(f"batch_size ({batch_size}) and micro_batch_size ({micro_batch}) must be >= 1")
    grad_accum = max(1, batch_size // micro_batch)
    explicit_tpl = model_cfg.get("chat_template")
    chat_template_path = Path(explicit_tpl) if explicit_tpl else CHAT_TEMPLATE_PATH
    if explicit_tpl and not chat_template_path.is_file():
        raise FileNotFoundError(f"configured chat_template not found: {chat_template_path}")
    chat_template_text = chat_template_path.read_text(encoding="utf-8") if chat_template_path.is_file() else None
    want_assistant_only = bool(train_cfg.get("assistant_only_loss", True)) if method == "sft" else False
    if not want_assistant_only:
        loss_mask_mode = "disabled"
    elif template_supports_trl_generation_mask(chat_template_text):
        loss_mask_mode = "trl_generation_tag"
    else:
        loss_mask_mode = "collator_mask"

    if dry_run and loss_mask_mode == "collator_mask":
        tok_source_check = model_cfg.get("tokenizer") or base_model
        if tok_source_check and Path(str(tok_source_check)).exists():
            from transformers import AutoTokenizer

            dry_tok = AutoTokenizer.from_pretrained(str(tok_source_check))
            build_assistant_mask_collator(dry_tok, lambda x: x)

    plan = {
        "stage": "posttrain_train",
        "name": recipe["name"],
        "method": method,
        "dry_run": dry_run,
        "base_model": str(base_model),
        "tuning": train_cfg["tuning"],
        "merge_adapter": bool(train_cfg["merge_adapter"]),
        "max_seq_len": int(model_cfg["max_seq_len"]),
        "assistant_only_loss_mode": loss_mask_mode,
        "train_examples": train_count,
        "val_examples": val_count,
        "hyperparams": {
            "epochs": float(train_cfg["epochs"]),
            "learning_rate": float(train_cfg["learning_rate"]),
            "batch_size": batch_size,
            "micro_batch_size": micro_batch,
            "grad_accum": grad_accum,
            "beta": float(train_cfg["beta"]) if method == "dpo" else None,
            "rpo_alpha": float(train_cfg["rpo_alpha"]) if method == "dpo" else None,
            "lora": train_cfg.get("lora") if train_cfg["tuning"] == "lora" else None,
        },
        "upstream_prepare": upstream_record(prep_manifest),
        "output_dir": str(out_dir),
        "run": run_record(
            config=config_record(config_path) if config_path else {"resolved": recipe},
            seed=seed,
        ),
    }

    if dry_run:
        write_manifest(Path(recipe["output_dir"]) / "train_dry_run_manifest.json", plan)
        return plan

    _ensure_posttrain_deps()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    tok_source = str(model_cfg.get("tokenizer") or base_model)
    tokenizer = AutoTokenizer.from_pretrained(tok_source)
    if chat_template_path.is_file():
        tokenizer.chat_template = chat_template_path.read_text(encoding="utf-8")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cuda_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    dtype = torch.bfloat16 if (cuda_bf16 or mps_available) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(base_model), dtype=dtype)

    work_dir = Path(recipe["output_dir"]) / "checkpoints"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    proj_train = project_training_columns(train_path, work_dir / "train_projected.jsonl", method)
    data_files: dict[str, str] = {"train": str(proj_train)}
    if val_count > 0:
        proj_val = project_training_columns(val_path, work_dir / "val_projected.jsonl", method)
        data_files["eval"] = str(proj_val)
    ds = load_dataset("json", data_files=data_files)

    peft_config = None
    if train_cfg["tuning"] == "lora":
        lora = train_cfg.get("lora") or {}
        peft_config = LoraConfig(
            r=int(lora.get("r", 32)),
            lora_alpha=int(lora.get("alpha", 64)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )

    eval_strategy = "epoch" if val_count > 0 else "no"

    if method == "sft":
        sft_args = SFTConfig(
            output_dir=str(work_dir),
            num_train_epochs=float(train_cfg["epochs"]),
            learning_rate=float(train_cfg["learning_rate"]),
            per_device_train_batch_size=micro_batch,
            gradient_accumulation_steps=grad_accum,
            lr_scheduler_type=str(train_cfg.get("lr_scheduler", "cosine")),
            warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
            bf16=cuda_bf16,
            logging_steps=int(train_cfg.get("logging_steps", 10)),
            eval_strategy=eval_strategy,
            save_strategy="epoch",
            seed=seed,
            max_length=int(model_cfg["max_seq_len"]),
            assistant_only_loss=(loss_mask_mode == "trl_generation_tag"),
            report_to=str(train_cfg.get("report_to", "none")),
        )
        trainer_kwargs: dict[str, Any] = {}
        if loss_mask_mode == "collator_mask":
            from transformers import DataCollatorForSeq2Seq

            base_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX)
            trainer_kwargs["data_collator"] = build_assistant_mask_collator(tokenizer, base_collator)

        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=ds["train"],
            eval_dataset=ds.get("eval"),
            processing_class=tokenizer,
            peft_config=peft_config,
            **trainer_kwargs,
        )
    else:
        dpo_args = DPOConfig(
            output_dir=str(work_dir),
            num_train_epochs=float(train_cfg["epochs"]),
            learning_rate=float(train_cfg["learning_rate"]),
            per_device_train_batch_size=micro_batch,
            gradient_accumulation_steps=grad_accum,
            beta=float(train_cfg["beta"]),
            rpo_alpha=float(train_cfg["rpo_alpha"]) if float(train_cfg["rpo_alpha"]) > 0 else None,
            lr_scheduler_type=str(train_cfg.get("lr_scheduler", "cosine")),
            warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
            bf16=cuda_bf16,
            logging_steps=int(train_cfg.get("logging_steps", 10)),
            eval_strategy=eval_strategy,
            save_strategy="epoch",
            seed=seed,
            max_length=int(model_cfg["max_seq_len"]),
            report_to=str(train_cfg.get("report_to", "none")),
        )
        trainer = DPOTrainer(
            model=model,
            args=dpo_args,
            train_dataset=ds["train"],
            eval_dataset=ds.get("eval"),
            processing_class=tokenizer,
            peft_config=peft_config,
        )

    train_result = trainer.train()
    trained_model = trainer.model
    if train_cfg["tuning"] == "lora" and train_cfg["merge_adapter"] and hasattr(trained_model, "merge_and_unload"):
        trained_model = trained_model.merge_and_unload()

    trained_model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    _finalize_tokenizer_compat(out_dir, chat_template_path)

    # Verify Rai tokenizer contract when the model uses Rai's pinned special tokens.
    tok_check = None
    if tokenizer.convert_tokens_to_ids(IM_START) == 3 and tokenizer.convert_tokens_to_ids(IM_END) == 4:
        tok_check = check_tokenizer_dir(out_dir, require_compat=True)

    manifest = {
        **plan,
        "metrics": dict(train_result.metrics),
        "tokenizer_check": tok_check,
    }
    write_manifest(out_dir / "manifest.json", manifest)
    return manifest
