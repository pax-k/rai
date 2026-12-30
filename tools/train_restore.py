"""CLI: Train the native PyTorch CharCNN+BiGRU Romanian diacritic tagger (D5, Apache 2.0).

Streams clean Romanian text (`diacritic_rate >= min_diacritic_rate`), generates MEID-style
diacritic-stripped pairs on the fly, trains with loss strictly on diacriticizable positions,
and exports a self-contained checkpoint (`model.pt`, `config.json`, `manifest.json`) ready for
`tools/bench_restore.py --restorers identity char:<out_dir>` and `rai.steps.DiacriticRestorer`.

Usage:
    uv run python tools/train_restore.py \
      --input eval/tokenizer/wiki.jsonl eval/tokenizer/legal.jsonl \
      --out outputs/restore_models/char-small --epochs 5
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rai.io import iter_texts
from rai.manifest import run_record, write_manifest
from rai.restore import (
    CHAR_PAD_ID,
    CHAR_TAG_LABELS,
    CHAR_VOCAB_SIZE,
    CharTaggerRestorer,
    _chunk_text,
    _select_torch_device,
    aggregate_scores,
    build_char_tagger_model,
    encode_char_ids,
    encode_char_targets,
    inject_diacritic_noise,
    restore_safe,
    score_restoration,
)
from rai.text import diacritic_rate, normalize


def _prepare_chunks(
    inputs: list[str],
    *,
    text_key: str,
    min_diacritic_rate: float,
    min_chars: int,
    chunk_chars: int,
    max_chunks: int | None,
) -> list[str]:
    chunks: list[str] = []
    for raw in iter_texts(inputs, text_key=text_key):
        text = normalize(raw).strip()
        if len(text) < min_chars or diacritic_rate(text) < min_diacritic_rate:
            continue
        for c in _chunk_text(text, chunk_chars):
            c_clean = c.strip()
            if len(c_clean) >= min_chars and diacritic_rate(c_clean) >= min_diacritic_rate:
                chunks.append(c_clean)
                if max_chunks is not None and len(chunks) >= max_chunks:
                    return chunks
    return chunks


def train_char_tagger(
    inputs: list[str],
    out_dir: str | Path,
    *,
    text_key: str = "text",
    min_diacritic_rate: float = 0.04,
    min_chars: int = 40,
    chunk_chars: int = 384,
    max_chunks: int | None = None,
    val_ratio: float = 0.05,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 3e-3,
    emb_dim: int = 64,
    cnn_channels: int = 128,
    hidden_size: int = 192,
    num_layers: int = 2,
    dropout: float = 0.1,
    seed: int = 42,
) -> dict:
    """Train and export a CharCNN+BiGRU diacritic tagger, returning validation metrics & manifest."""
    import torch
    from torch import nn

    chunks = _prepare_chunks(
        inputs,
        text_key=text_key,
        min_diacritic_rate=min_diacritic_rate,
        min_chars=min_chars,
        chunk_chars=chunk_chars,
        max_chunks=max_chunks,
    )
    if len(chunks) < 2:
        raise ValueError(f"need at least 2 clean chunks to train, found {len(chunks)} from {inputs}")

    rng = random.Random(seed)
    rng.shuffle(chunks)
    n_val = max(1, int(len(chunks) * val_ratio))
    val_chunks = chunks[:n_val]
    train_chunks = chunks[n_val:]

    torch.manual_seed(seed)
    device = _select_torch_device()
    model = build_char_tagger_model(
        vocab_size=CHAR_VOCAB_SIZE,
        emb_dim=emb_dim,
        cnn_channels=cnn_channels,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * ((len(train_chunks) + batch_size - 1) // batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_chunks)
        loss_sum = 0.0
        n_batches = 0

        for b_idx in range(0, len(train_chunks), batch_size):
            batch_gold = train_chunks[b_idx : b_idx + batch_size]
            x_list: list[list[int]] = []
            y_list: list[list[int]] = []
            for j, gold in enumerate(batch_gold):
                # Mix full stripping (80%), word-level partial stripping (15%), cedilla-only (5%).
                r = rng.random()
                if r < 0.80:
                    noisy = inject_diacritic_noise(gold, drop_prob=1.0, mode="all", seed=seed + epoch * 10000 + b_idx + j)
                elif r < 0.95:
                    noisy = inject_diacritic_noise(gold, drop_prob=0.5, mode="word", seed=seed + epoch * 10000 + b_idx + j)
                else:
                    noisy = inject_diacritic_noise(gold, drop_prob=1.0, mode="cedilla_only", seed=seed + epoch * 10000 + b_idx + j)
                x_list.append(encode_char_ids(noisy))
                y_list.append(encode_char_targets(gold, noisy))

            max_len = max(len(x) for x in x_list)
            x_pad = [x + [CHAR_PAD_ID] * (max_len - len(x)) for x in x_list]
            y_pad = [y + [-100] * (max_len - len(y)) for y in y_list]

            inp = torch.tensor(x_pad, dtype=torch.long, device=device)
            tgt = torch.tensor(y_pad, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inp)
            loss = criterion(logits.reshape(-1, len(CHAR_TAG_LABELS)), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            n_batches += 1

        history.append({"epoch": epoch, "train_loss": round(loss_sum / max(1, n_batches), 5)})

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "arch": "CharCNNBiGRU",
        "vocab_size": CHAR_VOCAB_SIZE,
        "labels": list(CHAR_TAG_LABELS),
        "emb_dim": emb_dim,
        "cnn_channels": cnn_channels,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "chunk_chars": chunk_chars,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "model.pt")

    # Evaluate on held-out val chunks (fully stripped) using the exact same D5 scoring harness.
    restorer = CharTaggerRestorer(out, chunk_chars=chunk_chars)
    restorer._load()
    val_scores = []
    for idx, gold in enumerate(val_chunks):
        noisy = inject_diacritic_noise(gold, drop_prob=1.0, mode="all", seed=seed + idx)
        inv, elapsed = restore_safe(restorer, noisy)
        val_scores.append(
            score_restoration(
                gold,
                inv.text,
                existing_diacritic_edits=inv.existing_diacritic_edits,
                non_diacritic_edits=inv.non_diacritic_edits,
                elapsed_s=elapsed,
            )
        )
    val_summary = aggregate_scores(val_scores)

    result = {
        "stage": "diacritic_restore_train",
        "device": device,
        "inputs": inputs,
        "train_chunks": len(train_chunks),
        "val_chunks": len(val_chunks),
        "params": sum(p.numel() for p in model.parameters()),
        "config": cfg,
        "history": history,
        "val_metrics": val_summary,
        "output_dir": str(out),
    }
    write_manifest(out / "manifest.json", {**result, "run": run_record(config={"resolved": result}, seed=seed)})
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train native PyTorch CharCNN+BiGRU diacritic tagger (D5).")
    ap.add_argument("--input", nargs="+", required=True, help="Clean Romanian .jsonl/.parquet/.txt inputs")
    ap.add_argument("--out", required=True, help="Output directory for model.pt, config.json, manifest.json")
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--min-diacritic-rate", type=float, default=0.04)
    ap.add_argument("--chunk-chars", type=int, default=384)
    ap.add_argument("--max-chunks", type=int, default=None)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--emb-dim", type=int, default=64)
    ap.add_argument("--cnn-channels", type=int, default=128)
    ap.add_argument("--hidden-size", type=int, default=192)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    res = train_char_tagger(
        args.input,
        args.out,
        text_key=args.text_key,
        min_diacritic_rate=args.min_diacritic_rate,
        chunk_chars=args.chunk_chars,
        max_chunks=args.max_chunks,
        val_ratio=args.val_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        emb_dim=args.emb_dim,
        cnn_channels=args.cnn_channels,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
