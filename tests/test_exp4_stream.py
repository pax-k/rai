"""Tests for Experiment 4 diacritic policies & metadata selector in rai.stream."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from rai.stream import build_stream


def _tiny_tok(out: Path) -> Path:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=200, min_frequency=1)
    tok.train_from_iterator(["România are școli și universități bune. Romania are scoli bune."], trainer=trainer)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    return out


def _write_heldout(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "dummy.jsonl").write_text(json.dumps({"id": "h1", "text": "zzzzz unique heldout text zzzzz"}) + "\n")
    (d / "manifest.json").write_text(
        json.dumps({"domains": {"dummy": {"path": "dummy.jsonl", "docs": 1}}}) + "\n"
    )
    return d


def test_exp4_drop_and_restore_policies(tmp_path: Path) -> None:
    tok_dir = _tiny_tok(tmp_path / "tok")
    ho_dir = _write_heldout(tmp_path / "ho")

    clean_text = "România este o țară frumoasă în Europa Centrală și are mulți munți și râuri. " * 6
    stripped_text = "Romania este o tara frumoasa in Europa Centrala si are multi munti si rauri. " * 6
    src_file = tmp_path / "ro.jsonl"
    rows = []
    for i in range(10):
        rows.append({"id": f"clean_{i}", "text": clean_text, "metadata": {"nearly_diacritic_free": False, "source": "web"}})
        rows.append({"id": f"strip_{i}", "text": stripped_text, "metadata": {"nearly_diacritic_free": True, "source": "web"}})
    src_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # Drop policy removes all 10 stripped docs
    cfg_drop = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": 200,
        "seed": 0,
        "max_passes": 4,
        "shuffle_buffer_docs": 10,
        "heldout": [str(ho_dir)],
        "sources": {"ro_web": {"paths": [str(src_file)], "share": 1.0, "diacritic_policy": "drop"}},
    }
    m_drop = build_stream(cfg_drop, tmp_path / "out_drop")
    assert m_drop["sources"]["ro_web"]["diacritic_dropped"] == 10

    # Restore 50% restores a deterministic subset without crashing
    cfg_restore = {
        **cfg_drop,
        "sources": {
            "ro_web": {
                "paths": [str(src_file)],
                "share": 1.0,
                "diacritic_policy": "restore",
                "restore_fraction": 0.5,
                "restorer": "identity",
            }
        },
    }
    m_res = build_stream(cfg_restore, tmp_path / "out_res")
    assert 0 < m_res["sources"]["ro_web"]["diacritic_restored"] < 10
