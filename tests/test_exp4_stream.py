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


def test_exp4_heldout_checked_before_restore_and_diacritic_folded(tmp_path: Path) -> None:
    """X4 P0 regression: diacritic-stripped doc matching diacritic-rich held-out must be dropped before restore."""
    from rai.tokenizer_sample import HeldoutExcluder

    held_rich = (
        "Acesta este un articol unic de evaluare despre școlile și universitățile din România "
        "care are peste treisprezece cuvinte."
    )
    stripped = (
        "Acesta este un articol unic de evaluare despre scolile si universitatile din Romania "
        "care are peste treisprezece cuvinte."
    )
    assert HeldoutExcluder([held_rich], diacritic_folded=True)(stripped) is True
    assert HeldoutExcluder([held_rich], diacritic_folded=False)(stripped) is False

    tok_dir = _tiny_tok(tmp_path / "tok")
    ho_dir = tmp_path / "ho"
    ho_dir.mkdir(parents=True, exist_ok=True)
    (ho_dir / "web.jsonl").write_text(json.dumps({"id": "h1", "text": held_rich}, ensure_ascii=False) + "\n", encoding="utf-8")
    (ho_dir / "manifest.json").write_text(
        json.dumps({"domains": {"web": {"path": "web.jsonl", "docs": 1}}}) + "\n", encoding="utf-8"
    )

    clean = "România este o țară frumoasă în Europa Centrală și are mulți munți și râuri. " * 6
    src_file = tmp_path / "ro.jsonl"
    rows = [
        {"id": f"clean_{i}", "text": clean, "metadata": {"nearly_diacritic_free": False}}
        for i in range(6)
    ] + [
        {"id": "leaked_stripped", "text": stripped * 4, "metadata": {"nearly_diacritic_free": True}},
    ]
    src_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    cfg = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": 200,
        "seed": 0,
        "max_passes": 4,
        "shuffle_buffer_docs": 10,
        "heldout": [str(ho_dir)],
        "sources": {
            "ro_web": {
                "paths": [str(src_file)],
                "share": 1.0,
                "diacritic_policy": "restore",
                "restore_fraction": 1.0,
                "restorer": "identity",
            }
        },
    }
    m = build_stream(cfg, tmp_path / "out")
    assert m["sources"]["ro_web"]["heldout_dropped"] == 1
    assert m["sources"]["ro_web"]["diacritic_restored"] == 0


def test_stream_validate_restorer_specs_and_mix_configs() -> None:
    """Validate all repo stream configs and reject invalid restorer spec syntax."""
    import pytest
    import yaml

    from rai.stream import StreamError, _validate

    root = Path(__file__).resolve().parents[1]
    for name in (
        "exp2.yaml",
        "exp3_ro30.yaml",
        "exp3_ro50.yaml",
        "exp4_drop.yaml",
        "exp4_keep.yaml",
        "exp4_restore100.yaml",
        "exp4_restore85.yaml",
    ):
        cfg = yaml.safe_load((root / "configs/mix" / name).read_text(encoding="utf-8"))
        _validate(cfg)
        assert "heldout_files" in cfg
        if name.startswith("exp4_"):
            assert cfg["reference_tokenizer"] == "tokenizer/frozen/bpe-96k-ro70"
        if "restore" in name:
            assert cfg["sources"]["ro_web"]["restorer"] == "char:outputs/restore_models/char-proto"

    bad_cfg = {
        "total_reference_tokens": 1000,
        "max_passes": 2,
        "shuffle_buffer_docs": 10,
        "sources": {
            "ro_web": {
                "paths": ["x.jsonl"],
                "share": 1.0,
                "diacritic_policy": "restore",
                "restorer": "artifacts/restore/tagger.json",
            }
        },
    }
    with pytest.raises(StreamError, match="invalid restorer spec"):
        _validate(bad_cfg)


def test_stream_heldout_files_release_guard_and_skip_dropped_on_pass_gt_0(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from rai.stream import StreamError, _Source
    from rai.tokenizer_sample import HeldoutError

    tok_dir = _tiny_tok(tmp_path / "tok")
    ho_dir = _write_heldout(tmp_path / "ho")
    extra_ho = tmp_path / "code_heldout.jsonl"
    code_secret = "def unique_heldout_function_alpha(beta, gamma): return beta * gamma + 123456789"
    extra_ho.write_text(json.dumps({"text": code_secret}) + "\n", encoding="utf-8")

    clean_text = "România este o țară frumoasă în Europa Centrală și are mulți munți și râuri. " * 4
    src_file = tmp_path / "src.jsonl"
    rows = [
        {"id": f"c_{i}", "text": clean_text, "metadata": {"nearly_diacritic_free": False}}
        for i in range(4)
    ] + [
        {"id": "dropped_code", "text": code_secret, "metadata": {"nearly_diacritic_free": False}},
    ]
    src_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # --release guard rejects unverified source
    cfg_unverified = {
        "reference_tokenizer": str(tok_dir),
        "total_reference_tokens": 1500,
        "seed": 0,
        "max_passes": 4,
        "shuffle_buffer_docs": 4,
        "heldout": [str(ho_dir)],
        "heldout_files": [str(extra_ho)],
        "sources": {"ro_web": {"paths": [str(src_file)], "share": 1.0, "verified": False}},
    }
    with pytest.raises(StreamError, match="--release"):
        build_stream(cfg_unverified, tmp_path / "out_rel", release=True)

    # Missing heldout_files entry fails closed with HeldoutError
    cfg_missing_ho = {**cfg_unverified, "heldout_files": [str(tmp_path / "nonexistent.jsonl")]}
    with pytest.raises(HeldoutError, match="heldout_files"):
        build_stream(cfg_missing_ho, tmp_path / "out_missing")

    # Track _transform_doc calls across multi-pass stream: dropped_code must NOT be transformed on p > 0
    seen_ids: list[str] = []
    orig_transform = _Source._transform_doc

    def spy_transform(self, doc_id, text, metadata, count_stats):
        seen_ids.append(doc_id)
        return orig_transform(self, doc_id, text, metadata, count_stats)

    monkeypatch.setattr(_Source, "_transform_doc", spy_transform)
    m = build_stream(cfg_unverified, tmp_path / "out_ok")
    assert m["sources"]["ro_web"]["heldout_dropped"] == 1
    assert m["sources"]["ro_web"]["passes_used"] >= 2
    assert "dropped_code" not in seen_ids
