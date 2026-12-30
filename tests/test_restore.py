"""Offline unit and Hypothesis property tests for Romanian diacritic restoration (D5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from rai.restore import (
    DictRestorer,
    HFSeq2SeqRestorer,
    HFTokenTaggerRestorer,
    IdentityRestorer,
    RoDiacriticsRestorer,
    _chunk_text,
    aggregate_scores,
    apply_char_label,
    build_restorer,
    enforce_diacritic_invariants,
    inject_diacritic_noise,
    paired_bootstrap_der,
    restore_safe,
    score_restoration,
    strip_diacritics_ro,
)
from rai.text import RO_DIACRITICS, normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.bench_restore import run_benchmark

_RO_ALPHABET = "aăâîșțbcdefghijklmnopqrstuvwxyzAĂÂÎȘȚBCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?-/()_\n"


def test_strip_diacritics_ro_and_noise_modes():
    src = "Școala românească își păstrează țelul în 2026 (https://rai.ro/ș)."
    stripped = strip_diacritics_ro(src)
    assert stripped == "Scoala romaneasca isi pastreaza telul in 2026 (https://rai.ro/s)."
    assert strip_diacritics_ro(stripped) == stripped

    ced_only = inject_diacritic_noise(src, drop_prob=1.0, mode="cedilla_only")
    assert "ș" not in ced_only and "Ș" not in ced_only and "ț" not in ced_only
    assert "ă" in ced_only and "â" in ced_only and "î" in ced_only


def test_enforce_invariants_reverts_existing_diacritic_and_seq2seq_hallucinations():
    # Equal-length: tries to overwrite existing `ș`, alter a digit, and validly restore `t` -> `ț`.
    orig = "școala din tara 2026"
    cand = "scoala din țara 2027"
    res = enforce_diacritic_invariants(orig, cand)
    assert res.text == "școala din țara 2026"
    assert res.existing_diacritic_edits == 1
    assert res.non_diacritic_edits == 1

    # Length-mismatch (ByT5-style typo rewrite + valid diacritic restoration).
    orig2 = "In Romania codul `foo_bar()` merge bine."
    cand2 = "În România codul `foo_baz_extra()` merge foarte bine."
    res2 = enforce_diacritic_invariants(orig2, cand2)
    assert res2.text == "În România codul `foo_bar()` merge bine."
    assert res2.non_diacritic_edits > 0
    assert strip_diacritics_ro(res2.text) == strip_diacritics_ro(orig2)


def test_score_restoration_and_paired_bootstrap():
    gold = "România își păstrează tradiția."
    stripped = strip_diacritics_ro(gold)

    perfect = score_restoration(gold, gold)
    assert perfect.der == 0.0
    assert perfect.wder == 0.0
    assert perfect.cer == 0.0

    no_op = score_restoration(gold, stripped)
    assert no_op.diac_errors == 6  # â, î, ș, ă, ă, ț (all 6 Romanian diacritics)
    assert no_op.word_errors == 4
    assert no_op.der > 0.0
    assert no_op.wder == 1.0

    restorer = DictRestorer({"romania": "România", "traditia": "tradiția"})
    inv, elapsed = restore_safe(restorer, stripped)
    partial = score_restoration(gold, inv.text, elapsed_s=elapsed)
    assert partial.der < no_op.der

    boot = paired_bootstrap_der([partial, partial], [no_op, no_op], n_resamples=200, seed=7)
    assert boot["diff"] < 0.0
    assert boot["ci_high"] <= 0.0

    agg = aggregate_scores([no_op, partial])
    assert agg["docs"] == 2
    assert agg["der"] > 0.0
    assert agg["sentences_with_diac_positions"] == 2
    assert agg["sentence_accuracy"] == 0.0

    # Sentence-level accuracy catches context-sensitive single-word errors (e.g. fata vs fața).
    ctx_gold = "În parc, fata citește o carte interesantă. După alergare, avea fața roșie de efort."
    ctx_err = "În parc, fata citește o carte interesantă. După alergare, avea fata roșie de efort."
    ctx_score = score_restoration(ctx_gold, ctx_err)
    assert ctx_score.sentence_total == 2
    assert ctx_score.sentence_errors == 1
    assert ctx_score.sentence_accuracy == 0.5
    assert ctx_score.word_errors == 1


@settings(max_examples=80, deadline=None)
@given(
    orig=st.text(alphabet=_RO_ALPHABET, min_size=0, max_size=80),
    cand=st.text(alphabet=_RO_ALPHABET, min_size=0, max_size=80),
)
def test_property_invariants_never_modify_existing_diacritics_or_skeleton(orig: str, cand: str):
    norm_orig = normalize(orig)
    res = enforce_diacritic_invariants(orig, cand)

    # 1. Exact diacritic-stripped skeleton is always preserved (0 hallucinations, 0 length drift).
    assert strip_diacritics_ro(res.text) == strip_diacritics_ro(norm_orig)
    assert len(res.text) == len(norm_orig)

    # 2. Every character that already had a Romanian diacritic is untouched.
    for o_ch, r_ch in zip(norm_orig, res.text, strict=True):
        if o_ch in RO_DIACRITICS:
            assert r_ch == o_ch


@settings(max_examples=40, deadline=None)
@given(text=st.text(alphabet=_RO_ALPHABET, min_size=1, max_size=80))
def test_property_strip_is_idempotent_and_identity_has_zero_forbidden_edits(text: str):
    stripped = strip_diacritics_ro(text)
    assert not any(ch in RO_DIACRITICS for ch in stripped)
    assert strip_diacritics_ro(stripped) == stripped

    inv, _ = restore_safe(IdentityRestorer(), text)
    assert inv.text == normalize(text)
    assert inv.existing_diacritic_edits == 0
    assert inv.non_diacritic_edits == 0


def test_bench_restore_cli_offline_on_fixture(tmp_path: Path):
    gold_path = tmp_path / "gold.jsonl"
    rows = [
        {"text": "București este capitala României și are o populație numeroasă."},
        {"text": "Constituția garantează drepturile cetățenilor în fața legii."},
        {"text": "Învățământul românesc folosește diacritice corecte cu virgulă dedesubt."},
    ]
    gold_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "bench_out"
    res = run_benchmark([str(gold_path)], ["identity"], max_docs=3, out_dir=out_dir)

    assert res["docs"] == 3
    assert res["restorers"]["identity"]["der"] > 0.0
    assert res["restorers"]["identity"]["non_diacritic_edit_rate"] == 0.0
    assert (out_dir / "results.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "manifest.json").is_file()


def test_chunk_text_and_adapter_specs():
    text = "Prima propoziție în română. A doua propoziție este puțin mai lungă! A treia se termină aici."
    chunks = _chunk_text(text, max_chars=35)
    assert "".join(chunks) == text
    assert all(len(c) <= 35 for c in chunks)

    assert apply_char_label("s", "s_comma") == "ș"
    assert apply_char_label("S", "ș") == "Ș"
    assert apply_char_label("a", "a_circ") == "â"
    assert apply_char_label("b", "s_comma") == "b"  # non-diacriticizable untouched
    assert apply_char_label("a", "t_comma") == "a"  # wrong family rejected

    assert isinstance(build_restorer("identity"), IdentityRestorer)
    assert isinstance(build_restorer("upb"), RoDiacriticsRestorer)
    assert isinstance(build_restorer("tagger:readerbench/RoBERT-base"), HFTokenTaggerRestorer)
    assert isinstance(build_restorer("seq2seq:klusai/diacritics-byt5-small-ro"), HFSeq2SeqRestorer)


def test_datatrove_diacritic_restorer_step_respects_flag_and_fraction():
    from datatrove.data import Document

    from rai.steps import DiacriticAnnotator, DiacriticRestorer

    docs = [
        Document(
            text="Romania isi pastreaza traditia in 2026 " + ("si codul ramane curat " * 12),
            id="doc-free",
        ),
        Document(
            text="România își păstrează tradiția în 2026 " + ("și codul rămâne curat " * 12),
            id="doc-clean",
        ),
    ]
    annotated = list(DiacriticAnnotator(threshold=0.005, min_letters=50).run(iter(docs)))
    assert annotated[0].metadata["nearly_diacritic_free"] is True
    assert annotated[1].metadata["nearly_diacritic_free"] is False

    step = DiacriticRestorer(
        restorer=DictRestorer({"romania": "România", "traditia": "tradiția", "si": "și"}),
        only_flagged=True,
        restore_fraction=1.0,
    )
    out = list(step.run(iter(annotated)))
    assert out[0].metadata["diacritics_restored"] is True
    assert "România" in out[0].text and "tradiția" in out[0].text
    assert out[1].metadata["diacritics_restored"] is False
    assert out[1].text == annotated[1].text


def test_char_tagger_train_export_and_bench_end_to_end(tmp_path: Path):
    from tools.train_restore import train_char_tagger

    gold_path = tmp_path / "clean_ro.jsonl"
    sentences = [
        "România își păstrează tradiția și instituțiile democratice în fiecare județ.",
        "Școala românească pregătește generații noi pentru cercetare și inginerie.",
        "Constituția garantează drepturile și libertățile fundamentale ale cetățenilor.",
        "Învățământul superior din București, Cluj și Iași dezvoltă proiecte științifice.",
    ] * 4
    gold_path.write_text("\n".join(json.dumps({"text": s}, ensure_ascii=False) for s in sentences) + "\n", encoding="utf-8")

    model_dir = tmp_path / "char_model"
    res = train_char_tagger(
        [str(gold_path)],
        model_dir,
        epochs=2,
        batch_size=4,
        emb_dim=16,
        cnn_channels=32,
        hidden_size=32,
        num_layers=1,
        val_ratio=0.25,
        seed=42,
    )
    assert (model_dir / "model.pt").is_file()
    assert (model_dir / "config.json").is_file()
    assert (model_dir / "manifest.json").is_file()
    assert res["val_metrics"]["non_diacritic_edit_rate"] == 0.0

    bench = run_benchmark([str(gold_path)], ["identity", f"char:{model_dir}"], max_docs=4)
    char_key = f"char:{model_dir}"
    assert bench["restorers"][char_key]["non_diacritic_edit_rate"] == 0.0
    assert bench["restorers"][char_key]["existing_diacritic_edits"] == 0
