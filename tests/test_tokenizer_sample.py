"""Tokenizer sample filter, held-out set and exclusion (specs/001-tokenizer-candidates)."""

import json
from pathlib import Path

import pytest

from rai.tokenizer_sample import (
    Doc,
    FilterSettings,
    HeldoutError,
    HeldoutExcluder,
    SampleError,
    SampleStats,
    build_heldout,
    build_sample,
    iter_docs,
    romanian_reject_reason,
    select_heldout,
)

FIX = Path(__file__).parent / "fixtures" / "tokenizer"


def docs(name):
    return list(iter_docs([str(FIX / name)]))


# --- filter (FR-003, FR-004) ---------------------------------------------------


def test_filter_keeps_romanian_with_and_without_diacritics():
    for d in docs("ro.jsonl"):
        assert romanian_reject_reason(d.text) is None, d.id


@pytest.mark.parametrize("doc_id,reason", [("cyrillic", "non_latin"), ("german", "stop_words"),
                                           ("hungarian", "stop_words"), ("ro_quote", None)])
def test_filter_reasons(doc_id, reason):
    d = next(x for x in docs("foreign.jsonl") if x.id == doc_id)
    assert romanian_reject_reason(d.text) == reason


def test_filter_uses_lid_metadata():
    text = docs("ro.jsonl")[0].text
    assert romanian_reject_reason(text, {"language": "ron", "language_score": 0.95}) is None
    assert romanian_reject_reason(text, {"language": "ron_Latn", "language_score": 0.95}) is None
    assert romanian_reject_reason(text, {"language": "ron", "language_score": 0.7}) == "lid"
    assert romanian_reject_reason(text, {"language": "hun", "language_score": 0.99}) == "lid"
    assert romanian_reject_reason(text, {"language_score": 0.7}, FilterSettings(min_lid_score=0.6)) is None


def test_short_documents_skip_the_stop_word_check():
    assert romanian_reject_reason("Guten Tag und danke") is None


# --- held-out set (FR-006, US2) -------------------------------------------------


def heldout_cfg(**over):
    cfg = {
        "fraction": 1.0, "min_chars": 50, "max_chars": 10_000,
        "domains": {
            "wiki": {"source": "fixture wiki", "licence": "CC BY-SA 4.0", "files": [str(FIX / "wiki.jsonl")], "commit": True},
            "books": {"source": "fixture books", "licence": "CC BY-SA 4.0", "files": [str(FIX / "books.jsonl")], "commit": True},
            "web": {"source": "fixture web", "licence": "per source", "files": [str(FIX / "ro.jsonl")], "commit": False},
        },
    }
    cfg.update(over)
    return cfg


def test_build_heldout_splits_public_and_private(tmp_path):
    pub, priv = tmp_path / "pub", tmp_path / "priv"
    summary = build_heldout(heldout_cfg(), pub, priv)
    assert sorted(p.name for p in pub.iterdir()) == ["books.jsonl", "manifest.json", "wiki.jsonl"]
    assert sorted(p.name for p in priv.iterdir()) == ["manifest.json", "web.jsonl"]
    manifest = json.loads((pub / "manifest.json").read_text())
    assert set(manifest["domains"]) == {"wiki", "books"}
    assert manifest["domains"]["wiki"]["licence"] == "CC BY-SA 4.0"
    rec = json.loads((pub / "wiki.jsonl").read_text().splitlines()[0])
    assert set(rec) == {"id", "domain", "source", "licence", "text"}
    assert summary["web"]["docs"] == len(docs("ro.jsonl"))


def test_build_heldout_is_deterministic(tmp_path):
    cfg = heldout_cfg(fraction=0.5, min_chars=0)
    build_heldout(cfg, tmp_path / "a", tmp_path / "pa")
    build_heldout(cfg, tmp_path / "b", tmp_path / "pb")
    assert (tmp_path / "a/wiki.jsonl").read_text() == (tmp_path / "b/wiki.jsonl").read_text()
    assert (tmp_path / "pa/web.jsonl").read_text() == (tmp_path / "pb/web.jsonl").read_text()


def test_build_heldout_fails_below_min_chars(tmp_path):
    with pytest.raises(HeldoutError, match="below min_chars"):
        build_heldout(heldout_cfg(min_chars=10**6), tmp_path / "p", tmp_path / "q")


def test_build_heldout_requires_a_licence(tmp_path):
    cfg = heldout_cfg()
    cfg["domains"]["wiki"]["licence"] = ""
    with pytest.raises(HeldoutError, match="no licence"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")


def test_select_heldout_normalises():
    out = select_heldout([Doc("x", "Ştiinţa")], "wiki", 1.0, 100)
    assert out[0].text == "Știința"


# --- exclusion and sample (FR-007, US1) ----------------------------------------


def test_excluder_matches_long_and_short_heldout_texts():
    long = docs("wiki.jsonl")[0].text
    ex = HeldoutExcluder([long, "Un text scurt aici."])
    assert ex("Introducere. " + long + " Încheiere.")
    assert ex("un TEXT scurt aici")
    assert not ex(docs("ro.jsonl")[0].text)


def test_sample_drops_heldout_and_foreign_text():
    held = [d.text for d in docs("wiki.jsonl")]
    stats = SampleStats()
    texts = list(build_sample([str(FIX / "ro.jsonl"), str(FIX / "foreign.jsonl")], None, 1.0, 10**6,
                              excluder=HeldoutExcluder(held), stats=stats))
    assert stats.heldout_dropped == 1  # ro2 is also the first wiki text
    assert stats.filter == {"kept": 6, "non_latin": 1, "stop_words": 2}
    assert not any("Министерство" in t or "Stadtverwaltung" in t for t in texts)
    assert all(t in {d.text for d in docs("ro.jsonl") + docs("foreign.jsonl")} for t in texts)  # unchanged


def test_sample_fails_when_a_part_cannot_fill_its_share():
    with pytest.raises(SampleError, match="Romanian by characters"):
        list(build_sample([str(FIX / "ro.jsonl")], [str(FIX / "other.jsonl")], 0.5, 10**6))
