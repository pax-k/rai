"""Tokenizer sample filter, held-out set and exclusion (specs/001-tokenizer-candidates)."""

import json
import random
from pathlib import Path

import pytest

from rai.text import is_valid_cnp
from rai.tokenizer_sample import (
    Doc,
    FilterSettings,
    HeldoutError,
    HeldoutExcluder,
    SampleError,
    SampleStats,
    build_heldout,
    common_budget,
    heldout_texts,
    iter_docs,
    prepare_parts,
    romanian_reject_reason,
    sample_texts,
    select_heldout,
)

FIX = Path(__file__).parent / "fixtures" / "tokenizer"


def docs(name):
    return list(iter_docs([str(FIX / name)]))


def write_jsonl(path, recs):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    return str(path)


# --- filter (FR-003, FR-004) ---------------------------------------------------


def test_filter_keeps_romanian_with_and_without_diacritics():
    for d in docs("ro.jsonl"):
        assert romanian_reject_reason(d.text) is None, d.id


@pytest.mark.parametrize("doc_id,reason", [
    ("cyrillic", "non_latin"), ("german", "stop_words"), ("hungarian", "stop_words"),
    ("italian", "stop_words"), ("spanish", "stop_words"), ("portuguese", "stop_words"),
    ("french", "stop_words"), ("english", "stop_words"),
    ("ro_quote", None),                      # a two-letter Cyrillic quote: under 5% of letters
    ("ro_long_cyrillic_quote", "non_latin"),  # a whole Cyrillic line: over 5% of letters
    ("ro_fullwidth", None),                  # fullwidth Latin letters are Latin
])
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


def test_short_documents_skip_the_function_word_check():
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
    summary = build_heldout(heldout_cfg(), pub, priv, created="2026-12-27T00:00:00+00:00")
    assert sorted(p.name for p in pub.iterdir()) == ["books.jsonl", "manifest.json", "wiki.jsonl"]
    assert sorted(p.name for p in priv.iterdir()) == ["manifest.json", "web.jsonl"]
    manifest = json.loads((pub / "manifest.json").read_text())
    assert manifest == json.loads((priv / "manifest.json").read_text())  # one manifest, every domain
    assert set(manifest["domains"]) == {"wiki", "books", "web"}
    assert manifest["created"] == "2026-12-27T00:00:00+00:00" and manifest["commit"]
    assert manifest["domains"]["wiki"]["licence"] == "CC BY-SA 4.0"
    assert manifest["domains"]["wiki"]["verified"] is False
    rec = json.loads((pub / "wiki.jsonl").read_text().splitlines()[0])
    assert {"id", "domain", "source", "licence", "text"} <= set(rec)
    assert summary["web"]["docs"] == len(docs("ro.jsonl"))


def test_build_heldout_is_deterministic_and_independent_of_file_order(tmp_path):
    recs = [{"id": f"d{i}", "text": f"Documentul numărul {i} are un text scurt pentru test."} for i in range(200)]
    a = write_jsonl(tmp_path / "a.jsonl", recs[:100])
    b = write_jsonl(tmp_path / "b.jsonl", recs[100:])
    shuffled = recs[:]
    random.Random(1).shuffle(shuffled)
    c = write_jsonl(tmp_path / "c.jsonl", shuffled)
    base = {"fraction": 0.5, "min_chars": 0, "max_chars": 2_000}
    dom = {"source": "s", "licence": "l", "commit": True}
    build_heldout({**base, "domains": {"x": {**dom, "files": [a, b]}}}, tmp_path / "p1", tmp_path / "q1")
    build_heldout({**base, "domains": {"x": {**dom, "files": [c]}}}, tmp_path / "p2", tmp_path / "q2")
    ids1 = [json.loads(x)["id"] for x in (tmp_path / "p1/x.jsonl").read_text().splitlines()]
    ids2 = [json.loads(x)["id"] for x in (tmp_path / "p2/x.jsonl").read_text().splitlines()]
    assert ids1 == ids2 and 0 < len(ids1) < 100


def test_build_heldout_fails_below_min_chars_and_writes_nothing(tmp_path):
    cfg = heldout_cfg()
    cfg["domains"]["web"]["min_chars"] = 10**6  # the last domain fails
    with pytest.raises(HeldoutError, match="below min_chars"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")
    assert not (tmp_path / "p").exists() and not (tmp_path / "q").exists()


def test_build_heldout_requires_a_licence(tmp_path):
    cfg = heldout_cfg()
    cfg["domains"]["wiki"]["licence"] = ""
    with pytest.raises(HeldoutError, match="no licence"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")


def test_build_heldout_reports_missing_files(tmp_path):
    cfg = heldout_cfg()
    cfg["domains"]["wiki"]["files"] = [str(tmp_path / "nothing*.parquet")]
    with pytest.raises(HeldoutError, match="wiki"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")


def test_build_heldout_rejects_duplicate_ids(tmp_path):
    f = write_jsonl(tmp_path / "d.jsonl", [{"id": "x", "text": "un text"}, {"id": "x", "text": "alt text"}])
    cfg = {"fraction": 1.0, "min_chars": 0, "domains": {"w": {"source": "s", "licence": "l", "files": [f]}}}
    with pytest.raises(HeldoutError, match="duplicate"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")


def test_fallback_ids_differ_between_directories(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write_jsonl(tmp_path / "a/heldout.jsonl", [{"text": "primul"}])
    write_jsonl(tmp_path / "b/heldout.jsonl", [{"text": "al doilea"}])
    ids = [d.id for d in iter_docs([str(tmp_path / "*/heldout.jsonl")])]
    assert len(set(ids)) == 2


def test_build_heldout_where_and_exclude_select_by_metadata(tmp_path):
    f = write_jsonl(tmp_path / "000_00000.jsonl", [
        {"id": "a", "text": "Legea nr. 1 privind ceva.", "metadata": {"source": "institutional"}},
        {"id": "b", "text": "Un articol de pe web.", "metadata": {"source": "fineweb2"}},
    ])
    dom = {"source": "s", "licence": "l", "files": [f]}
    cfg = {"fraction": 1.0, "min_chars": 0, "domains": {
        "legal": {**dom, "where": {"source": "institutional"}},
        "web": {**dom, "exclude": {"source": "institutional"}},
        "legal_off": {**dom, "enabled": False, "reason": "no source"},
    }}
    build_heldout(cfg, tmp_path / "p", tmp_path / "q")
    assert [json.loads(x)["id"] for x in (tmp_path / "q/legal.jsonl").read_text().splitlines()] == ["a"]
    assert [json.loads(x)["id"] for x in (tmp_path / "q/web.jsonl").read_text().splitlines()] == ["b"]
    assert json.loads((tmp_path / "q/manifest.json").read_text())["skipped"] == {"legal_off": "no source"}


def test_build_heldout_keeps_attribution(tmp_path):
    f = write_jsonl(tmp_path / "w.jsonl", [{"id": "1", "url": "https://ro.wikisource.org/wiki/X", "title": "X",
                                            "text": "Un poem vechi."}])
    cfg = {"fraction": 1.0, "min_chars": 0, "domains": {"books": {"source": "s", "licence": "l", "files": [f],
                                                                   "commit": True}}}
    build_heldout(cfg, tmp_path / "p", tmp_path / "q")
    rec = json.loads((tmp_path / "p/books.jsonl").read_text())
    assert rec["url"] == "https://ro.wikisource.org/wiki/X" and rec["title"] == "X"


def test_select_heldout_normalises_and_masks_cnps():
    cnp = "1960101400011"
    assert is_valid_cnp(cnp)
    out, masked = select_heldout([Doc("x", f"Ştiinţa, CNP {cnp}.")], "wiki", 1.0, 100)
    assert out[0].text.startswith("Știința") and cnp not in out[0].text and masked == 1


def test_heldout_texts_requires_a_manifest(tmp_path):
    write_jsonl(tmp_path / "wiki.jsonl", [{"id": "1", "text": "x"}])
    with pytest.raises(HeldoutError, match="manifest"):
        heldout_texts([tmp_path])


# --- exclusion and sample (FR-007, US1) ----------------------------------------


def test_excluder_matches_long_and_short_heldout_texts():
    long = docs("wiki.jsonl")[0].text
    ex = HeldoutExcluder([long, "Un text scurt aici."])
    assert ex("Introducere. " + long + " Încheiere.")
    assert ex("un TEXT scurt aici")
    assert not ex(docs("ro.jsonl")[0].text)
    assert not ex("Am scris un text scurt aici ieri.")  # a short held-out text matches only as a whole document


def test_excluder_matches_any_13_word_window_of_a_long_text():
    words = docs("wiki.jsonl")[0].text.split()
    assert len(words) > 30
    ex = HeldoutExcluder([" ".join(words)])
    window = " ".join(words[10:23])
    assert ex("Alt început de text care nu are legătură. " + window + " Și un sfârșit diferit.")
    assert not ex(" ".join(words[10:22]))  # 12 words of a long text are not enough


def test_parts_drop_heldout_from_both_parts_and_foreign_text(tmp_path):
    held = [d.text for d in docs("wiki.jsonl")]
    other_with_held = write_jsonl(tmp_path / "other.jsonl", [{"text": t["text"]} for t in map(json.loads, (FIX / "other.jsonl").read_text().splitlines())]
                                  + [{"text": "Copied: " + held[0]}])
    parts = prepare_parts([str(FIX / "ro.jsonl"), str(FIX / "foreign.jsonl")], [other_with_held],
                          excluder=HeldoutExcluder(held), workdir=tmp_path / "w")
    assert parts.ro.dropped_docs == {"heldout": 1, "non_latin": 2, "stop_words": 7}
    assert parts.ro.docs == 7  # 5 of ro.jsonl (ro2 is the wiki text) + ro_quote + ro_fullwidth
    assert parts.other.dropped_docs == {"heldout": 1}
    kept = [json.loads(x)["t"] for x in parts.path("ro").read_text().splitlines()]
    originals = {d.text for d in docs("ro.jsonl") + docs("foreign.jsonl")}
    assert all(t in originals for t in kept)  # unchanged texts
    assert sum(parts.ro.by_source.values()) == parts.ro.chars


def test_common_budget_fits_every_share(tmp_path):
    ro = write_jsonl(tmp_path / "ro.jsonl", [{"text": "Text românesc pentru test, care este scurt."}] * 100)
    other = write_jsonl(tmp_path / "en.jsonl", [{"text": "English text."}] * 100)
    parts = prepare_parts([ro], [other], workdir=tmp_path / "w")
    budget = common_budget(parts, [0.475, 0.7], 10**9)
    for share in (0.475, 0.7):
        stats = SampleStats()
        list(sample_texts(parts, share, budget, stats))  # no SampleError
        assert stats.chars["ro"] + stats.chars["other"] <= budget


def test_sample_never_exceeds_a_part_budget(tmp_path):
    ro = write_jsonl(tmp_path / "ro.jsonl", [{"text": "x" * n} for n in (300, 50, 200, 10, 10)])
    parts = prepare_parts([ro], None, FilterSettings(min_words_for_stop=10**9), workdir=tmp_path / "w")
    stats = SampleStats()
    out = list(sample_texts(parts, 1.0, 270, stats))
    assert stats.chars["ro"] <= 270 and out == ["x" * 50, "x" * 200, "x" * 10, "x" * 10]


def test_sample_fails_when_a_part_cannot_fill_its_share(tmp_path):
    parts = prepare_parts([str(FIX / "ro.jsonl")], [str(FIX / "other.jsonl")], workdir=tmp_path / "w")
    with pytest.raises(SampleError, match="Romanian by characters"):
        list(sample_texts(parts, 0.5, 10**6))


# --- review findings (tasks.md Phase 8, second round) ---------------------------


def test_ids_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    f = write_jsonl(tmp_path / "n.jsonl", [{"text": "a"}, {"id": 0, "text": "b"}, {"id": "", "text": "c"}])
    ids1 = [d.id for d in iter_docs([f])]
    monkeypatch.chdir(tmp_path)
    ids2 = [d.id for d in iter_docs(["n.jsonl"])]
    assert ids1 == ids2
    assert ids1[1] == "0" and ids1[0].endswith("n.jsonl:0") and ids1[2].endswith("n.jsonl:2")


def test_build_heldout_fails_on_any_unmatched_pattern(tmp_path):
    cfg = heldout_cfg()
    cfg["domains"]["wiki"]["files"].append(str(tmp_path / "typo*.jsonl"))
    with pytest.raises(HeldoutError, match="typo"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")


def test_build_heldout_rejects_equal_dirs_and_missing_source(tmp_path):
    with pytest.raises(HeldoutError, match="differ"):
        build_heldout(heldout_cfg(), tmp_path / "x", tmp_path / "x")
    cfg = heldout_cfg()
    del cfg["domains"]["web"]["source"]
    with pytest.raises(HeldoutError, match="no source"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")


def test_build_heldout_keeps_the_old_set_when_writing_fails(tmp_path):
    pub, priv = tmp_path / "pub", tmp_path / "priv"
    build_heldout(heldout_cfg(), pub, priv, created="old")
    (tmp_path / "blocked").write_text("a file, not a directory")
    with pytest.raises(OSError):
        build_heldout(heldout_cfg(), pub, tmp_path / "blocked" / "priv", created="new")
    assert json.loads((pub / "manifest.json").read_text())["created"] == "old"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # no temp dirs left


def test_heldout_texts_requires_every_domain_and_one_build(tmp_path):
    pub, priv = tmp_path / "pub", tmp_path / "priv"
    build_heldout(heldout_cfg(), pub, priv, created="one")
    with pytest.raises(HeldoutError, match="web"):
        heldout_texts([pub])
    texts, rec = heldout_texts([pub, priv])
    assert texts and set(rec) == {str(pub), str(priv)}
    build_heldout(heldout_cfg(), tmp_path / "pub2", tmp_path / "priv2", created="two")
    with pytest.raises(HeldoutError, match="different builds"):
        heldout_texts([pub, tmp_path / "priv2"])


def test_romanian_only_sample_fails_when_empty(tmp_path):
    f = write_jsonl(tmp_path / "c.jsonl", [{"text": "Мой дядя самых честных правил"}])
    parts = prepare_parts([f], None, workdir=tmp_path / "w")
    with pytest.raises(SampleError):
        list(sample_texts(parts, 1.0, common_budget(parts, [1.0], 10**9)))


# --- held-out selection by regex on a field (tasks T030) -------------------------

LEGISLATION = r"^(Constituția |Legea nr\.|Tratatul )"


def wikisource_like(tmp_path):
    return write_jsonl(tmp_path / "ws.jsonl", [
        {"id": "c", "title": "Constituția României (2003)", "text": "Art. 1. România este stat național."},
        {"id": "l", "title": "Legea nr.59 din 1974", "text": "Art. 1. Sistematizarea teritoriului."},
        {"id": "t", "title": "Tratatul privind Uniunea Europeană/Titlul II", "text": "Articolul 2. Uniunea."},
        {"id": "g", "title": "Legenda ciocârliei", "text": "A fost odată o fată de împărat."},
        {"id": "p", "title": "Tratat la psihiatrie", "text": "Un tratat, nu o lege."},
        {"id": "n", "text": "O pagină fără titlu."},
    ])


def selected_ids(cfg, tmp_path, domain, public=True):
    build_heldout(cfg, tmp_path / "p", tmp_path / "q")
    path = tmp_path / ("p" if public else "q") / f"{domain}.jsonl"
    return sorted(json.loads(x)["id"] for x in path.read_text().splitlines())


def test_match_selects_by_title_regex(tmp_path):
    f = wikisource_like(tmp_path)
    cfg = {"fraction": 1.0, "min_chars": 0, "domains": {
        "legal": {"source": "s", "licence": "l", "files": [f], "match": {"title": LEGISLATION}, "commit": True}}}
    # search, anchored by ^: "Legenda" and "Tratat la" do not match; a page without a title never does
    assert selected_ids(cfg, tmp_path, "legal") == ["c", "l", "t"]


def test_match_uses_search_and_metadata_before_title(tmp_path):
    f = write_jsonl(tmp_path / "m.jsonl", [
        {"id": "a", "title": "Despre Legea nr. 8", "text": "un text"},
        {"id": "b", "title": "Altceva", "text": "alt text", "metadata": {"title": "Legea nr. 8"}},
    ])
    out, _ = select_heldout(iter_docs([f]), "x", 1.0, 100, match={"title": r"Legea nr\."})
    assert sorted(d.id for d in out) == ["a", "b"]  # re.search: anywhere in the value; metadata wins
    out, _ = select_heldout(iter_docs([f]), "x", 1.0, 100, match={"missing": "."})
    assert out == []  # a missing field never matches


def test_exclude_match_drops_and_domains_are_disjoint(tmp_path):
    f = wikisource_like(tmp_path)
    dom = {"source": "s", "licence": "l", "files": [f], "commit": True}
    cfg = {"fraction": 1.0, "min_chars": 0, "domains": {
        "legal": {**dom, "match": {"title": LEGISLATION}},
        "books": {**dom, "exclude_match": {"title": LEGISLATION}},
    }}
    legal = selected_ids(cfg, tmp_path, "legal")
    books = sorted(json.loads(x)["id"] for x in (tmp_path / "p/books.jsonl").read_text().splitlines())
    summary = json.loads((tmp_path / "p/manifest.json").read_text())["domains"]
    assert books == ["g", "n", "p"]  # a page without a title is kept by exclude_match
    assert not set(legal) & set(books) and len(legal) + len(books) == 6
    assert summary["legal"]["match"] == {"title": LEGISLATION} and summary["legal"]["exclude_match"] is None
    assert summary["books"]["exclude_match"] == {"title": LEGISLATION} and summary["books"]["match"] is None


@pytest.mark.parametrize("key,value", [("match", {"title": "(unclosed"}), ("exclude_match", {"title": "[a-"}),
                                       ("match", {"title": 3}), ("match", "^Legea")])
def test_bad_match_is_a_config_error_before_reading(tmp_path, key, value):
    cfg = heldout_cfg()
    cfg["domains"]["wiki"][key] = value
    cfg["domains"]["web"]["files"] = [str(tmp_path / "nothing*.jsonl")]  # not reached: checked first
    with pytest.raises(HeldoutError, match=f"'wiki'.*{key}"):
        build_heldout(cfg, tmp_path / "p", tmp_path / "q")
    assert not (tmp_path / "p").exists()


def test_bad_regex_prints_error(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("heldout_cli", Path(__file__).parents[1] / "tokenizer/heldout.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cfg = heldout_cfg()
    cfg["domains"]["books"]["match"] = {"title": "(unclosed"}
    (tmp_path / "c.yaml").write_text(json.dumps(cfg))  # JSON is YAML
    with pytest.raises(SystemExit) as e:
        cli.main([str(tmp_path / "c.yaml"), "--out-public", str(tmp_path / "p"), "--out-private", str(tmp_path / "q")])
    assert str(e.value).startswith("error: held-out domain 'books': match.title is not a valid regular expression")
