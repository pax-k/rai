"""End to end on fixtures: held-out set, candidates, gate report (specs/001-tokenizer-candidates)."""

import importlib.util
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, pre_tokenizers, trainers

from rai.text import normalize
from rai.tokenization import N_SPECIAL, build_tokenizer, encode_raw, special_tokens
from rai.tokenizer_gate import count, gate_report, reduction, render_markdown

ROOT = Path(__file__).parent.parent
FIX = Path(__file__).parent / "fixtures" / "tokenizer"


def script(name):
    spec = importlib.util.spec_from_file_location(f"tok_{name}", ROOT / "tokenizer" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lines(name):
    return [json.loads(x) for x in (FIX / name).read_text().splitlines()]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """Many short documents, a Romanian/other pool that is not 50/50, and a built held-out set."""
    d = tmp_path_factory.mktemp("corpus")
    sentences = [s.strip() + "." for r in lines("ro.jsonl") for s in r["text"].split(".") if len(s.split()) > 3]
    other = [s.strip() + "." for r in lines("other.jsonl") for s in r["text"].split(".") if len(s.split()) > 3]
    with open(d / "ro.jsonl", "w") as f:
        f.writelines(json.dumps({"id": f"r{i}", "text": f"{sentences[i % len(sentences)]} Nr. {i}."}, ensure_ascii=False) + "\n" for i in range(900))
    with open(d / "other.jsonl", "w") as f:
        f.writelines(json.dumps({"id": f"e{i}", "text": f"{other[i % len(other)]} No. {i}."}) + "\n" for i in range(400))
    (d / "wiki_src.jsonl").write_text(json.dumps({"id": "w", "text": sentences[0] + " Nr. 0."}, ensure_ascii=False) + "\n")
    cfg = d / "heldout.yaml"
    cfg.write_text(json.dumps({"fraction": 1.0, "min_chars": 0, "domains": {
        "wiki": {"source": "fixture", "licence": "CC BY-SA 4.0", "files": [str(d / "wiki_src.jsonl")], "commit": True}}}))
    script("heldout").main([str(cfg), "--out-public", str(d / "heldout"), "--out-private", str(d / "heldout_priv")])
    return d


TRAIN_ARGS = ["--vocab-size", "600", "--min-frequency", "1", "--max-chars", "1e9", "--quiet"]


@pytest.fixture(scope="module")
def trained(corpus, tmp_path_factory):
    out = tmp_path_factory.mktemp("tok")
    argv = ["--ro", str(corpus / "ro.jsonl"), "--other", str(corpus / "other.jsonl"), "--ro-share", "0.475", "0.7",
            "--heldout", str(corpus / "heldout"), *TRAIN_ARGS]
    train = script("train")
    train.main(argv + ["--out", str(out / "a")])
    train.main(argv + ["--out", str(out / "b")])
    return out


def test_heldout_cli_writes_manifest(corpus):
    m = json.loads((corpus / "heldout/manifest.json").read_text())
    assert m["domains"]["wiki"]["docs"] == 1
    assert m["run"]["config"]["sha256"] and m["run"]["git"]["commit"]  # spec 002


def test_train_writes_one_candidate_per_size_and_share(trained):
    assert sorted(p.name for p in (trained / "a").iterdir()) == ["bpe-0k-ro48", "bpe-0k-ro70"]


def test_candidates_are_reproducible(trained):
    for name in ("bpe-0k-ro48", "bpe-0k-ro70"):
        a = Tokenizer.from_file(str(trained / "a" / name / "tokenizer.json")).get_vocab()
        b = Tokenizer.from_file(str(trained / "b" / name / "tokenizer.json")).get_vocab()
        assert a == b


def test_candidate_manifest(trained):
    m48 = json.loads((trained / "a/bpe-0k-ro48/manifest.json").read_text())
    m = json.loads((trained / "a/bpe-0k-ro70/manifest.json").read_text())
    assert m["ro_share"] == 0.7 and m["special_tokens"] == 128 and m["seed"] is None
    assert m["budget_chars"] == m48["budget_chars"] < 1e9  # one budget, lowered so both shares fit
    assert abs(m["chars"]["ro"] / (m["chars"]["ro"] + m["chars"]["other"]) - 0.7) <= 0.01
    assert m["filter"]["ro"]["dropped_docs"].get("heldout", 0) > 0
    assert set(m["filter"]["settings"]) == {"max_non_latin", "min_lid_score", "min_stop_share", "min_words_for_stop"}
    assert sum(m["chars_by_source"].values()) == m["chars"]["ro"] + m["chars"]["other"]
    (_, held), = m["heldout"]["dirs"].items()
    assert held["manifest_sha256"] and held["files"]
    assert m["commit"] and all(v["sha256"] and v["licence"] for part in m["sources"].values() for v in part.values())
    tok = Tokenizer.from_file(str(trained / "a/bpe-0k-ro70/tokenizer.json"))
    assert [tok.token_to_id(t) for t in special_tokens()] == list(range(128))
    assert (trained / "a/bpe-0k-ro70/tokenizer_config.json").exists()
    run = m["run"]  # spec 002: shared run record next to the existing fields
    assert run["schema"] == 1 and "--vocab-size" in run["argv"] and run["environment"]["packages"]["tokenizers"]


@pytest.mark.parametrize("extra,message", [
    (["--ro-share", "0.5"], "needs --other"),
    (["--other", "{other}", "--vocab-size", "64000", "64500"], "share a directory"),
    (["--other", "{nothing}"], "no files match"),
])
def test_train_argument_errors(corpus, tmp_path, extra, message):
    fill = {"other": str(corpus / "other.jsonl"), "nothing": str(tmp_path / "none*.jsonl")}
    extra = [x.format(**fill) for x in extra]
    with pytest.raises(SystemExit, match=message):
        script("train").main(["--ro", str(corpus / "ro.jsonl"), "--no-heldout", *extra, "--quiet", "--out", str(tmp_path)])


@pytest.mark.parametrize("held", [[], ["--no-heldout", "--heldout", "{held}"]])
def test_train_requires_exactly_one_of_heldout_or_no_heldout(corpus, tmp_path, held):
    held = [x.format(held=str(corpus / "heldout")) for x in held]
    with pytest.raises(SystemExit, match="--heldout"):
        script("train").main(["--ro", str(corpus / "ro.jsonl"), *held, "--quiet", "--out", str(tmp_path)])


def test_train_romanian_only(corpus, tmp_path):
    script("train").main(["--ro", str(corpus / "ro.jsonl"), "--no-heldout", *TRAIN_ARGS, "--out", str(tmp_path)])
    m = json.loads((tmp_path / "bpe-0k-ro100/manifest.json").read_text())
    assert m["ro_share"] == 1.0 and m["heldout"] == {"disabled": True}


def test_check_special_ids_rejects_wrong_order():
    tok = build_tokenizer()
    tr = trainers.BpeTrainer(vocab_size=300, special_tokens=list(reversed(special_tokens())),
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(["ana are mere"], trainer=tr)
    with pytest.raises(SystemExit, match="expected"):
        script("train").check_special_ids(tok)


# --- gate report -----------------------------------------------------------------


def weak_tokenizer():
    """A byte-level tokenizer with no merges: many more tokens than any trained candidate."""
    t = build_tokenizer()
    t.train_from_iterator([], trainers.BpeTrainer(vocab_size=1, special_tokens=special_tokens(),
                                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                  show_progress=False))
    return t


def fixture_domains(with_legal=True):
    files = [("wiki", "wiki.jsonl"), ("books", "books.jsonl"), ("web", "ro.jsonl")]
    if with_legal:
        files.append(("legal", "wiki.jsonl"))
    return {d: [normalize(r["text"]) for r in lines(f)] for d, f in files}


def test_reduction_interval_contains_point():
    r = reduction([8, 9, 7, 10], [10, 12, 9, 13], resamples=200)
    assert r["lo"] <= r["reduction"] <= r["hi"]
    assert r["reduction"] == pytest.approx(1 - 34 / 44)


def test_gate_report_pass_and_fail(trained):
    good = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    rep = gate_report({"cand": good}, {"weak": weak_tokenizer()}, {}, fixture_domains(), resamples=100)
    cand = rep["tokenizers"]["cand"]
    assert cand["pass"], cand["fail_reasons"]
    assert cand["vs"]["weak"]["curated"]["reduction"] >= 0.20
    assert cand["domains"]["curated"]["docs"] == 2 + 1 + 2

    same = gate_report({"cand": good}, {"same": good}, {}, fixture_domains(), resamples=100)
    assert not same["tokenizers"]["cand"]["pass"]  # 0% reduction
    md = render_markdown(same)
    assert "web (not gated)" in md and "**fail**" in md and "round-trip failures" in md


def test_gate_report_fails_without_baselines_or_full_curated_set(trained):
    good = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    none = gate_report({"c": good}, {}, {}, fixture_domains(), resamples=10)["tokenizers"]["c"]
    assert not none["pass"] and "no baselines given" in none["fail_reasons"]
    part = gate_report({"c": good}, {"w": weak_tokenizer()}, {}, fixture_domains(with_legal=False), resamples=10)
    assert any("missing legal" in r for r in part["tokenizers"]["c"]["fail_reasons"])


def test_gate_counts_literal_special_tokens_as_text(trained):
    tok = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    s = "Eticheta <think> apare în text."
    assert count(tok, [s]).tokens == [len(encode_raw(tok, s))]
    assert len(encode_raw(tok, s)) != len(tok.encode(s, add_special_tokens=False).ids)
    assert min(encode_raw(tok, s)) >= N_SPECIAL


def test_chars_per_token_cli_embeds_manifests(trained, tmp_path):
    cand = str(trained / "a/bpe-0k-ro48")
    script("chars_per_token").main([
        "--domain", f"wiki={FIX / 'wiki.jsonl'}", f"books={FIX / 'books.jsonl'}", f"legal={FIX / 'wiki.jsonl'}",
        f"web={FIX / 'ro.jsonl'}", "--tokenizer", str(trained / "a/bpe-0k-ro*"),
        "--baseline", str(trained / "b/bpe-0k-ro70"), "--resamples", "50",
        "--json", str(tmp_path / "g.json"), "--markdown", str(tmp_path / "g.md")])
    rep = json.loads((tmp_path / "g.json").read_text())
    assert rep["tokenizers"][cand]["role"] == "candidate"
    assert set(rep["manifests"]["candidates"]) == {cand, str(trained / "a/bpe-0k-ro70")}
    assert rep["tokenizers"][str(trained / "b/bpe-0k-ro70")]["role"] == "baseline"
    assert rep["manifests"]["candidates"][cand]["tokenizer_sha256"]
    assert rep["commit"] and rep["inputs"]["files"]["wiki"]
    assert rep["run"]["argv"][1:3] == ["--domain", f"wiki={FIX / 'wiki.jsonl'}"]  # spec 002
    assert rep["not_for_gate"] == ["baselines differ from Llama 3, Gemma 3 and EuroLLM-9B"]
    md = (tmp_path / "g.md").read_text()
    assert md.startswith("# Tokenizer gate report") and "Not for the gate" in md


def test_chars_per_token_exits_2_on_missing_baseline(trained, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        script("chars_per_token").main(["--domain", f"wiki={FIX / 'wiki.jsonl'}",
                                        "--tokenizer", str(trained / "a/bpe-0k-ro48"),
                                        "--baseline", str(tmp_path / "no-such-tokenizer")])
    assert e.value.code == 2
    assert "hf auth login" in capsys.readouterr().err


def test_chars_per_token_rejects_candidates_without_manifest_and_empty_domains(trained, tmp_path):
    old = tmp_path / "bpe-64k"
    old.mkdir()
    (old / "tokenizer.json").write_text((trained / "a/bpe-0k-ro48/tokenizer.json").read_text())
    with pytest.raises(SystemExit, match="no manifest.json"):
        script("chars_per_token").main(["--domain", f"wiki={FIX / 'wiki.jsonl'}", "--tokenizer", str(old)])
    empty = tmp_path / "empty.jsonl"
    empty.write_text(json.dumps({"text": ""}) + "\n")
    with pytest.raises(SystemExit, match="no documents"):
        script("chars_per_token").main(["--domain", f"wiki={empty}", "--tokenizer", str(trained / "a/bpe-0k-ro48")])


# --- review findings (tasks.md Phase 8, second round) ---------------------------


class LossyDecode:
    """A trained tokenizer whose decode drops ș: a round-trip and diacritic failure on any domain."""

    def __init__(self, tok):
        self._tok = tok

    @property
    def encode_special_tokens(self):
        return self._tok.encode_special_tokens

    @encode_special_tokens.setter
    def encode_special_tokens(self, v):
        self._tok.encode_special_tokens = v

    def encode(self, *a, **k):
        return self._tok.encode(*a, **k)

    def decode(self, *a, **k):
        return self._tok.decode(*a, **k).replace("ș", "s")


def test_gate_fails_on_roundtrip_and_diacritic_loss_on_any_domain(trained):
    good = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    domains = fixture_domains()
    assert any("ș" in t for t in domains["web"])
    rep = gate_report({"c": LossyDecode(good)}, {"w": weak_tokenizer()}, {}, domains, resamples=10)
    reasons = rep["tokenizers"]["c"]["fail_reasons"]
    assert not rep["tokenizers"]["c"]["pass"]
    assert any(r.endswith("round-trip failures on web") for r in reasons)
    assert "diacritics not kept on web" in reasons
    assert not any("on curated" in r for r in reasons)  # the pool is not counted twice


def test_gate_rejects_a_name_in_two_roles_and_a_curated_domain(trained):
    good = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    with pytest.raises(ValueError, match="two roles"):
        gate_report({"x": good}, {"x": good}, {}, fixture_domains(), resamples=10)
    with pytest.raises(ValueError, match="curated"):
        gate_report({"x": good}, {"w": weak_tokenizer()}, {}, {"curated": ["a"]}, resamples=10)


def test_render_markdown_without_candidates():
    md = render_markdown({"gate": 0.2, "curated_domains": [], "tokenizers": {}})
    assert "No candidates scored." in md


def test_chars_per_token_cli_errors(trained, tmp_path):
    cpt = script("chars_per_token")
    cand = str(trained / "a/bpe-0k-ro48")
    wiki = f"wiki={FIX / 'wiki.jsonl'}"
    with pytest.raises(SystemExit, match="no files match"):  # one good and one missing pattern
        cpt.main(["--domain", wiki, f"wiki={FIX / 'wkii.jsonl'}", "--tokenizer", cand])
    with pytest.raises(SystemExit, match="no files match"):
        cpt.main(["--domain", wiki, "--tokenizer", cand, str(trained / "a/bpe-0k-r070")])
    with pytest.raises(SystemExit, match="curated"):
        cpt.main(["--domain", f"curated={FIX / 'wiki.jsonl'}", "--tokenizer", cand])
    with pytest.raises(SystemExit, match="two roles"):
        cpt.main(["--domain", wiki, "--tokenizer", cand, "--baseline", cand])
    half = tmp_path / "bpe-1k-ro48"
    half.mkdir()
    (half / "manifest.json").write_text("{}")
    with pytest.raises(SystemExit, match="no tokenizer.json"):
        cpt.main(["--domain", wiki, "--tokenizer", str(half)])


def test_train_rejects_empty_samples_and_bad_budgets(corpus, tmp_path):
    train = script("train")
    en = tmp_path / "en.jsonl"
    en.write_text("".join(json.dumps({"text": "plain English text here " * 10, "metadata": {"language": "eng",
                                      "language_score": 0.99}}) + "\n" for _ in range(5)))
    with pytest.raises(SystemExit, match="empty|budget"):
        train.main(["--ro", str(en), "--no-heldout", "--quiet", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="--max-chars must be positive"):
        train.main(["--ro", str(corpus / "ro.jsonl"), "--no-heldout", "--max-chars", "0", "--quiet",
                    "--out", str(tmp_path / "o")])
    assert not list((tmp_path / "o").glob("bpe-*"))


def test_train_leaves_no_cache_and_needs_every_heldout_dir(corpus, tmp_path):
    # the corpus fixture's held-out set has wiki public; build one with a private domain too
    cfg = tmp_path / "h.yaml"
    cfg.write_text(json.dumps({"fraction": 1.0, "min_chars": 0, "domains": {
        "wiki": {"source": "s", "licence": "l", "files": [str(corpus / "wiki_src.jsonl")], "commit": True},
        "web": {"source": "s", "licence": "l", "files": [str(FIX / "books.jsonl")], "commit": False}}}))
    script("heldout").main([str(cfg), "--out-public", str(tmp_path / "pub"), "--out-private", str(tmp_path / "priv")])
    train = script("train")
    base = ["--ro", str(corpus / "ro.jsonl"), *TRAIN_ARGS, "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit, match="web"):
        train.main(base + ["--heldout", str(tmp_path / "pub")])
    train.main(base + ["--heldout", str(tmp_path / "pub"), str(tmp_path / "priv")])
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["bpe-0k-ro100"]  # no cache left behind


def test_heldout_cli_reports_config_errors(tmp_path):
    with pytest.raises(SystemExit, match="error"):
        script("heldout").main([str(tmp_path / "missing.yaml")])
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps({"domains": {"w": {"licence": "l", "files": ["x"]}}}))
    with pytest.raises(SystemExit, match="no source"):
        script("heldout").main([str(cfg), "--out-public", str(tmp_path / "p"), "--out-private", str(tmp_path / "q")])


def test_chars_per_token_named_baseline_from_a_copy(trained, tmp_path):
    copy = str(trained / "b/bpe-0k-ro70")
    script("chars_per_token").main([
        "--domain", f"wiki={FIX / 'wiki.jsonl'}", "--tokenizer", str(trained / "a/bpe-0k-ro48"),
        "--baseline", f"meta-llama/Meta-Llama-3-8B={copy}", "--resamples", "10", "--json", str(tmp_path / "g.json")])
    rep = json.loads((tmp_path / "g.json").read_text())
    assert rep["tokenizers"]["meta-llama/Meta-Llama-3-8B"]["role"] == "baseline"
    src = rep["baseline_sources"]["meta-llama/Meta-Llama-3-8B"]
    assert src["source"] == copy and len(src["tokenizer_sha256"]) == 64
    assert rep["baseline_sources"]["meta-llama/Meta-Llama-3-8B"]["verified_copy_of"]["identical"] is False
    assert any("not verified identical" in r and copy in r for r in rep["not_for_gate"])


def test_verify_copy_compares_published_hashes(monkeypatch):
    import types

    import huggingface_hub

    repos = {
        "off": {"tokenizer.json": "a", "tokenizer_config.json": "b"},
        "same": {"tokenizer.json": "a", "tokenizer_config.json": "b", "README.md": "z"},
        "changed": {"tokenizer.json": "a", "tokenizer_config.json": "c"},
    }

    def fake_info(repo, files_metadata=False):
        sib = [types.SimpleNamespace(rfilename=f, lfs=None, blob_id=h) for f, h in repos[repo].items()]
        return types.SimpleNamespace(sha=f"rev-{repo}", siblings=sib)

    monkeypatch.setattr(huggingface_hub, "model_info", fake_info)
    verify = script("chars_per_token").verify_copy
    assert verify("off", "same")["identical"] is True
    assert verify("off", "changed")["identical"] is False
    assert verify("off", "missing")["identical"] is False  # cannot check: not verified


def test_collapse_whitespace_keeps_newlines_and_single_spaces():
    from rai.tokenizer_gate import collapse_whitespace

    assert collapse_whitespace("a  b\t\tc\u00a0\u00a0 d\n\ne f") == "a b c d\n\ne f"
    assert collapse_whitespace("Bacău    12\n  Iași") == "Bacău 12\n Iași"


def test_whitespace_collapsed_check_is_reported_not_gated(trained):
    good = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    domains = fixture_domains()
    domains["legal"] = [t.replace(" ", "      ") for t in domains["legal"]]
    rep = gate_report({"cand": good}, {"same": good}, {"ref": weak_tokenizer()}, domains, resamples=20)
    wc = rep["whitespace_collapsed"]
    assert wc["domains"] == ["wiki", "legal", "books", "curated"]
    assert wc["runs"]["legal"]["runs"] > 0 and wc["runs"]["wiki"]["chars_removed"] == 0
    assert wc["tokenizers"]["cand"]["chars_per_token"]["legal"] != rep["tokenizers"]["cand"]["domains"]["legal"]["chars_per_token"]
    assert set(wc["tokenizers"]["cand"]["vs"]) == {"same", "ref"}
    assert wc["tokenizers"]["cand"]["vs"]["same"]["curated"]["reduction"] == pytest.approx(0)
    assert "vs" not in wc["tokenizers"]["ref"]
    assert rep["tokenizers"]["cand"]["fail_reasons"] == ["curated reduction vs same is 0.00%, below 20%"]
    md = render_markdown(rep)
    assert "## Whitespace-collapsed check (reported, not gated)" in md and "vs ref (reference)" in md


def test_whitespace_collapsed_check_without_curated_domains(trained):
    good = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    rep = gate_report({"c": good}, {"w": weak_tokenizer()}, {}, {"web": ["un  text"]}, resamples=5)
    assert rep["whitespace_collapsed"]["domains"] == []
    assert "Whitespace-collapsed" not in render_markdown(rep)
