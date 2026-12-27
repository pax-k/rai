"""End to end on fixtures: train candidates, then the gate report (specs/001-tokenizer-candidates)."""

import importlib.util
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from rai.tokenization import special_tokens
from rai.tokenizer_gate import gate_report, reduction, render_markdown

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
    """Many short documents, so character budgets are met closely."""
    d = tmp_path_factory.mktemp("corpus")
    sentences = [s.strip() + "." for r in lines("ro.jsonl") for s in r["text"].split(".") if len(s.split()) > 3]
    other = [s.strip() + "." for r in lines("other.jsonl") for s in r["text"].split(".") if len(s.split()) > 3]
    with open(d / "ro.jsonl", "w") as f:
        f.writelines(json.dumps({"id": f"r{i}", "text": f"{sentences[i % len(sentences)]} Nr. {i}."}, ensure_ascii=False) + "\n" for i in range(600))
    with open(d / "other.jsonl", "w") as f:
        f.writelines(json.dumps({"id": f"e{i}", "text": f"{other[i % len(other)]} No. {i}."}) + "\n" for i in range(600))
    held = d / "heldout"
    held.mkdir()
    (held / "wiki.jsonl").write_text(json.dumps({"id": "w", "text": sentences[0]}, ensure_ascii=False) + "\n")
    return d


@pytest.fixture(scope="module")
def trained(corpus, tmp_path_factory):
    out = tmp_path_factory.mktemp("tok")
    train = script("train")
    argv = ["--ro", str(corpus / "ro.jsonl"), "--other", str(corpus / "other.jsonl"),
            "--ro-share", "0.475", "0.7", "--vocab-size", "600", "--max-chars", "20000",
            "--min-frequency", "1", "--heldout", str(corpus / "heldout"), "--quiet"]
    train.main(argv + ["--out", str(out / "a")])
    train.main(argv + ["--out", str(out / "b")])
    return out


def test_train_writes_one_candidate_per_size_and_share(trained):
    assert sorted(p.name for p in (trained / "a").iterdir()) == ["bpe-0k-ro48", "bpe-0k-ro70"]


def test_candidates_are_reproducible(trained):
    for name in ("bpe-0k-ro48", "bpe-0k-ro70"):
        a = Tokenizer.from_file(str(trained / "a" / name / "tokenizer.json")).get_vocab()
        b = Tokenizer.from_file(str(trained / "b" / name / "tokenizer.json")).get_vocab()
        assert a == b


def test_candidate_manifest(trained):
    m = json.loads((trained / "a/bpe-0k-ro70/manifest.json").read_text())
    assert m["ro_share"] == 0.7 and m["special_tokens"] == 128 and m["seed"] is None
    assert abs(m["chars"]["ro"] / (m["chars"]["ro"] + m["chars"]["other"]) - 0.7) <= 0.01
    assert m["heldout"]["dropped"] > 0  # the held-out sentence appears in the Romanian corpus
    assert set(m["filter"]["counts"]) <= {"kept", "non_latin", "lid", "stop_words"}
    assert m["commit"] and m["sources"]["ro"] and m["sources"]["other"]
    tok = Tokenizer.from_file(str(trained / "a/bpe-0k-ro70/tokenizer.json"))
    assert [tok.token_to_id(t) for t in special_tokens()] == list(range(128))
    assert (trained / "a/bpe-0k-ro70/chat_template.jinja").exists() or (
        trained / "a/bpe-0k-ro70/tokenizer_config.json").exists()


def test_train_stops_when_share_cannot_be_met(corpus, tmp_path):
    with pytest.raises(SystemExit, match="Romanian by characters"):
        script("train").main(["--ro", str(corpus / "ro.jsonl"), "--other", str(FIX / "other.jsonl"),
                              "--ro-share", "0.5", "--vocab-size", "400", "--max-chars", "20000",
                              "--quiet", "--out", str(tmp_path)])


# --- gate report -----------------------------------------------------------------


def test_reduction_interval_contains_point():
    r = reduction([8, 9, 7, 10], [10, 12, 9, 13], resamples=200)
    assert r["lo"] <= r["reduction"] <= r["hi"]
    assert r["reduction"] == pytest.approx(1 - 34 / 44)


def test_gate_report_pass_and_fail(trained):
    good = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    # A byte-level tokenizer with no merges: many more tokens, so the candidate clears 20% against it.
    from tokenizers import pre_tokenizers, trainers

    from rai.tokenization import build_tokenizer

    weak = build_tokenizer()
    weak.train_from_iterator([], trainers.BpeTrainer(vocab_size=1, special_tokens=special_tokens(),
                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                    show_progress=False))
    from rai.text import normalize

    # Texts reach gate_report normalised, as chars_per_token.py does.
    domains = {d: [normalize(r["text"]) for r in lines(f)]
               for d, f in (("wiki", "wiki.jsonl"), ("books", "books.jsonl"), ("web", "ro.jsonl"))}
    rep = gate_report({"cand": good}, {"weak": weak}, {}, domains, resamples=100)
    cand = rep["tokenizers"]["cand"]
    assert cand["pass"], cand["fail_reasons"]
    assert cand["vs"]["weak"]["curated"]["reduction"] >= 0.20
    assert cand["domains"]["web"]["roundtrip_failures"] == 0
    assert cand["domains"]["curated"]["docs"] == 3

    # Against itself the reduction is 0, below the gate.
    rep2 = gate_report({"cand": good}, {"same": good}, {}, domains, resamples=100)
    assert not rep2["tokenizers"]["cand"]["pass"]
    md = render_markdown(rep2)
    assert "web (not gated)" in md and "**fail**" in md


def test_gate_report_encodes_literal_special_tokens_as_text(trained):
    tok = Tokenizer.from_file(str(trained / "a/bpe-0k-ro48/tokenizer.json"))
    rep = gate_report({"c": tok}, {}, {}, {"wiki": ["Eticheta <think> apare în text."]}, resamples=10)
    assert rep["tokenizers"]["c"]["domains"]["wiki"]["roundtrip_failures"] == 0


def test_chars_per_token_cli(trained, tmp_path, capsys):
    cpt = script("chars_per_token")
    cand = str(trained / "a/bpe-0k-ro48")
    cpt.main(["--domain", f"wiki={FIX / 'wiki.jsonl'}", f"books={FIX / 'books.jsonl'}", f"web={FIX / 'ro.jsonl'}",
              "--tokenizer", cand, "--baseline", str(trained / "a/bpe-0k-ro70"), "--resamples", "50",
              "--json", str(tmp_path / "g.json"), "--markdown", str(tmp_path / "g.md")])
    rep = json.loads((tmp_path / "g.json").read_text())
    assert rep["tokenizers"][cand]["role"] == "candidate"
    assert (tmp_path / "g.md").read_text().startswith("# Tokenizer gate report")


def test_chars_per_token_exits_2_on_missing_baseline(trained, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        script("chars_per_token").main(["--domain", f"wiki={FIX / 'wiki.jsonl'}",
                                        "--tokenizer", str(trained / "a/bpe-0k-ro48"),
                                        "--baseline", str(tmp_path / "no-such-tokenizer")])
    assert e.value.code == 2
    assert "hf auth login" in capsys.readouterr().err
