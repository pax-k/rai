import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast

from rai.bpb import (
    DECISION_DOMAINS,
    REPORTED_DOMAINS,
    bpb_diff,
    collapse_whitespace,
    doc_bits,
    holm_bonferroni,
    kish_n_eff,
    pair_seed,
    score_domains,
)
from rai.tokenization import BOS, EOS, PAD, build_tokenizer, encode_raw, special_tokens
from rai.tokenizer_gate import collapse_whitespace as gate_collapse_whitespace

spec_bpb = importlib.util.spec_from_file_location("eval_bpb", Path("eval/bpb.py"))
eval_bpb = importlib.util.module_from_spec(spec_bpb)
spec_bpb.loader.exec_module(eval_bpb)

spec_cmp = importlib.util.spec_from_file_location("eval_compare_bpb", Path("eval/compare_bpb.py"))
compare_bpb = importlib.util.module_from_spec(spec_cmp)
spec_cmp.loader.exec_module(compare_bpb)


class FixedLogitsModel:
    """Fake causal LM returning fixed per-token logits independent of position or context."""

    def __init__(self, vocab_size: int = 32, seed: int = 7):
        g = torch.Generator().manual_seed(seed)
        self._table = torch.randn(vocab_size, vocab_size, generator=g)
        self.seen_chunks: list[list[int]] = []

    def __call__(self, input_ids: torch.Tensor):
        self.seen_chunks.append(input_ids[0].tolist())
        # Output logits at position t depend only on input_ids[b, t], so strided windowing
        # must match direct full-sequence cross-entropy identically.
        return SimpleNamespace(logits=self._table[input_ids])


class UniformLogitsModel:
    """Fake causal LM with uniform logits over vocab (each predicted token costs log2(V) bits)."""

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def __call__(self, input_ids: torch.Tensor):
        b, seq_len = input_ids.shape
        return torch.zeros((b, seq_len, self.vocab_size), dtype=torch.float32)


def _train_tiny_tokenizer():
    tok = build_tokenizer()
    texts = [
        "România are munți, râuri și orașe vechi. București este capitala.",
        "Legea nr. 123/2024 privind transparența și <think> text obișnuit.",
        "Python code and mathematics: 2 + 2 = 4, def f(x): return x * x.",
    ]
    trainer = BpeTrainer(vocab_size=600, special_tokens=special_tokens(), min_frequency=1)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


# --- doc_bits property & edge-case tests (INV-002) --------------------------


@settings(max_examples=60, deadline=None)
@given(ids=st.lists(st.integers(min_value=0, max_value=31), min_size=1, max_size=40))
def test_doc_bits_strided_equals_full_sequence_no_eos_prefix(ids):
    """INV-002: strided windowing (window=8, stride=4) scores every token in ids[1:] once with no EOS prefix."""
    model = FixedLogitsModel(vocab_size=32, seed=11)
    got = doc_bits(model, ids, window=8, stride=4)

    if len(ids) < 2:
        assert got == 0.0
        assert model.seen_chunks == []
        return

    # First chunk must begin directly with ids[0], never a prepended EOS.
    assert model.seen_chunks[0][0] == ids[0]
    assert model.seen_chunks[0] == ids[: min(len(ids), 8)]

    full_ids = torch.tensor([ids], dtype=torch.long)
    full_logits = model._table[full_ids][0, :-1, :].float()
    expected = float(F.cross_entropy(full_logits, full_ids[0, 1:], reduction="sum").item()) / math.log(2.0)
    assert got == pytest.approx(expected, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("window,stride", [(8, 1), (8, 4), (8, 7), (2, 1)])
def test_doc_bits_valid_window_stride_extremes(window, stride):
    ids = list(range(25))
    model = FixedLogitsModel(vocab_size=32, seed=3)
    got = doc_bits(model, ids, window=window, stride=stride)
    full_ids = torch.tensor([ids], dtype=torch.long)
    expected = float(
        F.cross_entropy(model._table[full_ids][0, :-1, :].float(), full_ids[0, 1:], reduction="sum").item()
    ) / math.log(2.0)
    assert got == pytest.approx(expected, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("window,stride", [(1, 1), (8, 0), (8, -1), (8, 8), (8, 12)])
def test_doc_bits_invalid_window_or_stride_raises(window, stride):
    with pytest.raises(ValueError):
        doc_bits(UniformLogitsModel(16), [1, 2, 3], window=window, stride=stride)


# --- BPB tokenization invariance (INV-003) & tokenizer compatibility --------


@settings(max_examples=40, deadline=None)
@given(text=st.text(alphabet="abcăâîșț0123 \n", min_size=4, max_size=80))
def test_bpb_invariant_to_tokenization_given_equal_total_bits(text):
    """INV-003: BPB depends only on total bits and UTF-8 bytes, not on how a tokenizer splits text."""
    # Tokenizer A splits into k tokens (k >= 2); Tokenizer B splits into 2*k - 1 tokens (twice as many
    # predicted transitions). With uniform logits over V_A = 16 (4 bits/step) vs V_B = 4 (2 bits/step),
    # total bits = (k - 1) * 4 == (2*(k - 1)) * 2 for every text!
    raw = text.encode("utf-8")
    k = max(2, len(raw))

    def enc_a(_t: str) -> list[int]:
        return [i % 16 for i in range(k)]

    def enc_b(_t: str) -> list[int]:
        return [i % 4 for i in range(2 * k - 1)]

    res_a = score_domains(UniformLogitsModel(16), None, {"d": [("doc0", text)]}, encode_fn=enc_a)
    res_b = score_domains(UniformLogitsModel(4), None, {"d": [("doc0", text)]}, encode_fn=enc_b)
    assert res_a["d"]["total_bits"] == pytest.approx(res_b["d"]["total_bits"], rel=1e-6)
    assert res_a["d"]["total_bytes"] == len(raw)
    assert res_a["d"]["bpb"] == pytest.approx(res_b["d"]["bpb"], rel=1e-6)


def test_score_domains_works_with_raw_and_hf_tokenizers_without_special_injection():
    raw_tok = _train_tiny_tokenizer()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        bos_token=BOS,
        eos_token=EOS,
        pad_token=PAD,
        additional_special_tokens=[t for t in special_tokens() if t not in (BOS, EOS, PAD)],
    )
    text = "Text cu <think> literal și diacritice: șțăîâ."
    assert 11 not in encode_raw(raw_tok, text)  # 11 == <think>

    model = UniformLogitsModel(raw_tok.get_vocab_size())
    r_raw = score_domains(model, raw_tok, {"wiki": [("d1", text)]})
    r_hf = score_domains(model, hf_tok, {"wiki": [("d1", text)]})
    assert r_raw["wiki"]["bpb"] == pytest.approx(r_hf["wiki"]["bpb"], rel=1e-9)
    assert r_raw["wiki"]["total_bits"] == pytest.approx(r_hf["wiki"]["total_bits"], rel=1e-9)
    assert r_raw["wiki"]["total_bytes"] == len(text.encode("utf-8"))


def test_collapse_whitespace_and_kish_n_eff():
    sample = "col1    col2\t\tcol3\u00a0\u00a0col4\nlinie  nouă"
    assert collapse_whitespace(sample) == gate_collapse_whitespace(sample)
    assert collapse_whitespace(sample) == "col1 col2 col3 col4\nlinie nouă"

    assert kish_n_eff([100, 100, 100, 100]) == pytest.approx(4.0)
    assert kish_n_eff([1000, 1, 1, 1]) < 1.02
    assert kish_n_eff([]) == 0.0


# --- bpb_diff & Holm-Bonferroni tests ---------------------------------------


def test_bpb_diff_self_comparison_is_exact_zero():
    docs = [{"id": f"d{i}", "bits": 100.0 + 3.0 * i, "bytes": 100 + i} for i in range(20)]
    res = bpb_diff(docs, docs, resamples=2000, seed=42)
    assert res["diff"] == 0.0
    assert res["lo"] == 0.0
    assert res["hi"] == 0.0
    assert res["p_value"] == 1.0


def test_bpb_diff_validation_errors():
    a = [{"id": "d0", "bits": 10.0, "bytes": 10}, {"id": "d1", "bits": 20.0, "bytes": 20}]
    b_mismatch = [{"id": "d0", "bits": 10.0, "bytes": 10}, {"id": "d2", "bits": 20.0, "bytes": 20}]
    with pytest.raises(ValueError, match="mismatched document ID"):
        bpb_diff(a, b_mismatch, resamples=100)
    with pytest.raises(ValueError):
        bpb_diff([], [], resamples=100)
    with pytest.raises(ValueError):
        bpb_diff(a, a[:1], resamples=100)
    with pytest.raises(ValueError):
        bpb_diff([(10.0, 10)], [{"id": "d0", "bits": 10.0, "bytes": 10}], resamples=100)


def test_bpb_diff_tuple_support_and_decoupled_seed():
    a = [(110.0, 100), (220.0, 200), (330.0, 300)]
    b = [(100.0, 100), (200.0, 200), (300.0, 300)]
    res = bpb_diff(a, b, resamples=500, seed=pair_seed(0, "web", "a", "b"))
    assert res["diff"] == pytest.approx(0.1)
    assert res["lo"] > 0.0
    assert pair_seed(0, "web", "a", "b") == pair_seed(0, "web", "a", "b")
    assert pair_seed(0, "web", "a", "b") != pair_seed(0, "wiki", "a", "b")


def test_holm_bonferroni_step_down_monotonicity():
    adj = holm_bonferroni({"web": 0.01, "wiki": 0.02, "legal": 0.04})
    assert adj["web"] == pytest.approx(0.03)
    assert adj["wiki"] == pytest.approx(0.04)
    assert adj["legal"] == pytest.approx(0.04)

    adj2 = holm_bonferroni({"web": 0.02, "wiki": 0.025, "legal": 0.04})
    assert adj2["web"] == pytest.approx(0.06)
    assert adj2["wiki"] == pytest.approx(0.06)  # monotonic floor from rank 0
    assert adj2["legal"] == pytest.approx(0.06)


# --- eval/bpb.py CLI & missing-domain tests ---------------------------------


def _write_heldout_fixture(root: Path) -> tuple[Path, Path, Path]:
    pub = root / "pub"
    priv = root / "priv"
    other = root / "other"
    pub.mkdir()
    priv.mkdir()
    (other / "code").mkdir(parents=True)
    (other / "maths").mkdir(parents=True)

    rows = [
        {"id": f"doc_{i}", "text": f"Documentul {i} cu    spații multiple și diacritice șțăîâ."}
        for i in range(6)
    ]
    for name in ("wiki", "legal", "books"):
        (pub / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    for name in ("web", "en"):
        (priv / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    for name in ("code", "maths"):
        # Mirror corpora/other_150m/*/heldout.jsonl which has only {"text": ...}
        (other / name / "heldout.jsonl").write_text(
            "\n".join(json.dumps({"text": r["text"]}, ensure_ascii=False) for r in rows) + "\n"
        )
    return pub, priv, other


def test_eval_bpb_exits_2_on_missing_domain(tmp_path):
    pub, priv, other = _write_heldout_fixture(tmp_path)
    (other / "maths" / "heldout.jsonl").unlink()
    with pytest.raises(SystemExit) as exc:
        eval_bpb.main([
            "--model", "org/fake",
            "--out", str(tmp_path / "out"),
            "--public-dir", str(pub),
            "--private-dir", str(priv),
            "--other-dir", str(other),
        ])
    assert exc.value.code == 2


def test_eval_bpb_scores_all_domains_and_respects_limit(tmp_path, monkeypatch):
    pub, priv, other = _write_heldout_fixture(tmp_path)
    tok = _train_tiny_tokenizer()
    model_dir = tmp_path / "150m-bpe-64k-ro70-s0"
    model_dir.mkdir()
    tok.save(str(model_dir / "tokenizer.json"))
    (model_dir / "config.json").write_text("{}\n")
    (model_dir / "manifest.json").write_text(json.dumps({"tokenizer_dir": "artifacts/tokenizers/bpe-64k-ro70"}))

    def fake_loader(model_spec, device):
        return (
            UniformLogitsModel(tok.get_vocab_size()),
            tok,
            {
                "is_local": True,
                "vocab_size": tok.get_vocab_size(),
                "tokenizer_sha256": "fake-sha",
                "dtype": "float32",
                "model_manifest": {"path": str(model_dir / "manifest.json"), "sha256": "m-sha"},
                "model_revision": {"path": str(model_dir), "files": {}},
            },
        )

    monkeypatch.setattr(eval_bpb, "load_model_and_tokenizer", fake_loader)

    out_full = tmp_path / "out_full"
    eval_bpb.main([
        "--model", str(model_dir),
        "--out", str(out_full),
        "--device", "cpu",
        "--public-dir", str(pub),
        "--private-dir", str(priv),
        "--other-dir", str(other),
    ])
    scores = json.loads((out_full / "scores.json").read_text())
    manifest = json.loads((out_full / "manifest.json").read_text())
    expected_domains = {*DECISION_DOMAINS, *REPORTED_DOMAINS}
    assert set(scores["domains"]) == expected_domains
    assert scores["candidate"] == "bpe-64k-ro70"
    assert scores["for_report"] is True
    assert manifest["for_report"] is True
    assert manifest["scores_sha256"]
    assert all(scores["domains"][d]["num_docs"] == 6 for d in expected_domains)
    # Collapsed legal has fewer bytes than raw legal due to collapsed spaces.
    assert scores["domains"]["legal_ws_collapsed"]["total_bytes"] < scores["domains"]["legal"]["total_bytes"]

    out_lim = tmp_path / "out_lim"
    eval_bpb.main([
        "--model", str(model_dir),
        "--out", str(out_lim),
        "--device", "cpu",
        "--limit", "0.5",
        "--public-dir", str(pub),
        "--private-dir", str(priv),
        "--other-dir", str(other),
    ])
    scores_lim = json.loads((out_lim / "scores.json").read_text())
    assert scores_lim["for_report"] is False
    assert all(scores_lim["domains"][d]["num_docs"] == 3 for d in expected_domains)


def test_eval_bpb_real_tiny_qwen3_end_to_end(tmp_path):
    """End-to-end check loading a real saved HF Qwen3ForCausalLM and raw tokenizer.json on CPU."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    pub, priv, other = _write_heldout_fixture(tmp_path)
    tok = _train_tiny_tokenizer()
    model_dir = tmp_path / "tiny-bpe-64k-ro70-s0"
    cfg = Qwen3Config(
        vocab_size=tok.get_vocab_size(),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=1,
    )
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).save_pretrained(model_dir)
    tok.save(str(model_dir / "tokenizer.json"))

    out_dir = tmp_path / "bpb_out"
    eval_bpb.main([
        "--model", str(model_dir),
        "--out", str(out_dir),
        "--device", "cpu",
        "--window", "16",
        "--stride", "8",
        "--limit", "2",
        "--public-dir", str(pub),
        "--private-dir", str(priv),
        "--other-dir", str(other),
    ])
    scores = json.loads((out_dir / "scores.json").read_text())
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert scores["candidate"] == "bpe-64k-ro70"
    assert scores["vocab_size"] == tok.get_vocab_size()
    assert scores["for_report"] is False
    assert all(scores["domains"][d]["bpb"] > 0.0 for d in (*DECISION_DOMAINS, *REPORTED_DOMAINS))
    assert manifest["tokenizer_sha256"]
    assert manifest["model_revision"]["files"]


# --- eval/compare_bpb.py decision-rule tests (B4) ---------------------------


def _make_scores(
    bpb_by_domain: dict[str, float],
    *,
    vocab_size: int,
    n_docs: int = 40,
    per_doc_deltas: dict[str, list[float]] | None = None,
    doc_bytes: dict[str, list[int]] | None = None,
    for_report: bool = True,
) -> dict:
    domains = {}
    for d, base_bpb in bpb_by_domain.items():
        deltas = (per_doc_deltas or {}).get(d, [0.0] * n_docs)
        nbytes_list = (doc_bytes or {}).get(d, [100] * n_docs)
        docs = []
        for i in range(n_docs):
            nb = nbytes_list[i]
            b = (base_bpb + deltas[i]) * nb
            docs.append({"id": f"{d}_{i}", "bits": b, "bytes": nb})
        tot_bits = sum(x["bits"] for x in docs)
        tot_bytes = sum(x["bytes"] for x in docs)
        domains[d] = {
            "docs": docs,
            "num_docs": n_docs,
            "total_bits": tot_bits,
            "total_bytes": tot_bytes,
            "n_eff": kish_n_eff(nbytes_list),
            "bpb": tot_bits / tot_bytes,
        }
    return {"vocab_size": vocab_size, "for_report": for_report, "domains": domains}


def _arm_entry(label: str, vocab_size: int, bpb_by_domain: dict[str, float], **kwargs) -> dict:
    return {
        "label": label,
        "vocab_size": vocab_size,
        "scores": _make_scores(bpb_by_domain, vocab_size=vocab_size, **kwargs),
    }


def _full_domains(web: float, wiki: float, legal: float) -> dict[str, float]:
    return {
        "web": web,
        "wiki": wiki,
        "legal": legal + 0.05,
        "legal_ws_collapsed": legal,
        "books": 0.95,
        "en": 1.02,
        "code": 0.70,
        "maths": 0.80,
    }


def test_compare_bpb_clear_winner():
    arms = {
        "bpe-64k-ro70": [_arm_entry("s0", 64000, _full_domains(0.95, 0.90, 0.70))],
        "bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.90, 0.85, 0.65))],
        "bpe-128k-ro70": [_arm_entry("s0", 128000, _full_domains(0.92, 0.87, 0.67))],
    }
    res = compare_bpb.compare_arms(arms, resamples=2000, seed=0)
    assert res["choice"]["candidate"] == "bpe-96k-ro70"
    assert res["choice"]["vocab_size"] == 96000
    assert res["choice"]["rule_branch"] == "all_three"
    assert res["choice"]["split"] is False
    assert res["choice"]["needs_team_ratification"] is False
    assert list(res["arms"]) == ["bpe-64k-ro70", "bpe-96k-ro70", "bpe-128k-ro70"]


def test_compare_bpb_within_practical_margin_smallest_wins():
    # 96k beats 64k uniformly by 0.002 bpb across every single doc (statistically p_holm << 0.05),
    # yet 0.002 <= margin (0.005), so smallest vocab (64k) must win.
    arms = {
        "bpe-64k-ro70": [_arm_entry("s0", 64000, _full_domains(0.902, 0.852, 0.652))],
        "bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.900, 0.850, 0.650))],
        "bpe-128k-ro70": [_arm_entry("s0", 128000, _full_domains(0.901, 0.851, 0.651))],
    }
    res = compare_bpb.compare_arms(arms, resamples=2000, seed=0)
    assert res["choice"]["candidate"] == "bpe-64k-ro70"
    assert res["choice"]["rule_branch"] == "all_three"
    assert res["choice"]["split"] is False
    for d in DECISION_DOMAINS:
        pw = res["pairwise"][d]["bpe-64k-ro70"]
        assert pw["within_margin"] is True
        assert pw["holm_significant"] is True
        assert pw["within_noise"] is True


def test_compare_bpb_within_holm_noise_smallest_wins():
    # 96k has a 0.015 better mean BPB (> 0.005 margin), but driven by huge zero-mean noise across docs
    # so the Holm-corrected CI spans 0 -> 64k stays within noise and wins.
    n = 20
    noisy = [0.25 if i % 2 == 0 else -0.22 for i in range(n)]  # mean +0.015, huge SD
    arms = {
        "bpe-64k-ro70": [
            _arm_entry(
                "s0",
                64000,
                _full_domains(0.90, 0.85, 0.65),
                n_docs=n,
                per_doc_deltas={"web": noisy, "wiki": noisy, "legal_ws_collapsed": noisy},
            )
        ],
        "bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.90, 0.85, 0.65), n_docs=n)],
        "bpe-128k-ro70": [_arm_entry("s0", 128000, _full_domains(0.95, 0.90, 0.70), n_docs=n)],
    }
    res = compare_bpb.compare_arms(arms, resamples=2000, seed=0)
    assert res["choice"]["candidate"] == "bpe-64k-ro70"
    assert res["choice"]["rule_branch"] == "all_three"
    for d in DECISION_DOMAINS:
        pw = res["pairwise"][d]["bpe-64k-ro70"]
        assert pw["within_margin"] is False
        assert pw["holm_significant"] is False
        assert pw["within_noise"] is True


def test_compare_bpb_seed1_improvement_on_winner_does_not_flip_decision():
    """Regression test: seed 1 improving the winner further must strengthen its lead, never flip back to 64k."""
    arms = {
        "bpe-64k-ro70": [
            _arm_entry("s0", 64000, _full_domains(0.92, 0.87, 0.67)),
            _arm_entry("s1", 64000, _full_domains(0.92, 0.87, 0.67)),
        ],
        "bpe-96k-ro70": [
            _arm_entry("s0", 96000, _full_domains(0.90, 0.85, 0.65)),
            # Seed 1 is *much better* (0.04 lower -> huge |s0 - s1| spread)
            _arm_entry("s1", 96000, _full_domains(0.86, 0.81, 0.61)),
        ],
        "bpe-128k-ro70": [
            _arm_entry("s0", 128000, _full_domains(0.93, 0.88, 0.68)),
        ],
    }
    res = compare_bpb.compare_arms(arms, resamples=2000, seed=0)
    assert res["choice"]["candidate"] == "bpe-96k-ro70"
    assert res["choice"]["rule_branch"] == "all_three"
    assert res["choice"]["split"] is False
    # Seed-averaged BPB for 96k is 0.88 on web (diff vs 64k is +0.04, strictly larger than seed-0's +0.02).
    assert res["arms"]["bpe-96k-ro70"]["bpb"]["web"] == pytest.approx(0.88)
    assert res["pairwise"]["web"]["bpe-64k-ro70"]["diff"] == pytest.approx(0.04)


def test_compare_bpb_split_wiki_legal_branch():
    # 128k wins web clearly; 64k wins wiki & legal clearly -> no arm qualifies on all three,
    # so split_wiki_legal selects 64k and flags split + needs_team_ratification.
    arms = {
        "bpe-64k-ro70": [_arm_entry("s0", 64000, _full_domains(0.95, 0.80, 0.60))],
        "bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.95, 0.85, 0.65))],
        "bpe-128k-ro70": [_arm_entry("s0", 128000, _full_domains(0.85, 0.88, 0.68))],
    }
    res = compare_bpb.compare_arms(arms, resamples=2000, seed=0)
    assert res["choice"]["candidate"] == "bpe-64k-ro70"
    assert res["choice"]["rule_branch"] == "split_wiki_legal"
    assert res["choice"]["split"] is True
    assert res["choice"]["needs_team_ratification"] is True


def test_compare_bpb_split_pooled_wiki_legal_branch():
    # Three-way split: 64k wins web, 96k wins wiki, 128k wins legal -> no arm qualifies on wiki+legal;
    # pooled byte-weighted wiki+legal selects the lowest pooled BPB (here 128k because legal has 3x bytes).
    doc_bytes = {"web": [100] * 40, "wiki": [100] * 40, "legal": [300] * 40}
    arms = {
        "bpe-64k-ro70": [_arm_entry("s0", 64000, _full_domains(0.80, 0.90, 0.80), doc_bytes=doc_bytes)],
        "bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.95, 0.78, 0.80), doc_bytes=doc_bytes)],
        "bpe-128k-ro70": [_arm_entry("s0", 128000, _full_domains(0.95, 0.88, 0.65), doc_bytes=doc_bytes)],
    }
    res = compare_bpb.compare_arms(arms, resamples=2000, seed=0)
    assert res["choice"]["candidate"] == "bpe-128k-ro70"
    assert res["choice"]["rule_branch"] == "split_pooled_wiki_legal"
    assert res["choice"]["split"] is True
    assert res["choice"]["needs_team_ratification"] is True


def test_compare_bpb_cli_end_to_end(tmp_path):
    def dump(sub: str, vocab: int, web: float, wiki: float, legal: float) -> Path:
        d = tmp_path / sub
        d.mkdir(parents=True)
        (d / "scores.json").write_text(
            json.dumps(_make_scores(_full_domains(web, wiki, legal), vocab_size=vocab))
        )
        return d

    d64_s0 = dump("150m-bpe-64k-ro70-s0/ro_bpb", 64000, 0.92, 0.87, 0.67)
    d64_s1 = dump("150m-bpe-64k-ro70-s1/ro_bpb", 64000, 0.91, 0.86, 0.66)
    d96_s0 = dump("150m-bpe-96k-ro70-s0/ro_bpb", 96000, 0.88, 0.83, 0.63)
    d128_s0 = dump("150m-bpe-128k-ro70-s0/ro_bpb", 128000, 0.90, 0.85, 0.65)

    out_prefix = tmp_path / "reports" / "exp2" / "bpb"
    compare_bpb.main([
        "--arm", f"bpe-128k-ro70={d128_s0}",
        "--arm", f"bpe-64k-ro70={d64_s0}",
        "--arm", f"bpe-64k-ro70={d64_s1}",
        "--arm", f"bpe-96k-ro70={d96_s0}",
        "--resamples", "1000",
        "--out", str(out_prefix),
    ])

    report = json.loads(out_prefix.with_suffix(".json").read_text())
    md = out_prefix.with_suffix(".md").read_text()

    assert set(report) >= {
        "choice", "arms", "domains", "decision_domains", "reported_domains", "pairwise", "run", "for_report"
    }
    assert report["choice"]["candidate"] == "bpe-96k-ro70"
    assert report["arms"]["bpe-64k-ro70"]["num_seeds"] == 2
    assert [s["label"] for s in report["arms"]["bpe-64k-ro70"]["seeds"]] == ["s0", "s1"]
    assert list(report["arms"]) == ["bpe-64k-ro70", "bpe-96k-ro70", "bpe-128k-ro70"]
    assert "bpe-96k-ro70" in md
    assert "Kish N_eff" in md
    assert "legal_ws_collapsed" in md


def test_compare_bpb_equal_vocab_neutral_reason_and_title():
    # Equal vocabularies: ro40 and ro50 both within margin, ro50 has lower pooled decision BPB -> ro50 wins
    arms = {
        "ro30-bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.98, 1.11, 0.75))],
        "ro40-bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.957, 1.091, 0.727))],
        "ro50-bpe-96k-ro70": [_arm_entry("s0", 96000, _full_domains(0.955, 1.089, 0.725))],
    }
    res = compare_bpb.compare_arms(
        arms,
        title="Experiment 3: Romanian share ablation (BPB comparison)",
        resamples=1000,
        seed=0,
    )
    assert res["choice"]["candidate"] == "ro50-bpe-96k-ro70"
    assert "smallest vocabulary" not in res["choice"]["reason"]
    assert "equal vocabularies" in res["choice"]["reason"]
    assert res["choice"]["tie_break_order"] == ["vocab_size", "pooled_decision_bpb", "candidate"]
    md = compare_bpb.render_markdown(res)
    assert md.startswith("# Experiment 3: Romanian share ablation (BPB comparison)")
