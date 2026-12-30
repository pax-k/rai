"""Pinned checks for the frozen tokenizer (step C1) and offline unit tests for tokenizer/freeze.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, pre_tokenizers, trainers
from transformers import AutoTokenizer

from rai.io import iter_texts
from rai.manifest import file_sha256
from rai.tokenization import (
    BOS,
    EOS,
    N_SPECIAL,
    PAD,
    build_tokenizer,
    check_special_ids,
    check_tokenizer_dir,
    encode_raw,
    normalize_tokenizer_config_for_compat,
    save_hf,
    special_tokens,
)

ROOT = Path(__file__).parent.parent
FROZEN_ROOT = ROOT / "tokenizer" / "frozen"
FIXTURES = ["tests/fixtures/src_a/docs.jsonl", "tests/fixtures/src_b/docs.jsonl"]

# Populated in step C1 when the provisional tokenizer is frozen and committed.
FROZEN_SHA256: str | None = "ff8c655d120cee11d2414599a857ce5b5d1ec8c0736a1dadccde7e72114d7d1a"


def _load_freeze():
    spec = importlib.util.spec_from_file_location("tok_freeze", ROOT / "tokenizer" / "freeze.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_frozen_dir() -> Path | None:
    if not FROZEN_ROOT.is_dir():
        return None
    dirs = sorted(p for p in FROZEN_ROOT.iterdir() if p.is_dir() and (p / "FROZEN.json").is_file())
    return dirs[0] if dirs else None


# --- Pinned frozen-tokenizer checks (active once C1 commits tokenizer/frozen/<name>/) ---


_FROZEN_DIR = _find_frozen_dir()
_SKIP_IF_UNFROZEN = pytest.mark.skipif(
    _FROZEN_DIR is None,
    reason="tokenizer is not yet frozen in tokenizer/frozen/ (step C1)",
)


@_SKIP_IF_UNFROZEN
def test_frozen_tokenizer_sha256_and_vocab():
    assert _FROZEN_DIR is not None
    meta = json.loads((_FROZEN_DIR / "FROZEN.json").read_text(encoding="utf-8"))
    actual_sha = file_sha256(_FROZEN_DIR / "tokenizer.json")
    assert FROZEN_SHA256 is not None, "pin FROZEN_SHA256 in tests/test_frozen_tokenizer.py after freezing"
    assert actual_sha == FROZEN_SHA256 == meta["tokenizer_json_sha256"]
    tok = Tokenizer.from_file(str(_FROZEN_DIR / "tokenizer.json"))
    assert tok.get_vocab_size() == meta["vocab_size"]


@_SKIP_IF_UNFROZEN
def test_frozen_tokenizer_special_ids_and_encode_raw():
    assert _FROZEN_DIR is not None
    tok = Tokenizer.from_file(str(_FROZEN_DIR / "tokenizer.json"))
    check_special_ids(tok)
    ids = encode_raw(tok, "<think>")
    assert ids and all(i >= N_SPECIAL for i in ids)
    assert 11 not in ids


@_SKIP_IF_UNFROZEN
def test_frozen_tokenizer_transformers_compat():
    assert _FROZEN_DIR is not None
    cfg = json.loads((_FROZEN_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg.get("tokenizer_class") == "PreTrainedTokenizerFast"
    assert "TokenizersBackend" not in json.dumps(cfg)
    info = check_tokenizer_dir(_FROZEN_DIR, require_compat=True)
    hf = AutoTokenizer.from_pretrained(str(_FROZEN_DIR))
    assert len(hf) == info["vocab_size"]
    assert (hf.bos_token_id, hf.eos_token_id, hf.pad_token_id) == (0, 1, 2)


# --- Offline unit tests for rai.tokenization helpers & tokenizer/freeze.py ---


@pytest.fixture(scope="module")
def fixture_candidate(tmp_path_factory) -> Path:
    """Train a tiny BPE candidate with Transformers 5.x `TokenizersBackend` config."""
    root = tmp_path_factory.mktemp("candidates")
    cand = root / "bpe-64k-ro70"
    cand.mkdir(parents=True)
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        min_frequency=1,
        special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(iter_texts(FIXTURES), trainer=trainer)
    tok.save(str(cand / "tokenizer.json"))
    save_hf(tok, cand)
    # Explicitly assert the source fixture exercises the Transformers 5.x TokenizersBackend rewrite.
    cfg = json.loads((cand / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "TokenizersBackend"
    (cand / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "name": cand.name,
        "vocab_size": tok.get_vocab_size(),
        "commit": "deadbeef",
        "sources": {"ro": {"fixture.jsonl": {"sha256": "0" * 64, "licence": "MIT", "verified": True}}},
        "special_tokens": N_SPECIAL,
    }
    (cand / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return cand


def _write_reports(
    tmp_path: Path,
    *,
    chosen: str = "bpe-64k-ro70",
    gate_key: str = "artifacts/tokenizers/bpe-64k-ro70",
    gate_pass: bool = True,
    needs_ratification: bool = False,
    rule_branch: str = "all_three",
    extra_gate_entries: dict | None = None,
) -> tuple[Path, Path]:
    exp2 = {
        "choice": {
            "candidate": chosen,
            "vocab_size": 600,
            "rule_branch": rule_branch,
            "split": needs_ratification,
            "needs_team_ratification": needs_ratification,
            "reason": "fixture decision",
        },
        "decision_domains": ["web", "wiki", "legal"],
        "reported_domains": ["legal_ws_collapsed", "books", "en", "code", "maths"],
        "arms": {chosen: {"candidate": chosen, "vocab_size": 600, "num_seeds": 2, "bpb": {"web": 0.9}}},
        "domains": {"web": {"best_arm": chosen, "best_bpb": 0.9, "n_eff": 100.0, "is_decision": True}},
        "pairwise": {},
        "for_report": True,
        "run": {"schema": 1},
    }
    tokenizers = {
        gate_key: {
            "role": "candidate",
            "pass": gate_pass,
            "fail_reasons": [] if gate_pass else ["curated reduction below 20%"],
            "domains": {},
            "vs": {},
        }
    }
    if extra_gate_entries:
        tokenizers.update(extra_gate_entries)
    gate = {
        "gate": 0.2,
        "curated_domains": ["wiki", "legal", "books"],
        "tokenizers": tokenizers,
        "not_for_gate": [],
    }
    exp2_path = tmp_path / "bpb.json"
    gate_path = tmp_path / "gate.json"
    exp2_path.write_text(json.dumps(exp2, indent=2) + "\n", encoding="utf-8")
    gate_path.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return exp2_path, gate_path


def test_check_special_ids_raises_value_error():
    tok = build_tokenizer()
    tr = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=list(reversed(special_tokens())),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(["ana are mere"], trainer=tr)
    with pytest.raises(ValueError, match="expected"):
        check_special_ids(tok)


def test_normalize_tokenizer_config_for_compat():
    raw = {
        "backend": "tokenizers",
        "bos_token": BOS,
        "eos_token": EOS,
        "pad_token": PAD,
        "extra_special_tokens": ["<|im_start|>", "<|im_end|>"],
        "tokenizer_class": "TokenizersBackend",
    }
    norm = normalize_tokenizer_config_for_compat(raw)
    assert norm["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert "backend" not in norm
    assert "extra_special_tokens" not in norm
    assert norm["additional_special_tokens"] == ["<|im_start|>", "<|im_end|>"]
    assert raw["tokenizer_class"] == "TokenizersBackend"  # original not mutated


def test_freeze_matching_choice_passes_and_rewrites_compat(fixture_candidate, tmp_path, capsys):
    freeze = _load_freeze()
    exp2_path, gate_path = _write_reports(tmp_path)
    out_root = tmp_path / "frozen"

    freeze.main(
        [
            "--candidate",
            str(fixture_candidate),
            "--status",
            "provisional",
            "--exp2",
            str(exp2_path),
            "--gate",
            str(gate_path),
            "--out-root",
            str(out_root),
        ]
    )

    frozen_dir = out_root / "bpe-64k-ro70"
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "manifest.json", "FROZEN.json"):
        assert (frozen_dir / fname).is_file(), fname

    meta = json.loads((frozen_dir / "FROZEN.json").read_text(encoding="utf-8"))
    expected_sha = file_sha256(frozen_dir / "tokenizer.json")
    assert f"FROZEN_SHA256={expected_sha}" in capsys.readouterr().out
    assert meta["name"] == "bpe-64k-ro70"
    assert meta["status"] == "provisional"
    assert meta["tokenizer_json_sha256"] == expected_sha
    assert meta["vocab_size"] == 600
    assert len(meta["special_tokens"]) == N_SPECIAL
    assert meta["special_tokens"][BOS] == 0 and meta["special_tokens"][EOS] == 1 and meta["special_tokens"][PAD] == 2
    assert meta["gate_sha256"] == file_sha256(gate_path)
    assert meta["exp2_sha256"] == file_sha256(exp2_path)
    assert meta["ratified_split"] is False
    assert meta["run"]["schema"] == 1

    cfg = json.loads((frozen_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert "backend" not in cfg
    assert "extra_special_tokens" not in cfg
    assert len(cfg["additional_special_tokens"]) == N_SPECIAL - 3

    hf = AutoTokenizer.from_pretrained(str(frozen_dir))
    assert len(hf) == 600
    assert (hf.bos_token_id, hf.eos_token_id, hf.pad_token_id) == (0, 1, 2)
    tok = Tokenizer.from_file(str(frozen_dir / "tokenizer.json"))
    assert all(i >= N_SPECIAL for i in encode_raw(tok, "<think>"))


def test_freeze_accepts_canonical_name(fixture_candidate, tmp_path):
    freeze = _load_freeze()
    exp2_path, gate_path = _write_reports(tmp_path)
    out_root = tmp_path / "frozen"

    freeze.main(
        [
            "--candidate",
            "bpe-64k-ro70",
            "--candidates-root",
            str(fixture_candidate.parent),
            "--status",
            "final",
            "--exp2",
            str(exp2_path),
            "--gate",
            str(gate_path),
            "--out-root",
            str(out_root),
        ]
    )
    meta = json.loads((out_root / "bpe-64k-ro70" / "FROZEN.json").read_text(encoding="utf-8"))
    assert meta["status"] == "final"


def test_freeze_refuses_wrong_candidate(fixture_candidate, tmp_path):
    freeze = _load_freeze()
    exp2_path, gate_path = _write_reports(tmp_path, chosen="bpe-96k-ro70")
    with pytest.raises(SystemExit, match="error:.*does not match exp2 choice"):
        freeze.main(
            [
                "--candidate",
                str(fixture_candidate),
                "--exp2",
                str(exp2_path),
                "--gate",
                str(gate_path),
                "--out-root",
                str(tmp_path / "frozen"),
            ]
        )


def test_freeze_refuses_failed_gate(fixture_candidate, tmp_path):
    freeze = _load_freeze()
    exp2_path, gate_path = _write_reports(tmp_path, gate_pass=False)
    with pytest.raises(SystemExit, match="error:.*did not pass the tokenizer gate"):
        freeze.main(
            [
                "--candidate",
                str(fixture_candidate),
                "--exp2",
                str(exp2_path),
                "--gate",
                str(gate_path),
                "--out-root",
                str(tmp_path / "frozen"),
            ]
        )


def test_freeze_refuses_unratified_split_and_allows_ratified(fixture_candidate, tmp_path):
    freeze = _load_freeze()
    exp2_path, gate_path = _write_reports(
        tmp_path, needs_ratification=True, rule_branch="split_wiki_legal"
    )
    out_root = tmp_path / "frozen"

    with pytest.raises(SystemExit, match="error:.*ratification"):
        freeze.main(
            [
                "--candidate",
                str(fixture_candidate),
                "--exp2",
                str(exp2_path),
                "--gate",
                str(gate_path),
                "--out-root",
                str(out_root),
            ]
        )
    assert not out_root.exists()

    freeze.main(
        [
            "--candidate",
            str(fixture_candidate),
            "--exp2",
            str(exp2_path),
            "--gate",
            str(gate_path),
            "--out-root",
            str(out_root),
            "--ratified",
        ]
    )
    meta = json.loads((out_root / "bpe-64k-ro70" / "FROZEN.json").read_text(encoding="utf-8"))
    assert meta["ratified_split"] is True


def test_freeze_replace_behavior(fixture_candidate, tmp_path):
    freeze = _load_freeze()
    out_root = tmp_path / "frozen"
    # Pre-populate a different frozen candidate
    old_dir = out_root / "bpe-96k-ro70"
    old_dir.mkdir(parents=True)
    (old_dir / "FROZEN.json").write_text('{"name": "bpe-96k-ro70"}\n', encoding="utf-8")

    exp2_path, gate_path = _write_reports(tmp_path)
    with pytest.raises(SystemExit, match="error:.*--replace"):
        freeze.main(
            [
                "--candidate",
                str(fixture_candidate),
                "--exp2",
                str(exp2_path),
                "--gate",
                str(gate_path),
                "--out-root",
                str(out_root),
            ]
        )
    assert old_dir.is_dir()

    freeze.main(
        [
            "--candidate",
            str(fixture_candidate),
            "--exp2",
            str(exp2_path),
            "--gate",
            str(gate_path),
            "--out-root",
            str(out_root),
            "--replace",
        ]
    )
    assert not old_dir.exists()
    assert (out_root / "bpe-64k-ro70" / "FROZEN.json").is_file()
