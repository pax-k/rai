"""Offline tests for zero-dep SFT quality, MinHashLSH, blind decontamination, pilot rubric, and IAA."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

from posttrain.audit import main as audit_cli_main
from posttrain.build_decontam_index import main as build_index_cli_main
from rai.posttrain.config import validate_recipe
from rai.posttrain.prepare import prepare_dataset
from rai.posttrain.quality import (
    BlindDecontamIndex,
    MinHashLSH,
    QualityConfigError,
    audit_sft_jsonl,
    compute_iaa,
    validate_pilot_record,
)
from rai.posttrain.schema import StrictJSONError, iter_jsonl, write_jsonl
from rai.text import EMAIL_PLACEHOLDER, IBAN_PLACEHOLDER, PHONE_PLACEHOLDER

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_VECTORS = ROOT / "tests/fixtures/posttrain/ro_text_golden_vectors.json"


# --- 1. Zero-dependency stdlib-only import guard ---------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/rai/text.py",
        "src/rai/posttrain/quality.py",
        "src/rai/posttrain/schema.py",
    ],
)
def test_syncable_modules_have_zero_third_party_imports(rel_path: str):
    """Guarantee modules intended for sft-quality-toolkit sync use Python stdlib (+ rai.text) only."""
    source = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    stdlib = sys.stdlib_module_names
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported_roots.add(node.module.split(".", 1)[0])
    disallowed = imported_roots - stdlib - {"rai"}
    assert not disallowed, f"{rel_path} imports non-stdlib modules: {sorted(disallowed)}"


# --- 2. Strict JSONL parsing tests -----------------------------------------


def test_strict_jsonl_rejects_duplicate_keys_nan_surrogates_and_oversized_lines(tmp_path: Path):
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    assert list(iter_jsonl(dup, strict=False)) == [{"a": 2}]
    with pytest.raises(StrictJSONError, match="duplicate JSON key"):
        list(iter_jsonl(dup, strict=True))

    nan_file = tmp_path / "nan.jsonl"
    nan_file.write_text('{"score": NaN}\n', encoding="utf-8")
    with pytest.raises(StrictJSONError, match="non-standard JSON constant"):
        list(iter_jsonl(nan_file, strict=True))

    surr = tmp_path / "surr.jsonl"
    surr.write_text('{"text": "\\ud800"}\n', encoding="utf-8")
    with pytest.raises(StrictJSONError, match="lone Unicode surrogate"):
        list(iter_jsonl(surr, strict=True))

    big = tmp_path / "big.jsonl"
    big.write_text('{"text": "' + ("x" * 200) + '"}\n', encoding="utf-8")
    with pytest.raises(StrictJSONError, match="exceeds 64 bytes"):
        list(iter_jsonl(big, strict=True, max_line_bytes=64))


# --- 3. Pure-Python MinHashLSH near-duplicate tests ------------------------


def test_minhash_lsh_catches_reformulations_and_is_deterministic():
    base = (
        "Explicați pe scurt cum funcționează fotosinteza la plantele verzi și care sunt "
        "principalele etape ale transformării luminii solare în energie chimică."
    )
    near_copy = (
        "Explicați pe scurt cum funcționează fotosinteza la plantele verzi și care sunt "
        "principalele etape ale transformării luminii solare în energie chimică utilă!"
    )
    unrelated = (
        "Care este formula pentru calculul dobânzii compuse și cum se aplică la creditele ipotecare?"
    )

    lsh1 = MinHashLSH(num_perm=128, num_bands=16, shingle_n=4, threshold=0.75, seed=42)
    assert lsh1.add("doc-1", base) == []
    hits = lsh1.add("doc-2", near_copy)
    assert len(hits) == 1
    assert hits[0].first_id == "doc-1" and hits[0].duplicate_id == "doc-2"
    assert hits[0].approx_jaccard >= 0.75
    assert lsh1.add("doc-3", unrelated) == []
    assert lsh1.find_clusters() == [["doc-1", "doc-2"]]

    # Determinism check across fresh instance
    lsh2 = MinHashLSH(num_perm=128, num_bands=16, shingle_n=4, threshold=0.75, seed=42)
    lsh2.add("doc-1", base)
    hits2 = lsh2.add("doc-2", near_copy)
    assert hits2 == hits


# --- 4. 3-tier overlap & BlindDecontamIndex tests --------------------------


def test_blind_decontam_index_3_tiers_short_items_and_zero_raw_text_leakage(tmp_path: Path):
    eval_file = tmp_path / "private_ro_gsm8k.jsonl"
    secret_long = "Un tren pleacă din București spre Cluj cu viteza medie de optzeci de kilometri pe oră și oprește de trei ori."
    secret_short = "Capitala istorică a principatului medieval este Târgoviște."
    write_jsonl(
        eval_file,
        [
            {"question": secret_long, "answer": "Calcul pas cu pas."},
            {"question": secret_short, "answer": "Târgoviște"},
            {
                "messages": [
                    {"role": "user", "content": "Cât face radical din 144?"},
                    {"role": "assistant", "content": "Radical din 144 este 12."},
                ]
            },
        ],
    )

    idx = BlindDecontamIndex(n=10, min_words=6)
    meta = idx.add_jsonl(eval_file, text_keys=["question"])
    assert meta["items"] == 3
    assert meta["unchecked_short"] == 0

    idx_path = tmp_path / "ro_gsm8k.blind_index.json"
    idx.save(idx_path)
    raw_serialized = idx_path.read_text(encoding="utf-8")

    # Verify ZERO raw benchmark text leaks into serialized blind index.
    for token in ("București", "Cluj", "Târgoviște", "principatului", "144", "kilometri"):
        assert token not in raw_serialized

    loaded = BlindDecontamIndex.load(idx_path)

    # Tier 1 + 2: exact conversation & normalized prompt
    chat_hits = loaded.check_messages(
        [
            {"role": "user", "content": "Cât face radical din 144?"},
            {"role": "assistant", "content": "Radical din 144 este 12."},
        ]
    )
    assert {h.tier for h in chat_hits} >= {"exact_conversation", "normalized_prompt"}

    # Tier 2 only: same prompt with different spacing/case/cedilla, different answer
    prompt_only = loaded.check_messages(
        [
            {"role": "user", "content": "  cât   face radical din 144? "},
            {"role": "assistant", "content": "Răspuns diferit."},
        ]
    )
    assert any(h.tier == "normalized_prompt" for h in prompt_only)
    assert not any(h.tier == "exact_conversation" for h in prompt_only)

    # Tier 3 folded: diacritic-stripped copy of long item
    folded_hits = loaded.check_text(
        "Un tren pleaca din Bucuresti spre Cluj cu viteza medie de optzeci de kilometri pe ora."
    )
    assert any(h.tier == "ngram_folded" for h in folded_hits)

    # Tier 3 short-item fallback (< n=10 words, >= min_words=6)
    short_hits = loaded.check_text("Întrebare: Capitala istorica a principatului medieval este Targoviste.")
    assert any(h.tier == "ngram_folded" and h.ngram_len == 7 for h in short_hits)

    # Clean text must pass
    assert loaded.check_text("O stea este un corp ceresc luminos alcătuit din plasmă fierbinte.") == []

    # Salted index mismatch fails closed
    salted = BlindDecontamIndex(n=10, min_words=6, salt="g4-secret-2026")
    salted.add_text(secret_long)
    salted_path = tmp_path / "salted.blind_index.json"
    salted.save(salted_path)
    with pytest.raises(QualityConfigError, match="salt mismatch"):
        BlindDecontamIndex.load(salted_path, salt="wrong")
    assert BlindDecontamIndex.load(salted_path, salt="g4-secret-2026").check_text(secret_long)


# --- 5. Karina Issue #2 Pilot Rubric & Tool/Reasoning tests ----------------


def test_pilot_rubric_validator_accepts_valid_and_catches_all_defects():
    vectors = json.loads(GOLDEN_VECTORS.read_text(encoding="utf-8"))
    accepted = vectors["pilot_record_fixtures"]["accepted_valid"]
    defective = vectors["pilot_record_fixtures"]["rejected_defective"]

    assert validate_pilot_record(accepted) == []

    defect_codes = {f.code for f in validate_pilot_record(defective)}
    assert {
        "MISSING_OR_NULL_LICENSE",
        "FIXTURE_RECORD_FORBIDDEN",
        "SPECIALIST_APPROVAL_MISSING",
        "SELF_REVIEW_FORBIDDEN",
        "ELIMINATORY_FLAG_ACCEPTED",
        "REVIEW_STATUS_MISMATCH",
    }.issubset(defect_codes)

    # Pending with empty reviews[] is allowed (Karina Issue #2)
    pending = {**accepted, "review_status": "pending", "reviews": []}
    assert validate_pilot_record(pending) == []

    # Pairwise delta >= 2 flags tie-breaker needed and blocks accepted without 3rd reviewer
    disagreement = {
        **accepted,
        "reviews": [
            {
                "reviewer_id": "rev-1",
                "scores": {"correctness": 5, "naturalness": 5, "relevance": 5, "instruction_following": 5},
            },
            {
                "reviewer_id": "rev-2",
                "scores": {"correctness": 3, "naturalness": 5, "relevance": 5, "instruction_following": 5},
            },
        ],
    }
    codes = {f.code for f in validate_pilot_record(disagreement)}
    assert "REVIEWER_DISAGREEMENT_NEEDS_TIEBREAKER" in codes
    assert "REVIEW_STATUS_MISMATCH" in codes

    # Adding 3rd tie-breaker reviewer with 4+ resolves to accepted
    resolved = {
        **disagreement,
        "reviews": [
            *disagreement["reviews"],
            {
                "reviewer_id": "rev-3",
                "is_tiebreaker": True,
                "scores": {"correctness": 4, "naturalness": 5, "relevance": 5, "instruction_following": 5},
            },
        ],
    }
    assert validate_pilot_record(resolved) == []

    # Single-reviewer eliminatory flag under conservative default blocks accepted
    elim_split = {
        **accepted,
        "reviews": [
            accepted["reviews"][0],
            {**accepted["reviews"][1], "eliminatory_flags": {"pii": True}},
        ],
    }
    elim_codes = {f.code for f in validate_pilot_record(elim_split)}
    assert {"ELIMINATORY_DISAGREEMENT", "ELIMINATORY_FLAG_ACCEPTED", "REVIEW_STATUS_MISMATCH"}.issubset(elim_codes)


# --- 6. Inter-Annotator Agreement (IAA) math tests -------------------------


def test_compute_iaa_exact_kappa_weighted_kappa_and_krippendorff_alpha():
    # 4 items rated on 1..5 by 2 reviewers with exact hand-verifiable confusion matrix on `correctness`:
    # Pairs: (5,5), (4,4), (3,3), (2,4) -> exact=0.75, within_1=0.75, escalation on item 4 (|2-4|=2)
    records = [
        {
            "id": "r1",
            "reviews": [
                {"reviewer_id": "a", "scores": {"correctness": 5, "naturalness": 5}},
                {"reviewer_id": "b", "scores": {"correctness": 5, "naturalness": 5}},
            ],
        },
        {
            "id": "r2",
            "reviews": [
                {"reviewer_id": "a", "scores": {"correctness": 4, "naturalness": 5}},
                {"reviewer_id": "b", "scores": {"correctness": 4, "naturalness": 5}},
            ],
        },
        {
            "id": "r3",
            "reviews": [
                {"reviewer_id": "a", "scores": {"correctness": 3, "naturalness": 5}},
                {"reviewer_id": "b", "scores": {"correctness": 3, "naturalness": 5}},
            ],
        },
        {
            "id": "r4",
            "reviews": [
                {"reviewer_id": "a", "scores": {"correctness": 2, "naturalness": 5}, "eliminatory_flags": ["pii"]},
                {"reviewer_id": "b", "scores": {"correctness": 4, "naturalness": 5}},
            ],
        },
    ]

    iaa = compute_iaa(records, criteria=("correctness", "naturalness"))
    assert iaa["items_multi_reviewed"] == 4
    assert iaa["escalations_delta_ge_2"] == {"count": 1, "record_ids": ["r4"]}
    assert iaa["eliminatory_disagreements"] == {"count": 1, "record_ids": ["r4"]}

    c = iaa["by_criterion"]["correctness"]
    # Hand calculation for pairs [(5,5), (4,4), (3,3), (2,4)]:
    # P_o = 3/4 = 0.75; row_p = {2:0.25, 3:0.25, 4:0.25, 5:0.25}; col_p = {3:0.25, 4:0.5, 5:0.25}
    # P_e = 0.25*0.25 + 0.25*0.5 + 0.25*0.25 = 0.25 -> kappa = (0.75 - 0.25)/(1 - 0.25) = 2/3
    assert c["exact_agreement"] == pytest.approx(0.75)
    assert c["cohens_kappa"] == pytest.approx(2 / 3, abs=1e-5)
    # Exact hand calculation: E_obs[(X-Y)^2] = 4/4 = 1.0, E_exp[(X-Y)^2] = Var(X)+Var(Y)+(mu_x-mu_y)^2 = 1.25+0.5+0.25 = 2.0
    # -> quadratic-weighted kappa = 1 - 1.0 / 2.0 = 0.5
    assert c["cohens_kappa_quadratic"] == pytest.approx(0.5, abs=1e-5)
    assert c["krippendorff_alpha_nominal"] is not None
    assert c["krippendorff_alpha_ordinal"] is not None

    # Constant-score `naturalness` (all 5s) -> zero expected disagreement handled gracefully
    n = iaa["by_criterion"]["naturalness"]
    assert n["exact_agreement"] == 1.0
    assert n["cohens_kappa"] is None
    assert n["krippendorff_alpha_ordinal"] is None
    assert n["note"] == "zero_expected_disagreement"


# --- 7. Content-minimizing audit_sft_jsonl & tool/reasoning tests ----------


def test_audit_sft_jsonl_is_content_minimizing_and_supports_tools_and_reasoning(tmp_path: Path):
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    secret_cnp = "1900101400012"
    secret_iban = "RO49AAAA1B31007593840000"
    secret_email = "privat.user@domeniu-secret.ro"
    secret_phrase = "FRAZA_CONFIDENTIALA_UNICAT_9988"

    write_jsonl(
        train_path,
        [
            # Tool + reasoning conversation (valid in extended mode, rejected in strict_three_role)
            {
                "id": "tool-1",
                "tools": [{"name": "calc", "parameters": {"type": "object"}}],
                "messages": [
                    {"role": "system", "content": "Ești un asistent util."},
                    {"role": "user", "content": "Calculează 6 ori 7."},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Apelez calculatorul pentru înmulțire.",
                        "tool_calls": [{"name": "calc", "arguments": {"expr": "6*7"}}],
                    },
                    {"role": "tool", "content": "42"},
                    {"role": "assistant", "content": "Rezultatul este 42."},
                ],
            },
            # Record with PII + decomposed cedilla
            {
                "id": "pii-1",
                "messages": [
                    {
                        "role": "user",
                        "content": f"{secret_phrase} s\u0327i CNP {secret_cnp} IBAN {secret_iban} mail {secret_email}",
                    },
                    {"role": "assistant", "content": "Nu procesăm date cu caracter personal."},
                ],
            },
        ],
    )
    write_jsonl(
        eval_path,
        [
            {
                "id": "eval-1",
                "messages": [
                    {"role": "user", "content": "Calculează 6 ori 7."},
                    {"role": "assistant", "content": "Este 42."},
                ],
            }
        ],
    )

    report = audit_sft_jsonl(train_path, eval_path, decontam_n=5, decontam_min_words=3)
    serialized = json.dumps(report, ensure_ascii=True)

    # Zero raw text or PII leakage in report JSON
    for secret in (secret_cnp, secret_iban, secret_email, secret_phrase):
        assert secret not in serialized

    assert report["splits"]["train"]["valid_conversations"] == 2
    assert report["splits"]["train"]["pii_counts"] == {"cnp": 1, "email": 1, "iban": 1, "phone_ro": 0}
    assert "ROMANIAN_CEDILLA_VARIANT" in report["summary"]["by_code"]
    assert "NON_NFC_TEXT" in report["summary"]["by_code"]
    assert "PII_CNP_DETECTED" in report["summary"]["by_code"]
    assert "PII_IBAN_DETECTED" in report["summary"]["by_code"]
    assert "PII_EMAIL_DETECTED" in report["summary"]["by_code"]
    assert report["summary"]["errors"] == 0  # PII is warning by default; eval has distinct prompt turns (no system/tool)

    # Strict 3-role mode rejects `tool` role and `tools`
    strict_report = audit_sft_jsonl(train_path, strict_three_role=True)
    assert "INVALID_ROLE" in strict_report["summary"]["by_code"]
    assert "TOOLS_NOT_ALLOWED_IN_THREE_ROLE_MODE" in strict_report["summary"]["by_code"]


# --- 8. prepare.py integration (full mask_pii, blind index, near_dedup) ----


def test_prepare_masks_full_pii_uses_blind_index_and_near_dedup(tmp_path: Path):
    eval_file = tmp_path / "g4_eval.jsonl"
    write_jsonl(
        eval_file,
        [{"question": "Care este capitala istorică a principatului medieval menționat în testul privat?"}],
    )
    blind_idx = BlindDecontamIndex(n=6, min_words=5)
    blind_idx.add_jsonl(eval_file, text_keys=["question"])
    blind_path = tmp_path / "g4.blind_index.json"
    blind_idx.save(blind_path)

    src_file = tmp_path / "sft.jsonl"
    write_jsonl(
        src_file,
        [
            {
                "id": "rec-pii",
                "source": "pilot",
                "license": "CC-BY-4.0",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Explică pe scurt procedura bancară pentru contul RO49 AAAA 1B31 0075 9384 0000 "
                            "al clientului ion@exemplu.ro cu telefon 0722 123 456."
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": "Nu includeți IBAN-ul, adresa de e-mail sau telefonul în cererile publice.",
                    },
                ],
            },
            # Near-duplicate of rec-pii (same topic, minor punctuation/tail tweak so prompt hash differs)
            {
                "id": "rec-near",
                "source": "pilot",
                "license": "CC-BY-4.0",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Explică pe scurt procedura bancară pentru contul RO49 AAAA 1B31 0075 9384 0000 "
                            "al clientului ion@exemplu.ro cu telefon 0722 123 456!"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": "Nu includeți IBAN-ul, adresa de e-mail sau telefonul în cererile publice niciodată.",
                    },
                ],
            },
            # Contaminated against blind index (diacritic-stripped!)
            {
                "id": "rec-blind-leak",
                "source": "pilot",
                "license": "CC-BY-4.0",
                "messages": [
                    {
                        "role": "user",
                        "content": "Care este capitala istorica a principatului medieval mentionat in testul privat?",
                    },
                    {"role": "assistant", "content": "Târgoviște."},
                ],
            },
        ],
    )

    recipe = validate_recipe(
        {
            "name": "full-quality-gate",
            "method": "sft",
            "output_dir": str(tmp_path / "out"),
            "model": {"base": "placeholder", "max_seq_len": 1024},
            "sources": [{"name": "pilot", "path": str(src_file), "format": "messages", "licence": "CC-BY-4.0", "verified": True}],
            "prepare": {
                "blind_decontam_paths": [str(blind_path)],
                "mask_pii_mode": "all",
                "strict_json": True,
                "near_dedup": {"enabled": True, "action": "drop", "threshold": 0.75, "shingle_n": 4},
                "val_ratio": 0.0,
            },
        }
    )

    summary = prepare_dataset(recipe, strict_release=True)
    assert summary["train_count"] == 1
    assert summary["counters"]["ibans_masked"] == 2
    assert summary["counters"]["emails_masked"] == 2
    assert summary["counters"]["phones_masked"] == 2
    assert summary["counters"]["pii_masked"] == 6
    assert summary["counters"]["dropped_near_duplicate"] == 1
    assert summary["counters"]["dropped_decontam_blind"] == 1

    kept = next(iter_jsonl(Path(summary["outputs"]["train"])))
    user_msg = kept["messages"][0]["content"]
    assert IBAN_PLACEHOLDER in user_msg
    assert EMAIL_PLACEHOLDER in user_msg
    assert PHONE_PLACEHOLDER in user_msg
    assert "ion@exemplu.ro" not in user_msg


# --- 9. CLI smoke tests ----------------------------------------------------


def test_audit_and_build_decontam_index_clis(tmp_path: Path):
    eval_path = ROOT / "tests/fixtures/posttrain/eval_decontam.jsonl"
    blind_out = tmp_path / "eval.blind_index.json"
    rc_idx = build_index_cli_main(
        [
            "--input",
            str(eval_path),
            "--text-keys",
            "question",
            "answer",
            "--n",
            "5",
            "--min-words",
            "4",
            "--out",
            str(blind_out),
        ]
    )
    assert rc_idx == 0
    assert blind_out.is_file()

    # Audit smoke fixture against blind index -> catches contaminated item -> exit 1
    report_out = tmp_path / "report.json"
    rc_audit = audit_cli_main(
        [
            str(ROOT / "tests/fixtures/posttrain/sft_sample.jsonl"),
            "--blind-index",
            str(blind_out),
            "--near-dedup",
            "--out",
            str(report_out),
        ]
    )
    assert rc_audit == 1
    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["splits"]["train"]["blind_overlap_records"] == 1
    assert report["splits"]["train"]["pii_counts"]["cnp"] == 1

    # Refuses overwriting input file -> exit 2
    rc_overwrite = audit_cli_main([str(eval_path), "--out", str(eval_path)])
    assert rc_overwrite == 2


def test_audit_scans_tool_calls_and_counts_reasoning_cedillas_and_supports_cli_flags(tmp_path: Path):
    train_path = tmp_path / "tools_audit.jsonl"
    write_jsonl(
        train_path,
        [
            {
                "id": "t1",
                "messages": [
                    {"role": "user", "content": "Verifica datele pentru client."},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Caut şcoala.",
                        "tool_calls": [
                            {
                                "name": "lookup",
                                "arguments": {"email": "test@exemplu.ro", "note": "ţăran"},
                            }
                        ],
                    },
                    {"role": "tool", "content": "OK"},
                    {"role": "assistant", "content": "Rezultatul este gata."},
                ],
            }
        ],
    )
    report = audit_sft_jsonl(train_path, min_diacritic_rate=None)
    assert report["splits"]["train"]["pii_counts"]["email"] == 1
    assert report["splits"]["train"]["romanian_cedilla_chars"] == 2
    assert "PII_EMAIL_DETECTED" in report["summary"]["by_code"]
    assert "ROMANIAN_CEDILLA_VARIANT" in report["summary"]["by_code"]

    # BlindDecontamIndex flattens list fields (choices) and indexes components independently
    mc_eval = tmp_path / "mc_eval.jsonl"
    write_jsonl(
        mc_eval,
        [
            {
                "question": "Care este capitala istorică a principatului medieval?",
                "choices": [
                    "Orașul istoric Târgoviște din județul Dâmbovița",
                    "Cluj",
                ],
            }
        ],
    )
    idx = BlindDecontamIndex(n=10, min_words=5, salt="salt-123")
    idx.add_jsonl(mc_eval, text_keys=["question", "choices"])
    assert idx.check_text("Orașul istoric Târgoviște din județul Dâmbovița")
    assert idx.check_text("Care este capitala istorică a principatului medieval?")
    b_path = tmp_path / "salted.blind_index.json"
    idx.save(b_path)

    # CLI --blind-salt and --min-diacritic-rate / --min-diacritic-letters
    out_rep = tmp_path / "cli_rep.json"
    rc = audit_cli_main(
        [
            str(train_path),
            "--blind-index",
            str(b_path),
            "--blind-salt",
            "salt-123",
            "--min-diacritic-rate",
            "-1",
            "--min-diacritic-letters",
            "50",
            "--out",
            str(out_rep),
        ]
    )
    assert rc == 0
    cli_report = json.loads(out_rep.read_text(encoding="utf-8"))
    assert "LOW_DIACRITIC_RATE" not in cli_report["summary"]["by_code"]
