"""Offline tests (unit, property, mock-OpenAI, and smoke E2E) for the post-training pipeline."""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from posttrain.pipeline import run_pipeline
from rai.posttrain.config import ConfigError, load_recipe, validate_recipe
from rai.posttrain.generate import generate_dpo_candidates, generate_sft_from_seeds
from rai.posttrain.ingest import ingest_source, map_row
from rai.posttrain.judge import build_dpo_pairs, deterministic_issues, filter_sft_records
from rai.posttrain.prepare import LicenceGateError, fold_diacritics, prepare_dataset
from rai.posttrain.schema import SchemaError, iter_jsonl, validate_dpo_record, validate_sft_record, write_jsonl
from rai.posttrain.train import IGNORE_INDEX, build_assistant_loss_mask
from rai.text import CEDILLA_TO_COMMA, CNP_PLACEHOLDER, is_valid_cnp

ROOT = Path(__file__).resolve().parents[2]


def _make_valid_cnp(sex: int, yy: int, mm: int, dd: int, jj: int, nnn: int) -> str:
    prefix = f"{sex}{yy:02d}{mm:02d}{dd:02d}{jj:02d}{nnn:03d}"
    key = "279146358279"
    check = sum(int(d) * int(k) for d, k in zip(prefix, key, strict=True)) % 11
    return prefix + str(1 if check == 10 else check)


def _install_mock_openai(monkeypatch, mode: str) -> list[dict]:
    """Patch `urllib.request.urlopen` with an in-process OpenAI-compatible mock (zero sockets)."""
    calls: list[dict] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 120.0):
        assert req.full_url.endswith("/v1/chat/completions")
        body = json.loads((req.data or b"{}").decode("utf-8"))
        calls.append(body)

        temp = float(body.get("temperature", 0.5))
        if mode == "sft_json":
            content = json.dumps(
                {
                    "user": "Explică ideea principală din textul dat.",
                    "assistant": "Textul prezintă informații esențiale despre știință și educație în limba română.",
                },
                ensure_ascii=False,
            )
        elif mode == "dpo_candidates":
            if temp < 0.5:
                content = "Răspuns clar, corect și bine structurat în limba română, cu diacritice corecte."
            else:
                content = " ".join(["repetiție inutilă fără sens clar"] * 12)
        elif mode == "judge":
            user_text = body["messages"][-1]["content"]
            score = 0.9 if "bine structurat" in user_text or "știință" in user_text else 0.2
            content = json.dumps({"score": score, "reason": "mock judge"})
        else:
            content = "ok"

        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
        }
        return io.BytesIO(json.dumps(resp).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls


# --- Schema & Ingest tests -------------------------------------------------


def test_schema_validation_sft_and_dpo():
    sft = validate_sft_record(
        {
            "messages": [
                {"role": "user", "content": "Salut!"},
                {"role": "assistant", "content": "Bună ziua!"},
            ],
            "source": "unit",
            "licence": "apache-2.0",
        }
    )
    assert sft["id"].startswith("sft-")

    with pytest.raises(SchemaError):
        validate_sft_record({"messages": [{"role": "user", "content": "no reply"}], "source": "x", "licence": "mit"})

    dpo = validate_dpo_record(
        {
            "prompt": [{"role": "user", "content": "Întrebare"}],
            "chosen": [{"role": "assistant", "content": "Răspuns bun"}],
            "rejected": [{"role": "assistant", "content": "Răspuns slab"}],
            "source": "unit",
            "licence": "apache-2.0",
        }
    )
    assert dpo["id"].startswith("dpo-")

    with pytest.raises(SchemaError):
        validate_dpo_record(
            {
                "prompt": [{"role": "user", "content": "Q"}],
                "chosen": [{"role": "assistant", "content": "same"}],
                "rejected": [{"role": "assistant", "content": "same"}],
                "source": "x",
                "licence": "mit",
            }
        )


def test_ingest_adapters_all_formats(tmp_path: Path):
    # ShareGPT
    sg = map_row(
        {"conversations": [{"from": "human", "value": "Salut"}, {"from": "gpt", "value": "Bună!"}]},
        method="sft",
        fmt="sharegpt",
        source="sg",
        licence="apache-2.0",
    )
    assert [m["role"] for m in sg["messages"]] == ["user", "assistant"]

    # Alpaca
    alp = map_row(
        {"instruction": "Traduceți", "input": "Hello", "output": "Salut"},
        method="sft",
        fmt="alpaca",
        source="alp",
        licence="mit",
    )
    assert "Hello" in alp["messages"][0]["content"]

    # QA with custom column_map (matches sdg_hub / synthetic-data-kit / DataDesigner)
    qa = map_row(
        {"doc": "Context util", "qry": "Întrebare?", "ans": "Răspuns."},
        method="sft",
        fmt="qa",
        source="sdg",
        licence="apache-2.0",
        column_map={"context": "doc", "question": "qry", "answer": "ans"},
    )
    assert "Context util" in qa["messages"][0]["content"]

    # DPO strings (matches distilabel / curator / CuratorKIT)
    dpo = map_row(
        {"prompt": "Scrie un rezumat.", "chosen": "Rezumat bun.", "rejected": "Rezumat greșit."},
        method="dpo",
        fmt="dpo_strings",
        source="dist",
        licence="apache-2.0",
    )
    assert dpo["chosen"][0]["role"] == "assistant"

    # Parquet ingestion
    pq_path = tmp_path / "external.parquet"
    tbl = pa.table({"question": ["Întrebare 1", "Întrebare 2"], "answer": ["Răspuns 1", "Răspuns 2"]})
    pq.write_table(tbl, pq_path)
    recs, stats = ingest_source(
        {"name": "pq_src", "path": str(pq_path), "format": "qa", "licence": "apache-2.0"},
        method="sft",
    )
    assert stats["kept"] == 2
    assert len(recs) == 2


# --- Generator & Judge tests against local mock OpenAI server --------------


def test_generate_sft_resumable_and_filter(tmp_path: Path, monkeypatch):
    seeds = tmp_path / "seeds.jsonl"
    write_jsonl(
        seeds,
        [
            {"text": "România are o istorie bogată în știință și inginerie."},
            {"text": "Educația digitală ajută elevii să înțeleagă algoritmii moderni."},
        ],
    )
    calls = _install_mock_openai(monkeypatch, "sft_json")
    out_path = tmp_path / "gen.jsonl"
    gen_cfg = {
        "mode": "sft_from_seeds",
        "source_name": "mock_synth",
        "licence": "apache-2.0",
        "seed_paths": [str(seeds)],
        "max_seeds": 2,
        "concurrency": 2,
        "endpoint": {"base_url": "http://mock.local/v1", "model": "mock-teacher", "max_retries": 1},
        "tasks": [{"name": "qa", "prompt_template": "Pasaj:\n{passage}"}],
    }
    stats1 = generate_sft_from_seeds(gen_cfg, out_path, seed=42)
    assert stats1["generated"] == 2
    assert len(calls) == 2

    # Second call must resume and skip both already-generated IDs.
    stats2 = generate_sft_from_seeds(gen_cfg, out_path, seed=42)
    assert stats2["skipped_existing"] == 2
    assert stats2["generated"] == 0
    assert len(calls) == 2

    # Deterministic + LLM judge filter
    _install_mock_openai(monkeypatch, "judge")
    filtered = tmp_path / "filtered.jsonl"
    f_stats = filter_sft_records(
        out_path,
        filtered,
        {"min_score": 0.7, "endpoint": {"base_url": "http://mock.local/v1", "model": "mock-judge"}},
    )
    assert f_stats["kept"] == 2


def test_dpo_candidate_generation_and_pairing_with_length_guard(tmp_path: Path, monkeypatch):
    prompts = tmp_path / "prompts.jsonl"
    write_jsonl(
        prompts,
        [
            {"id": "p1", "prompt": [{"role": "user", "content": "Explică gravitația."}]},
            {"id": "p2", "prompt": [{"role": "user", "content": "Explică fotosinteza."}]},
        ],
    )
    _install_mock_openai(monkeypatch, "dpo_candidates")
    cand_path = tmp_path / "cands.jsonl"
    g_stats = generate_dpo_candidates(
        {
            "mode": "dpo_candidates",
            "source_name": "on_policy",
            "licence": "apache-2.0",
            "prompt_path": str(prompts),
            "n_samples": 2,
            "temperatures": [0.2, 0.9],
            "concurrency": 2,
            "endpoint": {"base_url": "http://mock.local/v1", "model": "mock-sft", "max_retries": 1},
        },
        cand_path,
    )
    assert g_stats["generated"] == 4

    pairs_path = tmp_path / "pairs.jsonl"
    p_stats = build_dpo_pairs(
        cand_path,
        pairs_path,
        {"min_chosen_score": 0.6, "min_margin": 0.3, "max_length_ratio": 3.0},
    )
    assert p_stats["pairs_built"] == 2
    pairs = list(iter_jsonl(pairs_path))
    assert all("bine structurat" in p["chosen"][0]["content"] for p in pairs)
    assert all("repetition_loop" in p["meta"]["rejected_issues"] for p in pairs)

    # Length-bias guard drops extreme length disparities.
    biased_cands = tmp_path / "biased.jsonl"
    write_jsonl(
        biased_cands,
        [
            {
                "id": "b1",
                "prompt_id": "pb",
                "prompt": [{"role": "user", "content": "Salut"}],
                "response": (
                    "Salut! Îți pot oferi o explicație completă despre istoria limbii române, "
                    "structurile gramaticale moderne, folosirea corectă a diacriticelor cu virgulă "
                    "dedesubt și diferențele dintre registrul formal și cel colocvial în documentele oficiale."
                ),
                "source": "s",
                "licence": "apache-2.0",
            },
            {
                "id": "b2",
                "prompt_id": "pb",
                "prompt": [{"role": "user", "content": "Salut"}],
                "response": "Scurt <|im_start|>",
                "source": "s",
                "licence": "apache-2.0",
            },
        ],
    )
    biased_out = tmp_path / "biased_pairs.jsonl"
    b_stats = build_dpo_pairs(biased_cands, biased_out, {"max_length_ratio": 2.0})
    assert b_stats["pairs_built"] == 0
    assert b_stats["skipped_length_bias"] == 1


def test_deterministic_issues_flags_problems():
    assert "empty" in deterministic_issues("   ")
    assert "dangling_special_token" in deterministic_issues("Bună ziua <|im_start|> user")
    assert "unbalanced_tool_call" in deterministic_issues("Apelez <tool_call>{}")
    assert "invalid_json" in deterministic_issues("not json at all here", expect_json=True)
    assert "low_diacritic_rate" in deterministic_issues(
        "Aceasta este o propozitie lunga in limba romana scrisa complet fara nicio diacritica deloc.",
        {"min_diacritic_rate": 0.03, "min_diacritic_letters": 40},
    )


# --- Prepare gate & property tests -----------------------------------------


def test_prepare_licence_gate_and_diacritic_folded_decontam(tmp_path: Path):
    sft_in = tmp_path / "in.jsonl"
    eval_in = tmp_path / "eval.jsonl"
    write_jsonl(
        eval_in,
        [{"question": "Care este cel mai înalt vârf muntos din România și ce altitudine are?"}],
    )
    write_jsonl(
        sft_in,
        [
            # Diacritic-stripped copy of the benchmark item -> must be caught by folded channel.
            {
                "id": "leaked",
                "messages": [
                    {"role": "user", "content": "Care este cel mai inalt varf muntos din Romania si ce altitudine are?"},
                    {"role": "assistant", "content": "Vârful Moldoveanu, 2544 m."},
                ],
                "source": "s1",
                "licence": "apache-2.0",
            },
            # Clean item
            {
                "id": "clean",
                "messages": [
                    {"role": "user", "content": "Ce este o stea?"},
                    {"role": "assistant", "content": "O stea este un corp ceresc luminos alcătuit din plasmă."},
                ],
                "source": "s1",
                "licence": "apache-2.0",
            },
        ],
    )

    recipe = validate_recipe(
        {
            "name": "decontam-test",
            "method": "sft",
            "output_dir": str(tmp_path / "out"),
            "model": {"base": "placeholder", "max_seq_len": 512},
            "sources": [{"name": "s1", "path": str(sft_in), "licence": "apache-2.0", "verified": False}],
            "prepare": {
                "decontam_paths": [str(eval_in)],
                "decontam_text_keys": ["question"],
                "decontam_ngram": 5,
                "val_ratio": 0.0,
            },
        }
    )

    with pytest.raises(LicenceGateError):
        prepare_dataset(recipe, strict_release=True)

    summary = prepare_dataset(recipe, strict_release=False)
    assert summary["counters"]["dropped_decontam_folded"] == 1
    assert summary["train_count"] == 1
    assert fold_diacritics("Școală țară") == "Scoala tara"


@settings(max_examples=25, deadline=None)
@given(
    sex=st.integers(min_value=1, max_value=8),
    yy=st.integers(min_value=0, max_value=99),
    mm=st.integers(min_value=1, max_value=12),
    dd=st.integers(min_value=1, max_value=28),
    jj=st.integers(min_value=1, max_value=52),
    nnn=st.integers(min_value=1, max_value=999),
)
def test_property_prepare_masks_every_cnp_and_cedilla(tmp_path_factory, sex, yy, mm, dd, jj, nnn):
    cnp = _make_valid_cnp(sex, yy, mm, dd, jj, nnn)
    assert is_valid_cnp(cnp)

    tmp = tmp_path_factory.mktemp("prop")
    src = tmp / "src.jsonl"
    write_jsonl(
        src,
        [
            {
                "id": "p1",
                "messages": [
                    {"role": "user", "content": f"Şcoala a înregistrat codul {cnp} pentru ţăran."},
                    {"role": "assistant", "content": f"Am mascat Şi Ţi referinţa {cnp}."},
                ],
                "source": "prop",
                "licence": "apache-2.0",
            }
        ],
    )
    recipe = validate_recipe(
        {
            "name": "prop",
            "method": "sft",
            "output_dir": str(tmp / "out"),
            "model": {"base": "placeholder", "max_seq_len": 512},
            "sources": [{"name": "prop", "path": str(src), "licence": "apache-2.0", "verified": True}],
            "prepare": {"val_ratio": 0.0},
        }
    )
    summary = prepare_dataset(recipe, strict_release=True)
    assert summary["counters"]["cnps_masked"] == 2
    assert summary["counters"]["cedillas_normalized"] >= 4

    out_rec = next(iter_jsonl(Path(summary["outputs"]["train"])))
    for msg in out_rec["messages"]:
        assert cnp not in msg["content"]
        assert CNP_PLACEHOLDER in msg["content"]
        assert not any(ch in msg["content"] for ch in CEDILLA_TO_COMMA)


# --- Assistant-only loss masking & Smoke E2E -------------------------------


def test_build_assistant_loss_mask():
    # Tokens: [IM_START=3, user=10, nl=11, hi=12, IM_END=4, IM_START=3, asst=20, nl=11, ok=30, dot=31, IM_END=4]
    ids = [3, 10, 11, 12, 4, 3, 20, 11, 30, 31, 4, 3, 10, 11, 13, 4, 3, 20, 11, 32, 4]
    labels = build_assistant_loss_mask(ids, response_prefix_ids=[3, 20, 11], end_turn_id=4)
    assert labels == [
        IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX,
        IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 30, 31, 4,
        IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX,
        IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 32, 4,
    ]


def test_config_validation_rejects_bad_method():
    with pytest.raises(ConfigError):
        validate_recipe({"name": "bad", "method": "ppo", "output_dir": "x"})


def test_end_to_end_smoke_pipeline(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg_path = ROOT / "configs/posttrain/smoke.yaml"
    recipe = load_recipe(cfg_path)
    # Redirect output_dir to tmp_path so tests never pollute outputs/.
    tmp_cfg = tmp_path / "smoke.yaml"
    import yaml

    recipe["output_dir"] = str(tmp_path / "smoke_out")
    tmp_cfg.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")

    result = run_pipeline(tmp_cfg, dry_run=True)
    assert result["stages_executed"] == ["prepare", "train"]

    prep = result["outputs"]["prepare"]
    assert prep["counters"]["dropped_decontam_exact"] == 1
    assert prep["counters"]["cnps_masked"] == 1
    assert prep["counters"]["cedillas_normalized"] >= 3
    assert prep["train_count"] + prep["val_count"] == 7

    train_plan = result["outputs"]["train"]
    assert train_plan["dry_run"] is True
    assert train_plan["assistant_only_loss_mode"] == "trl_generation_tag"
    assert train_plan["train_examples"] == prep["train_count"]
    assert (tmp_path / "smoke_out" / "pipeline_manifest.json").is_file()
    assert (tmp_path / "smoke_out" / "prepared" / "manifest.json").is_file()
    assert (tmp_path / "smoke_out" / "train_dry_run_manifest.json").is_file()


def test_pipeline_dry_run_skips_live_generate_and_judge(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg_path = ROOT / "configs/posttrain/smoke.yaml"
    recipe = load_recipe(cfg_path)
    recipe["output_dir"] = str(tmp_path / "dry_gen_out")
    recipe["generate"] = {
        "mode": "sft_from_seeds",
        "licence": "apache-2.0",
        "seed_paths": ["nonexistent/*.jsonl"],
        "endpoint": {"base_url": "http://127.0.0.1:1", "model": "mock-teacher"},
        "tasks": [{"name": "qa", "prompt_template": "{passage}"}],
    }
    recipe["judge"] = {
        "mode": "filter_sft",
        "endpoint": {"base_url": "http://127.0.0.1:1", "model": "mock-judge"},
    }
    tmp_cfg = tmp_path / "dry_gen.yaml"
    import yaml

    tmp_cfg.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")

    result = run_pipeline(tmp_cfg, dry_run=True)
    assert result["stages_executed"] == ["generate", "judge", "prepare", "train"]
    assert result["outputs"]["generate"]["skipped"] is True
    assert result["outputs"]["judge"]["skipped"] is True
    assert result["outputs"]["train"]["dry_run"] is True


def test_interop_sft_quality_toolkit_pilot_schema(tmp_path: Path):
    """Verify round-trip compatibility with Romanian-AI-Initiative/sft-quality-toolkit schema."""
    cnp = _make_valid_cnp(1, 90, 1, 1, 40, 1)
    pilot_file = tmp_path / "pilot_sft.jsonl"
    records = [
        # 1. Valid accepted human-authored record (US `license`, cedillas, CNP).
        {
            "schema_version": "0.1-draft",
            "id": "pilot-0001",
            "language": "ro",
            "domain": "education",
            "source": "rai_pilot_human",
            "license": "CC-BY-4.0",
            "author": "annotator-01",
            "creation_method": "human",
            "requires_specialist": False,
            "review_status": "accepted",
            "reviews": [{"reviewer_id": "rev-02", "scores": {"naturalness": 5}}],
            "messages": [
                {"role": "user", "content": f"Explică pe scurt ce este o şcoală (ref {cnp})."},
                {"role": "assistant", "content": "O şcoală este o instituţie de învăţământ."},
            ],
        },
        # 2. Pending review -> must be dropped under strict_release.
        {
            "schema_version": "0.1-draft",
            "id": "pilot-0002",
            "language": "ro",
            "domain": "education",
            "source": "rai_pilot_human",
            "license": "CC-BY-4.0",
            "author": "annotator-02",
            "creation_method": "human",
            "review_status": "pending",
            "reviews": [],
            "messages": [
                {"role": "user", "content": "Câte minute are o oră?"},
                {"role": "assistant", "content": "O oră are 60 de minute."},
            ],
        },
        # 3. Null license -> must be rejected at ingest even if source has fallback licence.
        {
            "schema_version": "0.1-draft",
            "id": "pilot-0003",
            "source": "rai_pilot_human",
            "license": None,
            "review_status": "accepted",
            "messages": [
                {"role": "user", "content": "Salut!"},
                {"role": "assistant", "content": "Bună ziua!"},
            ],
        },
        # 4. Software fixture -> must be dropped under strict_release.
        {
            "schema_version": "0.1-draft",
            "id": "fixture-0001",
            "source": "synthetic_software_fixture",
            "license": "CC0-1.0",
            "creation_method": "synthetic_software_fixture",
            "review_status": "accepted",
            "messages": [
                {"role": "user", "content": "Test fixture"},
                {"role": "assistant", "content": "Răspuns fixture"},
            ],
        },
    ]
    write_jsonl(pilot_file, records)

    recipe = validate_recipe(
        {
            "name": "pilot-interop",
            "method": "sft",
            "output_dir": str(tmp_path / "out"),
            "model": {"base": "placeholder", "max_seq_len": 1024},
            "sources": [
                {
                    "name": "rai_pilot",
                    "path": str(pilot_file),
                    "format": "messages",
                    "licence": "CC-BY-4.0",
                    "verified": True,
                }
            ],
            "prepare": {"val_ratio": 0.0, "strict_release": True},
        }
    )

    summary = prepare_dataset(recipe, strict_release=True)
    assert summary["train_count"] == 1
    assert summary["counters"]["dropped_schema"] == 1  # null license
    assert summary["counters"]["dropped_review_status"] == 1  # pending
    assert summary["counters"]["dropped_fixture"] == 1  # synthetic_software_fixture
    assert summary["counters"]["cnps_masked"] == 1
    assert summary["counters"]["cedillas_normalized"] >= 3

    kept = next(iter_jsonl(Path(summary["outputs"]["train"])))
    assert kept["id"] == "pilot-0001"
    assert kept["licence"] == "CC-BY-4.0"
    assert kept["meta"]["domain"] == "education"
    assert kept["meta"]["author"] == "annotator-01"
    assert kept["meta"]["review_status"] == "accepted"
    assert cnp not in kept["messages"][0]["content"]
    assert "școală" in kept["messages"][1]["content"]


def test_prepare_repeat_splits_before_upsampling_no_train_val_leakage(tmp_path: Path):
    src_file = tmp_path / "sft.jsonl"
    rows = [
        {
            "id": f"rec-{i}",
            "messages": [
                {"role": "user", "content": f"Întrebare unică numărul {i} despre știință."},
                {"role": "assistant", "content": f"Răspuns unic numărul {i} cu diacritice corecte."},
            ],
            "source": "s1",
            "licence": "apache-2.0",
        }
        for i in range(10)
    ]
    write_jsonl(src_file, rows)
    recipe = validate_recipe(
        {
            "name": "repeat-split-test",
            "method": "sft",
            "output_dir": str(tmp_path / "out"),
            "model": {"base": "placeholder", "max_seq_len": 512},
            "sources": [{"name": "s1", "path": str(src_file), "licence": "apache-2.0", "verified": True, "repeat": 3}],
            "prepare": {"val_ratio": 0.2, "dedup_prompts": True},
        }
    )
    summary = prepare_dataset(recipe, strict_release=True)
    train_recs = list(iter_jsonl(Path(summary["outputs"]["train"])))
    val_recs = list(iter_jsonl(Path(summary["outputs"]["val"])))

    assert len(val_recs) == 2
    assert len(train_recs) == 8 * 3  # repeat applied ONLY to train_records
    train_prompts = {r["messages"][0]["content"] for r in train_recs}
    val_prompts = {r["messages"][0]["content"] for r in val_recs}
    assert train_prompts.isdisjoint(val_prompts)
    # Val records must never have -rN repeat suffixes
    assert all("-r" not in r["id"] for r in val_recs)


def test_strict_release_guards_specialist_pii_off_and_unknown_licence(tmp_path: Path):
    src_file = tmp_path / "sft.jsonl"
    write_jsonl(
        src_file,
        [
            # requires_specialist=True with specialist_approved omitted (None) -> must be dropped
            {
                "id": "spec-missing",
                "source": "pilot",
                "licence": "CC-BY-4.0",
                "messages": [
                    {"role": "user", "content": "Întrebare medicală?"},
                    {"role": "assistant", "content": "Răspuns medical."},
                ],
                "meta": {"requires_specialist": True, "review_status": "accepted"},
            },
            # Valid approved record
            {
                "id": "spec-ok",
                "source": "pilot",
                "licence": "CC-BY-4.0",
                "messages": [
                    {"role": "user", "content": "Întrebare medicală aprobată?"},
                    {"role": "assistant", "content": "Răspuns medical aprobat."},
                ],
                "meta": {"requires_specialist": True, "specialist_approved": True, "review_status": "accepted"},
            },
        ],
    )

    # mask_pii_mode='off' rejected under strict_release
    bad_pii = validate_recipe(
        {
            "name": "bad-pii",
            "method": "sft",
            "output_dir": str(tmp_path / "out_pii"),
            "model": {"base": "placeholder", "max_seq_len": 512},
            "sources": [{"name": "pilot", "path": str(src_file), "licence": "CC-BY-4.0", "verified": True}],
            "prepare": {"mask_pii_mode": "off", "val_ratio": 0.0},
        }
    )
    with pytest.raises(ValueError, match="mask_pii_mode='off'"):
        prepare_dataset(bad_pii, strict_release=True)

    # specialist_approved=None dropped under strict_release
    ok_recipe = validate_recipe(
        {
            "name": "spec-gate",
            "method": "sft",
            "output_dir": str(tmp_path / "out_spec"),
            "model": {"base": "placeholder", "max_seq_len": 512},
            "sources": [{"name": "pilot", "path": str(src_file), "licence": "CC-BY-4.0", "verified": True}],
            "prepare": {"val_ratio": 0.0},
        }
    )
    summary = prepare_dataset(ok_recipe, strict_release=True)
    assert summary["train_count"] == 1
    assert summary["counters"]["dropped_review_status"] == 1

    # Record-level "unknown" licence rejected under strict_release
    unk_file = tmp_path / "unk.jsonl"
    write_jsonl(
        unk_file,
        [
            {
                "id": "unk-1",
                "source": "pilot",
                "licence": "unknown",
                "messages": [
                    {"role": "user", "content": "Salut"},
                    {"role": "assistant", "content": "Bună ziua!"},
                ],
            }
        ],
    )
    unk_recipe = validate_recipe(
        {
            "name": "unk-lic",
            "method": "sft",
            "output_dir": str(tmp_path / "out_unk"),
            "model": {"base": "placeholder", "max_seq_len": 512},
            "sources": [{"name": "pilot", "path": str(unk_file), "licence": "CC-BY-4.0", "verified": True}],
            "prepare": {"val_ratio": 0.0},
        }
    )
    with pytest.raises(LicenceGateError, match="disallowed licence"):
        prepare_dataset(unk_recipe, strict_release=True)


def test_prepare_masks_pii_and_decontams_reasoning_and_tool_calls(tmp_path: Path):
    cnp = _make_valid_cnp(1, 90, 1, 1, 40, 1)
    eval_file = tmp_path / "eval.jsonl"
    write_jsonl(
        eval_file,
        [{"question": "fraza secreta din evaluare care nu trebuie sa apara in tool call"}],
    )
    src_file = tmp_path / "tools.jsonl"
    write_jsonl(
        src_file,
        [
            # Clean except PII + cedilla inside tool_calls and reasoning_content
            {
                "id": "tool-pii",
                "source": "s1",
                "licence": "apache-2.0",
                "messages": [
                    {"role": "user", "content": "Caută persoana."},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": f"Verific şcoala pentru {cnp}",
                        "tool_calls": [{"name": "lookup", "arguments": {"cnp": cnp, "note": "ţăran"}}],
                    },
                    {"role": "tool", "content": "Găsit."},
                    {"role": "assistant", "content": "Am finalizat verificarea."},
                ],
            },
            # Decontam leak hidden inside tool_calls
            {
                "id": "tool-leak",
                "source": "s1",
                "licence": "apache-2.0",
                "messages": [
                    {"role": "user", "content": "Apelează un instrument."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "name": "search",
                                "arguments": {"q": "fraza secreta din evaluare care nu trebuie sa apara in tool call"},
                            }
                        ],
                    },
                    {"role": "tool", "content": "ok"},
                    {"role": "assistant", "content": "Gata."},
                ],
            },
        ],
    )
    recipe = validate_recipe(
        {
            "name": "tool-pii-decontam",
            "method": "sft",
            "output_dir": str(tmp_path / "out"),
            "model": {"base": "placeholder", "max_seq_len": 1024},
            "sources": [{"name": "s1", "path": str(src_file), "licence": "apache-2.0", "verified": True}],
            "prepare": {
                "decontam_paths": [str(eval_file)],
                "decontam_text_keys": ["question"],
                "decontam_ngram": 6,
                "val_ratio": 0.0,
            },
        }
    )
    summary = prepare_dataset(recipe, strict_release=True)
    assert summary["train_count"] == 1
    assert summary["counters"]["dropped_decontam_exact"] == 1
    assert summary["counters"]["cnps_masked"] == 2
    assert summary["counters"]["cedillas_normalized"] >= 2

    kept = next(iter_jsonl(Path(summary["outputs"]["train"])))
    asst = kept["messages"][1]
    assert cnp not in asst["reasoning_content"]
    assert cnp not in json.dumps(asst["tool_calls"])
    assert "școala" in asst["reasoning_content"]
    assert asst["tool_calls"][0]["arguments"]["note"] == "țăran"


def test_prepare_dpo_blind_decontam_checks_messages_and_salt(tmp_path: Path):
    from rai.posttrain.quality import BlindDecontamIndex

    salt = "secret-g4-salt"
    idx = BlindDecontamIndex(n=10, min_words=6, salt=salt)
    idx.add_conversation(
        [
            {"role": "user", "content": "Întrebare scurtă?"},
            {"role": "assistant", "content": "Răspuns privat."},
        ]
    )
    blind_path = tmp_path / "dpo.blind_index.json"
    idx.save(blind_path)

    dpo_file = tmp_path / "dpo.jsonl"
    write_jsonl(
        dpo_file,
        [
            # Short prompt+chosen matches Tier 2 normalized_prompt (would be missed by check_text alone!)
            {
                "id": "dpo-leaked",
                "prompt": [{"role": "user", "content": "  întrebare   scurtă? "}],
                "chosen": [{"role": "assistant", "content": "Alt răspuns."}],
                "rejected": [{"role": "assistant", "content": "Răspuns slab."}],
                "source": "s1",
                "licence": "apache-2.0",
            },
            {
                "id": "dpo-clean",
                "prompt": [{"role": "user", "content": "Altă întrebare complet diferită?"}],
                "chosen": [{"role": "assistant", "content": "Răspuns bun și clar."}],
                "rejected": [{"role": "assistant", "content": "Răspuns greșit."}],
                "source": "s1",
                "licence": "apache-2.0",
            },
        ],
    )
    recipe = validate_recipe(
        {
            "name": "dpo-blind",
            "method": "dpo",
            "output_dir": str(tmp_path / "out"),
            "model": {"base": "placeholder", "max_seq_len": 512},
            "sources": [{"name": "s1", "path": str(dpo_file), "licence": "apache-2.0", "verified": True}],
            "prepare": {
                "blind_decontam_paths": [str(blind_path)],
                "blind_decontam_salt": salt,
                "val_ratio": 0.0,
            },
        }
    )
    summary = prepare_dataset(recipe, strict_release=True)
    assert summary["counters"]["dropped_decontam_blind"] == 1
    assert summary["train_count"] == 1


def test_collator_mask_fails_closed_and_projects_columns(tmp_path: Path):
    from rai.posttrain.train import build_assistant_mask_collator, project_training_columns

    class BadTok:
        unk_token_id = 0

        def encode(self, _text, add_special_tokens=False):
            return [3, 20, 11]

        def convert_tokens_to_ids(self, _tok):
            return 0  # unk_token_id -> must raise ValueError!

    with pytest.raises(ValueError, match="missing"):
        build_assistant_mask_collator(BadTok(), lambda x: x)

    class GoodTok:
        unk_token_id = 0

        def encode(self, _text, add_special_tokens=False):
            return [3, 20, 11]

        def convert_tokens_to_ids(self, _tok):
            return 4

    collator = build_assistant_mask_collator(GoodTok(), lambda x: x)
    # Example with no assistant turn -> 0 unmasked tokens -> must raise ValueError
    with pytest.raises(ValueError, match="0 unmasked label tokens"):
        collator([{"input_ids": [3, 10, 11, 12, 4]}])

    # Valid example passes and masks non-assistant tokens
    out = collator([{"input_ids": [3, 10, 11, 12, 4, 3, 20, 11, 30, 4]}])
    assert out[0]["labels"][-2:] == [30, 4]

    # Column projection strips heterogeneous meta
    raw_sft = tmp_path / "raw_sft.jsonl"
    write_jsonl(
        raw_sft,
        [
            {"id": "1", "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "meta": {"x": 1}},
            {"id": "2", "messages": [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}], "meta": {"x": "str"}},
        ],
    )
    proj = project_training_columns(raw_sft, tmp_path / "proj.jsonl", "sft")
    proj_rows = list(iter_jsonl(proj))
    assert all(list(r.keys()) == ["messages"] for r in proj_rows)


def test_p2_dangling_im_end_and_unused_source_weight():
    assert "dangling_special_token" in deterministic_issues("Bună ziua <|im_end|> extra")

    with pytest.warns(UserWarning, match="weight is unused"):
        recipe = validate_recipe(
            {
                "name": "warn-weight",
                "method": "sft",
                "output_dir": "out",
                "sources": [{"name": "s1", "path": "a.jsonl", "licence": "mit", "weight": 2.5}],
            }
        )
    assert "weight" not in recipe["sources"][0]
