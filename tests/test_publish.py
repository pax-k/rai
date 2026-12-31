"""Offline unit tests for src/rai/cards.py, tools/publish.py, and release licences."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import huggingface_hub
import pytest
import yaml
from tokenizers import pre_tokenizers, trainers

from rai.cards import resolve_tokenizer_repo, tokenizer_card
from rai.io import iter_texts
from rai.manifest import file_sha256
from rai.tokenization import N_SPECIAL, build_tokenizer, normalize_tokenizer_config_for_compat, save_hf, special_tokens

ROOT = Path(__file__).parent.parent
FIXTURES = ["tests/fixtures/src_a/docs.jsonl", "tests/fixtures/src_b/docs.jsonl"]


def _load_publish():
    spec = importlib.util.spec_from_file_location("rai_publish", ROOT / "tools" / "publish.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_gate(cand_name: str = "bpe-64k-ro70") -> dict:
    return {
        "gate": 0.2,
        "curated_domains": ["wiki", "legal", "books"],
        "not_for_gate": [],
        "tokenizers": {
            f"artifacts/tokenizers/{cand_name}": {
                "role": "candidate",
                "pass": True,
                "fail_reasons": [],
                "domains": {
                    "curated": {
                        "docs": 3126,
                        "chars": 11107095,
                        "tokens": 2751987,
                        "chars_per_token": 4.036,
                        "bytes_per_token": 4.241,
                        "roundtrip_failures": 0,
                        "diacritics_kept": 1.0,
                    },
                    "web": {
                        "docs": 1526,
                        "chars": 5049056,
                        "tokens": 1112040,
                        "chars_per_token": 4.540,
                        "bytes_per_token": 4.700,
                        "roundtrip_failures": 0,
                        "diacritics_kept": 1.0,
                    },
                    "en": {
                        "docs": 230,
                        "chars": 1001867,
                        "tokens": 230833,
                        "chars_per_token": 4.340,
                        "bytes_per_token": 4.361,
                        "roundtrip_failures": 0,
                        "diacritics_kept": 1.0,
                    },
                },
                "vs": {
                    "meta-llama/Meta-Llama-3-8B": {
                        "curated": {"reduction": 0.2791, "lo": 0.2578, "hi": 0.2985},
                        "web": {"reduction": 0.3365, "lo": 0.3316, "hi": 0.3418},
                        "en": {"reduction": -0.0964, "lo": -0.1041, "hi": -0.0887},
                    },
                    "google/gemma-3-4b-pt": {
                        "curated": {"reduction": 0.2069, "lo": 0.1863, "hi": 0.2257},
                        "web": {"reduction": 0.2461, "lo": 0.2424, "hi": 0.2498},
                        "en": {"reduction": -0.0731, "lo": -0.0785, "hi": -0.0680},
                    },
                },
            }
        },
    }


def _sample_exp2(cand_name: str = "bpe-64k-ro70") -> dict:
    return {
        "choice": {
            "candidate": cand_name,
            "vocab_size": 600,
            "rule_branch": "all_three",
            "split": False,
            "needs_team_ratification": False,
            "reason": "smallest vocabulary within noise on web, wiki, and legal",
        },
        "settings": {"margin_abs": 0.005, "margin_rel": 0.005, "alpha": 0.05, "resamples": 10000, "seed": 0},
        "decision_domains": ["web", "wiki", "legal"],
        "reported_domains": ["legal_ws_collapsed", "books", "en", "code", "maths"],
        "domains": {
            "web": {"num_docs": 1526, "total_bytes": 5200000, "n_eff": 1100.2, "best_arm": cand_name, "best_bpb": 0.912, "margin": 0.005, "is_decision": True},
            "wiki": {"num_docs": 2759, "total_bytes": 5100000, "n_eff": 980.5, "best_arm": cand_name, "best_bpb": 0.854, "margin": 0.005, "is_decision": True},
            "legal": {"num_docs": 132, "total_bytes": 4200000, "n_eff": 19.3, "best_arm": cand_name, "best_bpb": 0.621, "margin": 0.005, "is_decision": True},
        },
        "arms": {
            cand_name: {
                "candidate": cand_name,
                "vocab_size": 600,
                "num_seeds": 2,
                "for_report": True,
                "seeds": [
                    {"label": "s0", "bpb": {"web": 0.913, "wiki": 0.855, "legal": 0.622, "en": 0.950}},
                    {"label": "s1", "bpb": {"web": 0.911, "wiki": 0.853, "legal": 0.620, "en": 0.948}},
                ],
                "bpb": {"web": 0.912, "wiki": 0.854, "legal": 0.621, "en": 0.949},
                "within_noise": {"web": True, "wiki": True, "legal": True},
                "qualifies_all_three": True,
                "qualifies_wiki_legal": True,
                "pooled_wiki_legal_bpb": 0.749,
            },
            "bpe-96k-ro70": {
                "candidate": "bpe-96k-ro70",
                "vocab_size": 960,
                "num_seeds": 1,
                "for_report": True,
                "seeds": [{"label": "s0", "bpb": {"web": 0.915, "wiki": 0.856, "legal": 0.625, "en": 0.952}}],
                "bpb": {"web": 0.915, "wiki": 0.856, "legal": 0.625, "en": 0.952},
                "within_noise": {"web": True, "wiki": True, "legal": True},
                "qualifies_all_three": True,
                "qualifies_wiki_legal": True,
                "pooled_wiki_legal_bpb": 0.752,
            },
        },
        "pairwise": {
            "web": {
                "bpe-96k-ro70": {
                    "vs": cand_name,
                    "diff": 0.003,
                    "lo": -0.001,
                    "hi": 0.007,
                    "holm_lo": -0.002,
                    "holm_hi": 0.008,
                    "p_value": 0.14,
                    "p_holm": 0.42,
                    "margin": 0.005,
                    "within_margin": True,
                    "holm_significant": False,
                    "within_noise": True,
                }
            }
        },
        "for_report": True,
        "run": {"schema": 1},
    }


@pytest.fixture(scope="module")
def base_tok(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("base_tok")
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        min_frequency=1,
        special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(iter_texts(FIXTURES), trainer=trainer)
    tok.save(str(d / "tokenizer.json"))
    save_hf(tok, d)
    cfg = normalize_tokenizer_config_for_compat(json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8")))
    (d / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return d


def _make_release_env(
    tmp_path: Path,
    base_tok: Path,
    *,
    status: str = "provisional",
    verified: bool = False,
    org: str | None = "rai-org",
    corrupt_hash: bool = False,
) -> dict[str, Path]:
    cand_name = "bpe-64k-ro70"
    frozen_root = tmp_path / "frozen"
    frozen_dir = frozen_root / cand_name
    frozen_dir.mkdir(parents=True)

    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (frozen_dir / fname).write_bytes((base_tok / fname).read_bytes())

    manifest = {
        "name": cand_name,
        "vocab_size": 600,
        "commit": "abcdef123456",
        "sources": {
            "ro": {
                "outputs/full/capped/000_00000.parquet": {
                    "sha256": "a" * 64,
                    "licence": "ODC-By 1.0",
                    "verified": verified,
                    "dataset": "fineweb-2",
                }
            },
            "other": {
                "corpora/other_full/en_edu/train.parquet": {
                    "sha256": "b" * 64,
                    "licence": "ODC-By 1.0",
                    "verified": True,
                    "dataset": "fineweb-edu",
                }
            },
        },
        "heldout": {
            "dirs": {
                "eval/tokenizer": {
                    "manifest": "eval/tokenizer/manifest.json",
                    "manifest_sha256": "c" * 64,
                }
            }
        },
        "special_tokens": N_SPECIAL,
    }
    (frozen_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    gate_path = tmp_path / "gate.json"
    exp2_path = tmp_path / "bpb.json"
    gate_path.write_text(json.dumps(_sample_gate(cand_name), indent=2) + "\n", encoding="utf-8")
    exp2_path.write_text(json.dumps(_sample_exp2(cand_name), indent=2) + "\n", encoding="utf-8")

    tok_sha = file_sha256(frozen_dir / "tokenizer.json")
    frozen_meta = {
        "name": cand_name,
        "status": status,
        "tokenizer_json_sha256": ("0" * 64) if corrupt_hash else tok_sha,
        "vocab_size": 600,
        "special_tokens": {t: i for i, t in enumerate(special_tokens())},
        "gate_path": str(gate_path),
        "gate_sha256": file_sha256(gate_path),
        "exp2_path": str(exp2_path),
        "exp2_sha256": file_sha256(exp2_path),
        "ratified_split": False,
        "run": {"schema": 1, "git": {"commit": "1234567890ab", "dirty": False, "changed": []}},
    }
    (frozen_dir / "FROZEN.json").write_text(json.dumps(frozen_meta, indent=2) + "\n", encoding="utf-8")

    hub_cfg_path = tmp_path / "hub.yaml"
    hub_cfg_doc = {
        "org": org,
        "buckets": {"runs": {"id": f"{org}/rai-runs" if org else "rai-runs", "private": True}},
        "repos": {
            "tokenizer": {
                "id": f"{org}/rai-tokenizer" if org else "rai-tokenizer",
                "type": "model",
                "visibility": "public",
                "licence": "apache-2.0",
                "require_verified_sources": True,
            }
        },
        "private_path_patterns": ["*heldout*", "*private*", "*secret*", "*.env"],
    }
    hub_cfg_path.write_text(yaml.safe_dump(hub_cfg_doc), encoding="utf-8")

    return {
        "frozen_root": frozen_root,
        "frozen_dir": frozen_dir,
        "gate": gate_path,
        "exp2": exp2_path,
        "hub": hub_cfg_path,
        "out": tmp_path / "release",
    }


def _clean_git(monkeypatch, publish_mod):
    monkeypatch.setattr(publish_mod, "git_state", lambda: {"commit": "abc123", "dirty": False, "changed": []})


def _forbid_network(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("HfApi must not be called when publish preconditions fail")

    monkeypatch.setattr(huggingface_hub, "HfApi", _boom)


def test_dry_run_stages_all_six_files_with_sha256_and_card(tmp_path, base_tok, monkeypatch, capsys):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    _forbid_network(monkeypatch)
    env = _make_release_env(tmp_path, base_tok, status="provisional", verified=False, org="rai-org")

    publish.main(
        [
            "tokenizer",
            "--dry-run",
            "--hub-config",
            str(env["hub"]),
            "--frozen-root",
            str(env["frozen_root"]),
            "--gate",
            str(env["gate"]),
            "--exp2",
            str(env["exp2"]),
            "--out",
            str(env["out"]),
        ]
    )

    stdout = capsys.readouterr().out
    expected_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "manifest.json",
        "FROZEN.json",
        "README.md",
    ]
    for fname in expected_files:
        fpath = env["out"] / fname
        assert fpath.is_file(), fname
        assert f"{file_sha256(fpath)}  {fname}" in stdout

    card = (env["out"] / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: apache-2.0\n")
    assert "- ro" in card and "- en" in card
    assert "library_name: transformers" in card
    assert "Provisional freeze" in card
    assert "ChatML" in card
    assert "<|begin_of_text|>" in card and "<|reserved_105|>" in card
    assert "meta-llama/Meta-Llama-3-8B" in card
    assert "all_three" in card
    assert "0.9120" in card
    assert 'AutoTokenizer.from_pretrained("rai-org/rai-tokenizer")' in card


def test_public_refused_for_provisional(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    _forbid_network(monkeypatch)
    env = _make_release_env(tmp_path, base_tok, status="provisional", verified=True, org="rai-org")

    with pytest.raises(SystemExit, match="error:.*provisional.*final"):
        publish.main(
            [
                "tokenizer",
                "--dry-run",
                "--public",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )


def test_public_refused_when_any_source_unverified(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    _forbid_network(monkeypatch)
    env = _make_release_env(tmp_path, base_tok, status="final", verified=False, org="rai-org")

    with pytest.raises(SystemExit, match="error:.*unverified.*000_00000.parquet"):
        publish.main(
            [
                "tokenizer",
                "--dry-run",
                "--public",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )


def test_hash_mismatch_refused(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    _forbid_network(monkeypatch)
    env = _make_release_env(tmp_path, base_tok, corrupt_hash=True)

    with pytest.raises(SystemExit, match="error:.*sha256 mismatch"):
        publish.main(
            [
                "tokenizer",
                "--dry-run",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )


def test_dirty_tree_refused(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    monkeypatch.setattr(publish, "git_state", lambda: {"commit": "abc123", "dirty": True, "changed": ["README.md"]})
    _forbid_network(monkeypatch)
    env = _make_release_env(tmp_path, base_tok)

    with pytest.raises(SystemExit, match="error:.*dirty"):
        publish.main(
            [
                "tokenizer",
                "--dry-run",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )


def test_non_dry_run_refuses_null_org_before_network(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    _forbid_network(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "hf_fake_token")
    env = _make_release_env(tmp_path, base_tok, org=None)

    with pytest.raises(SystemExit, match="(?s)error:.*org"):
        publish.main(
            [
                "tokenizer",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )


def test_non_dry_run_refuses_missing_hf_token_before_network(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    _forbid_network(monkeypatch)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    env = _make_release_env(tmp_path, base_tok, org="rai-org")

    with pytest.raises(SystemExit, match="error:.*HF_TOKEN"):
        publish.main(
            [
                "tokenizer",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )


def test_real_upload_mocked_writes_release_manifest(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    monkeypatch.setenv("HF_TOKEN", "hf_fake_token")
    env = _make_release_env(tmp_path, base_tok, status="provisional", verified=False, org="rai-org")
    calls: list[tuple[str, dict]] = []

    class FakeHfApi:
        def __init__(self, token=None):
            calls.append(("init", {"token": token}))

        def create_repo(self, **kwargs):
            calls.append(("create_repo", kwargs))

        def upload_folder(self, **kwargs):
            # Verify staged manifest.json is still the frozen tokenizer manifest at upload time
            staged_manifest = json.loads((Path(kwargs["folder_path"]) / "manifest.json").read_text(encoding="utf-8"))
            assert staged_manifest["name"] == "bpe-64k-ro70"
            calls.append(("upload_folder", kwargs))
            return types.SimpleNamespace(oid="9999abcdef0123456789")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)

    publish.main(
        [
            "tokenizer",
            "--hub-config",
            str(env["hub"]),
            "--frozen-root",
            str(env["frozen_root"]),
            "--gate",
            str(env["gate"]),
            "--exp2",
            str(env["exp2"]),
            "--out",
            str(env["out"]),
        ]
    )

    tok_sha = file_sha256(env["frozen_dir"] / "tokenizer.json")
    assert calls[0] == ("init", {"token": "hf_fake_token"})
    assert calls[1] == (
        "create_repo",
        {"repo_id": "rai-org/rai-tokenizer", "repo_type": "model", "private": True, "exist_ok": True},
    )
    assert calls[2][0] == "upload_folder"
    assert calls[2][1]["commit_message"] == f"tokenizer provisional {tok_sha[:12]}"
    assert set(calls[2][1]["allow_patterns"]) == {
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "manifest.json",
        "FROZEN.json",
        "README.md",
    }

    release_manifest = json.loads((env["out"] / "release_manifest.json").read_text(encoding="utf-8"))
    assert release_manifest["hub_commit_oid"] == "9999abcdef0123456789"
    assert release_manifest["repo_id"] == "rai-org/rai-tokenizer"
    assert release_manifest["private"] is True
    assert release_manifest["tokenizer_json_sha256"] == tok_sha
    assert set(release_manifest["staged_files"]) == set(calls[2][1]["allow_patterns"])

    # Frozen tokenizer manifest.json in out_dir must NOT be overwritten by release_manifest.json
    preserved_manifest = json.loads((env["out"] / "manifest.json").read_text(encoding="utf-8"))
    assert preserved_manifest["name"] == "bpe-64k-ro70"
    assert "hub_commit_oid" not in preserved_manifest


def test_public_tokenizer_refuses_empty_sources_and_missing_licence(tmp_path, base_tok, monkeypatch):
    publish = _load_publish()
    _clean_git(monkeypatch, publish)
    _forbid_network(monkeypatch)
    env = _make_release_env(tmp_path, base_tok, status="final", verified=True, org="rai-org")

    # Empty sources must fail closed
    manifest_path = env["frozen_dir"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"] = {}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="error:.*unverified.*no training sources"):
        publish.main(
            [
                "tokenizer",
                "--dry-run",
                "--public",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )

    # Verified source with missing licence must also fail closed
    manifest["sources"] = {"ro": {"ro.parquet": {"sha256": "a" * 64, "verified": True}}}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="error:.*unverified.*ro.parquet"):
        publish.main(
            [
                "tokenizer",
                "--dry-run",
                "--public",
                "--hub-config",
                str(env["hub"]),
                "--frozen-root",
                str(env["frozen_root"]),
                "--gate",
                str(env["gate"]),
                "--exp2",
                str(env["exp2"]),
                "--out",
                str(env["out"]),
            ]
        )


def test_card_final_banner_and_org_snippet(tmp_path, base_tok):
    env = _make_release_env(tmp_path, base_tok, status="final", verified=True, org="rai-org")
    gate = json.loads(env["gate"].read_text(encoding="utf-8"))
    exp2 = json.loads(env["exp2"].read_text(encoding="utf-8"))
    card = tokenizer_card(env["frozen_dir"], gate, exp2, {"org": "rai-org", "tokenizer_repo": "rai-tokenizer"})
    assert "Final freeze" in card
    assert 'AutoTokenizer.from_pretrained("rai-org/rai-tokenizer")' in card


def test_repo_license_and_hub_config_hygiene():
    hub = yaml.safe_load((ROOT / "configs/release/hub.yaml").read_text(encoding="utf-8"))
    org, repo = resolve_tokenizer_repo(hub)
    assert repo == "rai-tokenizer"
    assert org is None or isinstance(org, str)

    root_license = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in root_license and "Version 2.0, January 2004" in root_license

    eval_license = (ROOT / "eval/tokenizer/LICENSE").read_text(encoding="utf-8")
    assert "https://creativecommons.org/licenses/by-sa/4.0/" in eval_license
    assert "EXCLUDED" in eval_license

    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "https://creativecommons.org/licenses/by-sa/4.0/" in notice
    assert "Romanian Wikipedia" in notice and "Romanian Wikisource" in notice
    assert "CNP" in notice and "NFC" in notice
