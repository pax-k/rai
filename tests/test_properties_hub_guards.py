"""Hypothesis property tests for ADR 0007 privacy and licence release guards."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rai.cards import render_model_card
from rai.hub import (
    DEFAULT_HUB_CONFIG,
    HubGuardError,
    assert_paths_safe_for_public,
    assert_release_allowed,
    load_hub_config,
    resolve_target,
)

HUB_CFG = load_hub_config(DEFAULT_HUB_CONFIG)
PRIVATE_PATTERNS = HUB_CFG["private_path_patterns"]

SAFE_SEGMENT = st.from_regex(r"[a-z][a-z0-9_-]{1,12}", fullmatch=True).filter(
    lambda s: not any(
        bad in s
        for bad in ("heldout", "fresh", "team", "contributor", "secret", "removed", "env", "token", "private")
    )
)

SENSITIVE_FILENAME = st.sampled_from(
    [
        "heldout.jsonl",
        "eval_fresh.parquet",
        "eval-fresh-v1.json",
        "fresh_questions.yaml",
        "team_roster.csv",
        "contributors.csv",
        "my_secret.txt",
        ".env",
        ".env.local",
        "prod.env",
        "hf_token.txt",
        "access_token.json",
        "creds.token",
        "private.pem",
        "private_notes.jsonl",
        "signing.key",
        "removed_docs.parquet",
    ]
)


@given(
    prefix=st.lists(SAFE_SEGMENT, min_size=0, max_size=3),
    sensitive=SENSITIVE_FILENAME,
)
def test_property_sensitive_paths_always_blocked_from_public_upload(prefix: list[str], sensitive: str):
    path = "/".join([*prefix, sensitive])
    with pytest.raises(HubGuardError):
        assert_paths_safe_for_public([path], PRIVATE_PATTERNS)


@given(
    prefix=st.lists(SAFE_SEGMENT, min_size=0, max_size=3),
    filename=st.sampled_from(
        ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json", "README.md", "model.safetensors"]
    ),
)
def test_property_standard_release_files_always_allowed(prefix: list[str], filename: str):
    path = "/".join([*prefix, filename])
    assert_paths_safe_for_public([path], PRIVATE_PATTERNS)


@given(
    verified_flags=st.lists(st.booleans(), min_size=1, max_size=6).filter(lambda xs: not all(xs)),
)
def test_property_any_unverified_source_blocks_public_release_and_card(verified_flags: list[bool]):
    sources = {
        f"src_{i}": {"licence": "ODC-By 1.0", "verified": flag}
        for i, flag in enumerate(verified_flags)
    }
    mix_cfg = {"sources": sources}
    manifest = {"commit": "deadbeef", "sources": sources}

    target = resolve_target(HUB_CFG, "model_1b_base")
    with pytest.raises(HubGuardError):
        assert_release_allowed(
            target,
            files=["config.json"],
            private_patterns=PRIVATE_PATTERNS,
            manifest=manifest,
            mix_cfg=mix_cfg,
        )

    with pytest.raises(HubGuardError):
        render_model_card(manifest, repo_id=target["id"], mix_cfg=mix_cfg, public=True)


@given(force_private=st.booleans())
def test_property_eval_fresh_is_always_private(force_private: bool):
    resolved = resolve_target(HUB_CFG, "eval_fresh", force_private=force_private)
    assert resolved["private"] is True
    assert resolved["always_private"] is True


@given(
    sensitive_dir=st.sampled_from(["private", "heldout", "eval_fresh", "eval-fresh", "team_notes", "secrets"]),
    innocent_file=st.sampled_from(["config.json", "data.parquet", "README.md", "tokenizer.json"]),
)
def test_property_sensitive_root_dir_always_blocked_from_public_upload(sensitive_dir: str, innocent_file: str):
    root = Path(sensitive_dir)
    with pytest.raises(HubGuardError):
        assert_paths_safe_for_public([root / innocent_file], PRIVATE_PATTERNS, root=root)


@given(
    empty_sources=st.sampled_from([None, {}, {"ro": {}}, {"ro": {}, "other": {}}]),
)
def test_property_zero_sources_always_blocks_public_release_and_card(empty_sources: dict | None):
    manifest = {"commit": "deadbeef"} if empty_sources is None else {"commit": "deadbeef", "sources": empty_sources}
    target = resolve_target(HUB_CFG, "model_1b_base")
    with pytest.raises(HubGuardError):
        assert_release_allowed(
            target,
            files=["config.json"],
            private_patterns=PRIVATE_PATTERNS,
            manifest=manifest,
        )
    with pytest.raises(HubGuardError):
        render_model_card(manifest, repo_id=target["id"], public=True)
