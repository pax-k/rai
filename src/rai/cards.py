"""Hugging Face Hub card generator from Rai manifests and mix configs (ADR 0007, roadmap R2)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from rai.hub import HubGuardError, find_unverified_sources
from rai.tokenization import N_SPECIAL, NAMED_SPECIAL_TOKENS, NORMALIZE_ROUNDS, special_tokens


def _yaml_frontmatter(meta: dict) -> str:
    body = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{body}\n---"


def _extract_provenance(manifest: dict) -> dict[str, str]:
    run = manifest.get("run") if isinstance(manifest.get("run"), dict) else {}
    git = run.get("git") if isinstance(run.get("git"), dict) else {}
    commit = manifest.get("commit") or git.get("commit") or "unknown"
    if git.get("dirty") is True and not str(commit).endswith("-dirty"):
        commit = f"{commit}-dirty"
    cfg = run.get("config") if isinstance(run.get("config"), dict) else {}
    seed = manifest.get("seed") if "seed" in manifest else run.get("seed")
    return {
        "commit": str(commit),
        "created_at": str(run.get("created_at") or manifest.get("created_at") or "unknown"),
        "config_path": str(cfg.get("path") or manifest.get("config") or "—"),
        "config_sha256": str(cfg.get("sha256") or "—"),
        "seed": "—" if seed is None else str(seed),
    }


def _ensure_verified_if_public(
    *,
    repo_id: str,
    manifest: dict | None,
    mix_cfg: dict | None,
    public: bool,
    require_verified_sources: bool = True,
) -> None:
    if not public or not require_verified_sources:
        return
    unverified = find_unverified_sources(manifest=manifest, mix_cfg=mix_cfg)
    if unverified:
        raise HubGuardError(
            f"cannot render public Hub card for {repo_id} while sources are unverified:\n  "
            + "\n  ".join(unverified)
        )


def _draft_banner(public: bool) -> str:
    if public:
        return ""
    return (
        "\n> [!NOTE]\n"
        "> **Private / Draft preview** — one or more training sources are not yet licence-verified for public release.\n"
    )


def _provenance_section(prov: dict[str, str], github_repo: str) -> str:
    return (
        "## Provenance\n\n"
        "| Field | Value |\n"
        "|---|---|\n"
        f"| Repository | `https://github.com/{github_repo}` |\n"
        f"| Git commit | `{prov['commit']}` |\n"
        f"| Config | `{prov['config_path']}` |\n"
        f"| Config SHA-256 | `{prov['config_sha256']}` |\n"
        f"| Seed | `{prov['seed']}` |\n"
        f"| Created at | `{prov['created_at']}` |\n"
    )


def render_tokenizer_card(
    manifest: dict,
    *,
    repo_id: str,
    github_repo: str = "pax-k/rai",
    licence: str = "apache-2.0",
    gate_summary: dict | None = None,
    public: bool = True,
    require_verified_sources: bool = True,
) -> str:
    """Render a Hugging Face model card for a Rai tokenizer from its manifest."""
    _ensure_verified_if_public(
        repo_id=repo_id,
        manifest=manifest,
        mix_cfg=None,
        public=public,
        require_verified_sources=require_verified_sources,
    )
    prov = _extract_provenance(manifest)
    name = manifest.get("name") or repo_id.split("/")[-1]
    vocab_size = manifest.get("vocab_size") or manifest.get("vocab_size_requested") or "unknown"
    ro_share = manifest.get("ro_share")

    fm = _yaml_frontmatter(
        {
            "license": licence,
            "language": ["ro", "en"],
            "library_name": "tokenizers",
            "tags": ["rai", "romanian", "tokenizer", "bpe"],
        }
    )

    lines = [
        fm,
        "",
        f"# {repo_id}",
        _draft_banner(public).rstrip(),
        "",
        f"Byte-level BPE tokenizer (`{name}`) for **Rai**, a Romanian language model built in the open.",
        "",
        "## Summary",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Candidate / Name | `{name}` |",
        f"| Vocabulary size | `{vocab_size}` |",
        f"| Romanian share | `{ro_share}` |" if ro_share is not None else "| Romanian share | — |",
        "| Normalisation | Unicode NFC; cedilla `ş`/`ţ` → comma-below `ș`/`ț`; case & diacritics preserved |",
        "| Chat template | ChatML with 128 pinned special-token IDs (ADR 0002) |",
        f"| Licence | `{licence}` |",
        "",
    ]

    if gate_summary:
        lines.extend(
            [
                "## Gate metrics",
                "",
                "| Metric | Value |",
                "|---|---:|",
            ]
        )
        for k, v in gate_summary.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    lines.append(_provenance_section(prov, github_repo).rstrip())
    lines.append("")
    return "\n".join(line for line in lines if line is not None)


def render_model_card(
    manifest: dict,
    *,
    repo_id: str,
    mix_cfg: dict | None = None,
    github_repo: str = "pax-k/rai",
    licence: str = "apache-2.0",
    eval_summary: dict | None = None,
    public: bool = True,
    require_verified_sources: bool = True,
) -> str:
    """Render a Hugging Face model card for a Rai checkpoint from its run manifest and mix config."""
    _ensure_verified_if_public(
        repo_id=repo_id,
        manifest=manifest,
        mix_cfg=mix_cfg,
        public=public,
        require_verified_sources=require_verified_sources,
    )
    prov = _extract_provenance(manifest)

    fm = _yaml_frontmatter(
        {
            "license": licence,
            "language": ["ro", "en"],
            "library_name": "transformers",
            "pipeline_tag": "text-generation",
            "tags": ["rai", "romanian", "llm"],
        }
    )

    lines = [
        fm,
        "",
        f"# {repo_id}",
        _draft_banner(public).rstrip(),
        "",
        "Romanian language model trained from scratch in the open as part of **Rai**.",
        "",
    ]

    if mix_cfg and isinstance(mix_cfg.get("sources"), dict):
        lines.extend(
            [
                "## Training data sources",
                "",
                "| Source | Licence | Verified |",
                "|---|---|---|",
            ]
        )
        for src_name, src in mix_cfg["sources"].items():
            lines.append(
                f"| `{src_name}` | {src.get('licence', '—')} | `{bool(src.get('verified'))}` |"
            )
        lines.append("")

    if eval_summary:
        lines.extend(
            [
                "## Evaluation",
                "",
                "| Benchmark | Score |",
                "|---|---:|",
            ]
        )
        for k, v in eval_summary.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    lines.append(_provenance_section(prov, github_repo).rstrip())
    lines.append("")
    return "\n".join(lines)


def render_dataset_card(
    manifest: dict,
    *,
    repo_id: str,
    mix_cfg: dict | None = None,
    github_repo: str = "pax-k/rai",
    licence: str = "other",
    public: bool = True,
    require_verified_sources: bool = True,
) -> str:
    """Render a Hugging Face dataset card from a pipeline or evaluation manifest."""
    _ensure_verified_if_public(
        repo_id=repo_id,
        manifest=manifest,
        mix_cfg=mix_cfg,
        public=public,
        require_verified_sources=require_verified_sources,
    )
    prov = _extract_provenance(manifest)

    fm = _yaml_frontmatter(
        {
            "license": licence,
            "language": ["ro"],
            "tags": ["rai", "romanian"],
        }
    )

    lines = [
        fm,
        "",
        f"# {repo_id}",
        _draft_banner(public).rstrip(),
        "",
        f"Dataset artifact published by **Rai** (`{repo_id}`).",
        "",
        _provenance_section(prov, github_repo).rstrip(),
        "",
    ]
    return "\n".join(lines)


# --- Frozen tokenizer card (Experiment 2 / ADR 0002 / ADR 0007) ---


def resolve_tokenizer_repo(hub_cfg: dict | None) -> tuple[str | None, str]:
    """Extract `(org, repo_name)` from either nested (`repos.tokenizer.id`) or flat (`tokenizer_repo`) hub.yaml."""
    cfg = hub_cfg or {}
    org = cfg.get("org")
    repos_tok = (cfg.get("repos") or {}).get("tokenizer")
    if isinstance(repos_tok, dict) and repos_tok.get("id"):
        raw_id = str(repos_tok["id"])
        if "/" in raw_id:
            _, repo_name = raw_id.split("/", 1)
            return (str(org) if org else None), repo_name
        return (str(org) if org else None), raw_id
    repo_name = str(cfg.get("tokenizer_repo") or "rai-tokenizer")
    return (str(org) if org else None), repo_name


def _pct_ci(entry: dict | None) -> str:
    if not isinstance(entry, dict) or entry.get("reduction") is None:
        return "n/a"
    r = entry["reduction"] * 100
    lo = entry.get("lo")
    hi = entry.get("hi")
    if lo is not None and hi is not None:
        return f"{r:+.2f}% [{lo * 100:+.2f}%, {hi * 100:+.2f}%]"
    return f"{r:+.2f}%"


def _find_gate_candidate(gate: dict, name: str) -> dict | None:
    tokenizers = gate.get("tokenizers")
    if not isinstance(tokenizers, dict):
        return None
    if name in tokenizers and isinstance(tokenizers[name], dict):
        return tokenizers[name]
    matches = [v for k, v in tokenizers.items() if isinstance(v, dict) and Path(k).name == name]
    if not matches:
        return None
    cand_matches = [v for v in matches if v.get("role") == "candidate"]
    return cand_matches[0] if cand_matches else matches[0]


def _special_token_table() -> list[str]:
    lines = [
        "| Category | IDs | Count | Tokens |",
        "| --- | --- | ---: | --- |",
    ]
    idx = 0
    for group, toks in NAMED_SPECIAL_TOKENS.items():
        end = idx + len(toks) - 1
        rendered = ", ".join(f"`{t}`" for t in toks)
        lines.append(f"| {group} | {idx}–{end} | {len(toks)} | {rendered} |")
        idx += len(toks)
    reserved_count = N_SPECIAL - idx
    lines.append(
        f"| reserved | {idx}–{N_SPECIAL - 1} | {reserved_count} | `<|reserved_0|>` … `<|reserved_{reserved_count - 1}|>` |"
    )
    return lines


def _gate_section(name: str, gate: dict) -> list[str]:
    entry = _find_gate_candidate(gate, name)
    if entry is None:
        return [f"_Candidate `{name}` was not found in the supplied gate report._"]

    lines: list[str] = []
    gate_bar = gate.get("gate")
    status_str = "PASS" if entry.get("pass") else "FAIL"
    bar_note = (
        f" (bar: ≥ {gate_bar * 100:.0f}% token reduction on curated Romanian)"
        if isinstance(gate_bar, (int, float))
        else ""
    )
    lines.append(f"Gate verdict: **{status_str}**{bar_note}.")
    lines.append("")

    vs = entry.get("vs") or {}
    if vs:
        lines.append("### Token reduction vs baselines (95% paired bootstrap CI)")
        lines.append("")
        lines.append("| Baseline | Curated (gated) | Web | English |")
        lines.append("| --- | --- | --- | --- |")
        for baseline, domains in vs.items():
            if not isinstance(domains, dict):
                continue
            curated = _pct_ci(domains.get("curated"))
            web = _pct_ci(domains.get("web"))
            en = _pct_ci(domains.get("en"))
            lines.append(f"| `{baseline}` | {curated} | {web} | {en} |")
        lines.append("")

    domains = entry.get("domains") or {}
    if domains:
        lines.append("### Domain compression summary")
        lines.append("")
        lines.append("| Domain | Docs | Chars/token | Bytes/token | Round-trip failures | Diacritics kept |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for dom in ("curated", "wiki", "legal", "books", "web", "en"):
            d = domains.get(dom)
            if not isinstance(d, dict):
                continue
            cpt = f"{d['chars_per_token']:.3f}" if "chars_per_token" in d else "n/a"
            bpt = f"{d['bytes_per_token']:.3f}" if "bytes_per_token" in d else "n/a"
            rt = str(d.get("roundtrip_failures", "n/a"))
            diac = f"{d['diacritics_kept'] * 100:.2f}%" if isinstance(d.get("diacritics_kept"), (int, float)) else "n/a"
            lines.append(f"| {dom} | {d.get('docs', 'n/a')} | {cpt} | {bpt} | {rt} | {diac} |")
        lines.append("")

    return lines


def _exp2_section(exp2: dict, frozen: dict) -> list[str]:
    choice = exp2.get("choice") or {}
    decision_domains = list(exp2.get("decision_domains") or ["web", "wiki", "legal_ws_collapsed"])
    reported_domains = list(exp2.get("reported_domains") or ["legal", "books", "en", "code", "maths"])
    all_domains = decision_domains + [d for d in reported_domains if d not in decision_domains]

    lines = [
        (
            f"- **Selected candidate**: `{choice.get('candidate', frozen.get('name', 'unknown'))}` "
            f"(vocab size: `{choice.get('vocab_size', frozen.get('vocab_size', 'unknown'))}`)"
        ),
        f"- **Decision rule branch**: `{choice.get('rule_branch', 'unknown')}`",
        (
            f"- **Split across decision domains**: `{bool(choice.get('split', False))}` "
            f"(team ratification required: `{bool(choice.get('needs_team_ratification', False))}`"
            + (
                f"; ratified override: `{bool(frozen.get('ratified_split', False))}`"
                if choice.get("needs_team_ratification")
                else ""
            )
            + ")"
        ),
    ]
    if choice.get("reason"):
        lines.append(f"- **Summary**: {choice['reason']}")
    lines.append("")

    arms = exp2.get("arms") or {}
    domains_meta = exp2.get("domains") or {}
    if isinstance(arms, dict) and arms:
        present_domains = [
            d for d in all_domains if any(isinstance(a, dict) and d in (a.get("bpb") or {}) for a in arms.values())
        ]
        if not present_domains:
            seen: list[str] = []
            for a in arms.values():
                if isinstance(a, dict):
                    for d in a.get("bpb") or {}:
                        if d not in seen:
                            seen.append(d)
            present_domains = seen

        if present_domains:
            lines.append("### Seed-averaged bits per byte (BPB)")
            lines.append("")
            header = "| Candidate | Vocab | Seeds | " + " | ".join(present_domains) + " |"
            sep = "| --- | ---: | ---: | " + " | ".join("---:" for _ in present_domains) + " |"
            lines.extend([header, sep])
            for cand_id, arm in arms.items():
                if not isinstance(arm, dict):
                    continue
                bpb_map = arm.get("bpb") or {}
                vals = [
                    f"{bpb_map[d]:.4f}" if isinstance(bpb_map.get(d), (int, float)) else "n/a"
                    for d in present_domains
                ]
                vocab = arm.get("vocab_size", "n/a")
                n_seeds = arm.get("num_seeds", len(arm.get("seeds") or []))
                lines.append(f"| `{cand_id}` | {vocab} | {n_seeds} | " + " | ".join(vals) + " |")
            if any(isinstance(domains_meta.get(d), dict) and "n_eff" in domains_meta[d] for d in present_domains):
                neffs = [
                    f"{domains_meta[d]['n_eff']:.1f}"
                    if isinstance(domains_meta.get(d), dict) and isinstance(domains_meta[d].get("n_eff"), (int, float))
                    else "n/a"
                    for d in present_domains
                ]
                lines.append("| _Kish N_eff_ | — | — | " + " | ".join(neffs) + " |")
            lines.append("")

            seed_rows: list[str] = []
            for cand_id, arm in arms.items():
                if not isinstance(arm, dict):
                    continue
                for seed_entry in arm.get("seeds") or []:
                    if not isinstance(seed_entry, dict):
                        continue
                    sbpb = seed_entry.get("bpb") or {}
                    vals = [
                        f"{sbpb[d]:.4f}" if isinstance(sbpb.get(d), (int, float)) else "n/a"
                        for d in present_domains
                    ]
                    label = seed_entry.get("label", "seed")
                    seed_rows.append(f"| `{cand_id}` | `{label}` | " + " | ".join(vals) + " |")
            if seed_rows:
                lines.append("### Per-seed BPB")
                lines.append("")
                lines.append("| Candidate | Seed | " + " | ".join(present_domains) + " |")
                lines.append("| --- | --- | " + " | ".join("---:" for _ in present_domains) + " |")
                lines.extend(seed_rows)
                lines.append("")

    pairwise = exp2.get("pairwise") or {}
    if isinstance(pairwise, dict) and pairwise:
        pw_rows: list[str] = []
        for dom in decision_domains:
            dom_pw = pairwise.get(dom)
            if not isinstance(dom_pw, dict):
                continue
            for cand_id, stats in dom_pw.items():
                if not isinstance(stats, dict):
                    continue
                vs_arm = stats.get("vs", "best")
                diff = f"{stats['diff']:+.4f}" if isinstance(stats.get("diff"), (int, float)) else "n/a"
                h_lo = stats.get("holm_lo", stats.get("lo"))
                h_hi = stats.get("holm_hi", stats.get("hi"))
                ci = (
                    f"[{h_lo:+.4f}, {h_hi:+.4f}]"
                    if isinstance(h_lo, (int, float)) and isinstance(h_hi, (int, float))
                    else "n/a"
                )
                p_holm = f"{stats['p_holm']:.4f}" if isinstance(stats.get("p_holm"), (int, float)) else "n/a"
                within = "yes" if stats.get("within_noise") else "no"
                pw_rows.append(f"| {dom} | `{cand_id}` vs `{vs_arm}` | {diff} | {ci} | {p_holm} | {within} |")
        if pw_rows:
            lines.append("### Decision-domain Holm-corrected pairwise checks")
            lines.append("")
            lines.append("| Domain | Comparison | BPB diff | Holm 95% CI | p_holm | Within noise |")
            lines.append("| --- | --- | ---: | --- | ---: | --- |")
            lines.extend(pw_rows)
            lines.append("")

    return lines


def _frozen_provenance_section(frozen: dict, manifest: dict) -> list[str]:
    freeze_commit = ((frozen.get("run") or {}).get("git") or {}).get("commit", "unknown")
    train_commit = manifest.get("commit", "unknown")
    lines = [
        f"- **Freeze status**: `{frozen.get('status', 'unknown')}`",
        f"- **Freeze commit**: `{freeze_commit}`",
        f"- **Tokenizer training commit**: `{train_commit}`",
        f"- **`tokenizer.json` SHA-256**: `{frozen.get('tokenizer_json_sha256', 'unknown')}`",
        f"- **Gate report SHA-256**: `{frozen.get('gate_sha256', 'unknown')}` (`{frozen.get('gate_path', 'reports/tokenizer/gate.json')}`)",
        f"- **Experiment 2 report SHA-256**: `{frozen.get('exp2_sha256', 'unknown')}` (`{frozen.get('exp2_path', 'reports/exp2/bpb.json')}`)",
    ]
    heldout_dirs = (manifest.get("heldout") or {}).get("dirs") or {}
    if isinstance(heldout_dirs, dict) and heldout_dirs:
        for hdir, info in sorted(heldout_dirs.items()):
            if isinstance(info, dict) and info.get("manifest_sha256"):
                lines.append(f"- **Held-out manifest (`{hdir}`) SHA-256**: `{info['manifest_sha256']}`")
    return lines


def tokenizer_card(frozen_dir: Path, gate: dict, exp2: dict, hub_cfg: dict | None = None) -> str:
    """Render the Hugging Face Hub `README.md` tokenizer card for a frozen tokenizer."""
    frozen = json.loads((frozen_dir / "FROZEN.json").read_text(encoding="utf-8"))
    manifest_path = frozen_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    name = str(frozen["name"])
    status = str(frozen.get("status", "provisional"))
    vocab_size = frozen.get("vocab_size", manifest.get("vocab_size", "unknown"))

    org, repo = resolve_tokenizer_repo(hub_cfg)
    repo_id = f"{org}/{repo}" if org else f"<org>/{repo}"

    if status == "provisional":
        banner = (
            "> **Status: Provisional freeze.** Selected by Experiment 2 (150M iso-body BPB screening). "
            "The vocabulary may change after Experiment 5 (500M confirmation, which tests at least the top-2 "
            "vocabularies). Private release only until finalised and all training source licences are verified."
        )
    else:
        banner = (
            "> **Status: Final freeze.** Vocabulary confirmed for pretraining and public release "
            "under Apache 2.0 (see ADR 0002 and ADR 0007)."
        )

    lines: list[str] = [
        "---",
        "license: apache-2.0",
        "language:",
        "- ro",
        "- en",
        "library_name: transformers",
        "tags:",
        "- tokenizer",
        "---",
        "",
        f"# {repo} (`{name}`)",
        "",
        banner,
        "",
        "## Usage",
        "",
        "```python",
        "from transformers import AutoTokenizer",
        "",
        f'tok = AutoTokenizer.from_pretrained("{repo_id}")',
        "```",
        "",
        (
            "When tokenizing raw pretraining text, encode literal special-token strings (such as `<think>`) as "
            "ordinary text (`tok.backend_tokenizer.encode_special_tokens = True` / `rai.tokenization.encode_raw`)."
        ),
        "",
        "## Design (ADR 0002)",
        "",
        (
            f"- **Algorithm**: Byte-level BPE (`tokenizers`, `byte_fallback=False`), vocabulary size `{vocab_size}` "
            f"(including `{len(special_tokens())}` fixed special tokens at IDs `0..{N_SPECIAL - 1}`)."
        ),
        (
            f"- **Normaliser**: Unicode NFC followed by Romanian cedilla-to-comma-below mapping (`ş/ţ/Ş/Ţ` → `ș/ț/Ș/Ț`), "
            f"repeated `{NORMALIZE_ROUNDS}` rounds. Case and all diacritics are preserved."
        ),
        (
            "- **Pre-tokeniser**: Llama-3-style split regex without English contractions, single digits (`\\p{N}`), "
            "followed by `ByteLevel(add_prefix_space=False, use_regex=False)`."
        ),
        (
            "- **Chat template**: ChatML (`<|im_start|>{role}\\n...<|im_end|>`) supporting tool definitions "
            "(`<tools>`), tool calls (`<tool_call>`), tool responses (`<tool_response>`), and reasoning traces "
            "(`<think>`); role names remain plain text."
        ),
        (
            "- **Transformers compatibility**: `tokenizer_config.json` uses `PreTrainedTokenizerFast` and "
            "`additional_special_tokens` for compatibility across Transformers 4.x/vLLM and Transformers 5.x."
        ),
        "",
        "### Reserved special tokens (IDs 0–127)",
        "",
        *_special_token_table(),
        "",
        "## Compression gate (`reports/tokenizer/gate.json`)",
        "",
        *_gate_section(name, gate),
        "## Vocabulary choice — Experiment 2 (`reports/exp2/bpb.json`)",
        "",
        *_exp2_section(exp2, frozen),
        "## Provenance",
        "",
        *_frozen_provenance_section(frozen, manifest),
        "",
    ]
    return "\n".join(lines)
