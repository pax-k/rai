"""Tests for generation diacritic accuracy & plain-ASCII probe (roadmap E8)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.diacritics import main as diacritics_main
from rai.eval_diacritics import load_diacritic_prompts, score_generations, score_paired_ascii_probe

PROMPTS_PATH = ROOT / "eval/tasks/ro_diacritics/prompts.jsonl"


def test_prompts_file_loads_cleanly() -> None:
    prompts = load_diacritic_prompts(PROMPTS_PATH)
    assert len(prompts) >= 10
    for p in prompts:
        assert p.prompt_diacritics != p.prompt_ascii


def test_score_generations_exact_and_cedilla_detection() -> None:
    refs = ["România are școli și universități bune."]
    perfect = score_generations(refs, refs)
    assert perfect["der"] == 0.0
    assert perfect["wder"] == 0.0
    assert perfect["cedilla_chars"] == 0

    cedilla = score_generations(["România are şcoli şi universităţi bune."], refs)
    assert cedilla["cedilla_chars"] == 3
    assert cedilla["der"] == 0.0  # normalised before DER

    stripped = score_generations(["Romania are scoli si universitati bune."], refs)
    assert stripped["der"] > 0.2
    assert stripped["wder"] > 0.5


def test_paired_ascii_probe_and_cli(tmp_path: Path) -> None:
    refs = ["Știința și educația sunt esențiale."]
    probe = score_paired_ascii_probe(
        diacritics_outputs=refs,
        ascii_outputs=["Stiinta si educatia sunt esentiale."],
        references=refs,
    )
    assert probe["der_delta_ascii_minus_diacritics"] > 0.2
    assert probe["wder_delta_ascii_minus_diacritics"] > 0.5

    prompts = load_diacritic_prompts(PROMPTS_PATH)[:2]
    p_file = tmp_path / "prompts.jsonl"
    p_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": p.id,
                    "domain": p.domain,
                    "prompt_diacritics": p.prompt_diacritics,
                    "reference_continuation": "țărmul Mării Negre.",
                },
                ensure_ascii=False,
            )
            for p in prompts
        )
        + "\n",
        encoding="utf-8",
    )
    preds_file = tmp_path / "preds.jsonl"
    preds_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": p.id,
                    "output_diacritics": "țărmul Mării Negre.",
                    "output_ascii": "tarmul Marii Negre.",
                },
                ensure_ascii=False,
            )
            for p in prompts
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    diacritics_main(["--predictions", str(preds_file), "--prompts", str(p_file), "--out", str(out_dir)])
    scores = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
    assert scores["diacritics_prompt"]["der"] == 0.0
    assert scores["ascii_prompt"]["der"] > 0.2
    assert (out_dir / "manifest.json").is_file()
