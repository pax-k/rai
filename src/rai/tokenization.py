"""Tokenizer definition shared by training, tests and evaluation (ADR 0002).

Special tokens take fixed IDs 0..127, in the order below, in every tokenizer
we train. Changing names or order after the freeze breaks every checkpoint,
so tests pin them.
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

from rai.text import CEDILLA_TO_COMMA

# Llama-3-style split without English contractions, digits one at a time.
SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

BOS, EOS, PAD = "<|begin_of_text|>", "<|end_of_text|>", "<|pad|>"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"

NAMED_SPECIAL_TOKENS: dict[str, list[str]] = {
    "document": [BOS, EOS, PAD],
    # Chat turns, ChatML style: <|im_start|>{role}\n ... <|im_end|>
    # Roles (system, user, assistant, tool) stay plain text.
    "chat": [IM_START, IM_END],
    # Tool definitions in the system turn, calls by the assistant, results back.
    "tools": ["<tools>", "</tools>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"],
    # Reasoning traces.
    "reasoning": ["<think>", "</think>"],
    # Code: fill-in-the-middle and repository-level context.
    "code": ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"],
    # Placeholders for a possible vision model in year 2.
    "vision": ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"],
}
N_SPECIAL = 128


def special_tokens() -> list[str]:
    named = [t for group in NAMED_SPECIAL_TOKENS.values() for t in group]
    reserved = [f"<|reserved_{i}|>" for i in range(N_SPECIAL - len(named))]
    return named + reserved


# rai.text.normalize also turns cedillas stacked on a mapped ș/ț into comma-below marks. The tokenizer's
# normalisers cannot express that, so it repeats "NFC, then the cedilla mapping": NORMALIZE_ROUNDS rounds
# match rai.text.normalize when one letter carries at most that many cedilla marks in all (a precomposed
# ş counts as one). On text rai.text.normalize has already processed every round is a no-op, so the
# pipeline and the tokenizer see the same text; raw text should go through rai.text.normalize first.
NORMALIZE_ROUNDS = 2


def build_tokenizer() -> Tokenizer:
    """An untrained byte-level BPE with our normaliser and pre-tokeniser."""
    tok = Tokenizer(models.BPE(byte_fallback=False))
    one_round = [normalizers.NFC()] + [normalizers.Replace(a, b) for a, b in CEDILLA_TO_COMMA.items()]
    tok.normalizer = normalizers.Sequence(one_round * NORMALIZE_ROUNDS)
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


CHAT_TEMPLATE_PATH = Path(__file__).with_name("chat_template.jinja")


def save_hf(tok: Tokenizer, out: Path) -> None:
    """Save in transformers format, with the chat template, for trainers and eval."""
    from transformers import PreTrainedTokenizerFast

    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=BOS,
        eos_token=EOS,
        pad_token=PAD,
        additional_special_tokens=[t for t in special_tokens() if t not in (BOS, EOS, PAD)],
    )
    hf.chat_template = CHAT_TEMPLATE_PATH.read_text()
    hf.save_pretrained(str(out))


def encode_raw(tok: Tokenizer, text: str) -> list[int]:
    """Token IDs for raw text, with literal special-token strings (a page containing `<think>`) encoded as
    ordinary text, never as the special token. The flag is set for this call only: `tokenizer.json` does
    not store it, and chat templates need special tokens matched."""
    before = tok.encode_special_tokens
    tok.encode_special_tokens = True
    try:
        return tok.encode(text, add_special_tokens=False).ids
    finally:
        tok.encode_special_tokens = before


def encode_raw_batch(tok: Tokenizer, texts: list[str]) -> list[list[int]]:
    """`encode_raw` for many texts at once (the Rust side parallelises the batch)."""
    before = tok.encode_special_tokens
    tok.encode_special_tokens = True
    try:
        return [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    finally:
        tok.encode_special_tokens = before


def check_special_ids(tok: Tokenizer) -> None:
    """Raise ValueError if any of the 128 special tokens does not hold its pinned ID (0..127)."""
    for i, t in enumerate(special_tokens()):
        actual = tok.token_to_id(t)
        if actual != i:
            raise ValueError(f"special token {t} has ID {actual}, expected {i}")


def normalize_tokenizer_config_for_compat(cfg: dict) -> dict:
    """Return a copy of `tokenizer_config.json` compatible with Transformers 4.x/vLLM and 5.x.

    Transformers 5.x emits `"tokenizer_class": "TokenizersBackend"`, `"backend": "tokenizers"`,
    and `"extra_special_tokens": [...]`, which fail on Transformers 4.x and older vLLM/SGLang.
    Rewriting to `"PreTrainedTokenizerFast"` with `"additional_special_tokens"` loads identically
    on both Transformers 4.x and 5.x.
    """
    out = dict(cfg)
    if out.get("tokenizer_class") == "TokenizersBackend" or not out.get("tokenizer_class"):
        out["tokenizer_class"] = "PreTrainedTokenizerFast"
    out.pop("backend", None)
    extra = out.pop("extra_special_tokens", None)
    if extra is not None and "additional_special_tokens" not in out:
        if isinstance(extra, dict):
            out["additional_special_tokens"] = list(extra.values())
        else:
            out["additional_special_tokens"] = list(extra)
    return out


def check_tokenizer_dir(tok_dir: Path, *, require_compat: bool = False) -> dict:
    """Validate tokenizer files, pinned special IDs, and `AutoTokenizer.from_pretrained` parity."""
    from transformers import AutoTokenizer

    required = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    missing = [name for name in required if not (tok_dir / name).is_file()]
    if missing:
        raise ValueError(f"missing required tokenizer file(s) in {tok_dir}: {', '.join(missing)}")

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    check_special_ids(tok)
    vocab_size = tok.get_vocab_size()

    cfg = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise TypeError(f"tokenizer_config.json in {tok_dir} must be a JSON object")
    if require_compat:
        if cfg.get("tokenizer_class") == "TokenizersBackend":
            raise ValueError("tokenizer_config.json locks in Transformers 5.x-only TokenizersBackend")
        if cfg.get("tokenizer_class") != "PreTrainedTokenizerFast":
            raise ValueError(
                f"tokenizer_config.json tokenizer_class is {cfg.get('tokenizer_class')!r}, "
                "expected 'PreTrainedTokenizerFast'"
            )
        if isinstance(cfg.get("extra_special_tokens"), list):
            raise ValueError("tokenizer_config.json uses Transformers 5.x-only list extra_special_tokens")

    template_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
    if not template_text.strip():
        raise ValueError(f"chat_template.jinja in {tok_dir} is empty")

    hf = AutoTokenizer.from_pretrained(str(tok_dir))
    if len(hf) != vocab_size:
        raise ValueError(f"AutoTokenizer len ({len(hf)}) != tokenizer.json vocab_size ({vocab_size})")
    if hf.bos_token_id != 0 or hf.bos_token != BOS:
        raise ValueError(f"AutoTokenizer BOS mismatch: token={hf.bos_token!r}, id={hf.bos_token_id}")
    if hf.eos_token_id != 1 or hf.eos_token != EOS:
        raise ValueError(f"AutoTokenizer EOS mismatch: token={hf.eos_token!r}, id={hf.eos_token_id}")
    if hf.pad_token_id != 2 or hf.pad_token != PAD:
        raise ValueError(f"AutoTokenizer PAD mismatch: token={hf.pad_token!r}, id={hf.pad_token_id}")
    if hf.chat_template != template_text:
        raise ValueError("AutoTokenizer chat_template does not match chat_template.jinja")
    for i, t in enumerate(special_tokens()):
        hf_id = hf.convert_tokens_to_ids(t)
        if hf_id != i:
            raise ValueError(f"AutoTokenizer special token {t} has ID {hf_id}, expected {i}")

    return {"vocab_size": vocab_size, "tokenizer_class": cfg.get("tokenizer_class")}
