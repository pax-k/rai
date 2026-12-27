"""Tokenizer definition shared by training, tests and evaluation (ADR 0002).

Special tokens take fixed IDs 0..127, in the order below, in every tokenizer
we train. Changing names or order after the freeze breaks every checkpoint,
so tests pin them.
"""

from __future__ import annotations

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
