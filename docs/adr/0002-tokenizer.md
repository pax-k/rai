# ADR 0002: Own byte-level BPE tokenizer

Status: proposed (for 20 January 2027)

## Decision
Train our own **byte-level BPE** with Hugging Face `tokenizers`:

- Normaliser: Unicode NFC; cedilla ş/ţ/Ş/Ţ → comma-below ș/ț/Ș/Ț. Never lowercase, never strip diacritics.
- Pre-tokeniser: Llama-3-style regex without English contractions; **digits split one by one**; then byte level.
- **128 special tokens with fixed IDs 0–127**, named now because a frozen tokenizer is hard to change
  (`src/rollm/tokenization.py`, pinned by `tests/test_tokenizer.py`):
  - document: `<|begin_of_text|>`, `<|end_of_text|>`, `<|pad|>`
  - chat (ChatML): `<|im_start|>`, `<|im_end|>`; roles stay plain text
  - tools: `<tools>`, `</tools>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`
  - reasoning: `<think>`, `</think>`
  - code: fill-in-the-middle (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`),
    `<|repo_name|>`, `<|file_sep|>`
  - vision placeholders for year 2: `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`
  - `<|reserved_0|>` … `<|reserved_105|>` for anything unforeseen
- A chat template (`src/rollm/chat_template.jinja`) ships with every tokenizer: ChatML with tool
  definitions, tool calls, tool responses and reasoning traces.
- Vocabulary chosen by experiment: 64k, 96k and 128k, trained on a sample with **45–50% Romanian**
  by characters.
- Judged by characters per token on curated legal text and Wikipedia (`tokenizer/chars_per_token.py`),
  then by 150M-model downstream scores.

## Why
- Byte level means no character is ever unknown.
- Neurograf's 80k tokenizer reaches 4.33 characters per token on Romanian against 3.22 for Llama 3.
- Extending a foreign tokenizer gave no downstream gain at 1B (Purason et al.).
- LLMic stripped case and diacritics and cannot write correct Romanian.
- Every capability added after pretraining (chat, tools, reasoning, code infilling) needs its markers.
  Reserving them now avoids resizing embeddings and retraining the tokenizer later. ChatML is the
  format most open tooling already supports.

## Open item
- When pretraining data is tokenized, literal special-token strings in raw text (a web page that
  contains `<think>`) must be encoded as ordinary text, not as the special token.

## Reopen if
- The April gate's tokenizer criterion fails: at least 20% fewer tokens than the baselines on curated Romanian.
