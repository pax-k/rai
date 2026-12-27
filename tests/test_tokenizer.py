import pytest
from tokenizers import pre_tokenizers, trainers

from rollm.io import iter_texts
from rollm.tokenization import (
    BOS,
    EOS,
    IM_END,
    IM_START,
    N_SPECIAL,
    NAMED_SPECIAL_TOKENS,
    PAD,
    build_tokenizer,
    save_hf,
    special_tokens,
)

FIXTURES = ["tests/fixtures/src_a/docs.jsonl", "tests/fixtures/src_b/docs.jsonl"]

# Pinned: changing any of these after the freeze breaks every checkpoint.
PINNED_IDS = {
    BOS: 0, EOS: 1, PAD: 2, IM_START: 3, IM_END: 4,
    "<tools>": 5, "<tool_call>": 7, "<tool_response>": 9, "<think>": 11, "</think>": 12,
    "<|fim_prefix|>": 13, "<|vision_start|>": 19, "<|reserved_0|>": 22, "<|reserved_105|>": 127,
}


@pytest.fixture(scope="module")
def tok():
    t = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=600, min_frequency=1, special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    t.train_from_iterator(iter_texts(FIXTURES), trainer=trainer)
    return t


def test_special_token_list():
    specials = special_tokens()
    assert len(specials) == N_SPECIAL == len(set(specials))
    named = [t for g in NAMED_SPECIAL_TOKENS.values() for t in g]
    assert specials[: len(named)] == named


def test_special_token_ids_pinned(tok):
    for t, i in PINNED_IDS.items():
        assert tok.token_to_id(t) == i, t
    assert [tok.id_to_token(i) for i in range(N_SPECIAL)] == special_tokens()


def test_each_special_is_one_token(tok):
    for t in special_tokens():
        assert tok.encode(t).ids == [tok.token_to_id(t)], t


def test_roundtrip_romanian_and_digits(tok):
    s = "Ștefan a plătit 1234 lei în 2026, într-o zi."
    enc = tok.encode(s)
    assert tok.decode(enc.ids) == s
    assert [t for t in enc.tokens if t.isdigit()] == list("12342026")


def test_cedilla_normalised(tok):
    assert tok.decode(tok.encode("Ştefan").ids) == "Ștefan"


def test_chat_template(tok, tmp_path):
    from transformers import AutoTokenizer

    save_hf(tok, tmp_path)
    hf = AutoTokenizer.from_pretrained(str(tmp_path))
    tools = [{"type": "function", "function": {"name": "cauta_lege", "parameters": {"type": "object"}}}]
    messages = [
        {"role": "system", "content": "Ești un asistent."},
        {"role": "user", "content": "Ce spune articolul 1?"},
        {"role": "assistant", "reasoning_content": "Caut legea.",
         "tool_calls": [{"name": "cauta_lege", "arguments": {"articol": 1}}]},
        {"role": "tool", "content": "Art. 1: ..."},
    ]
    text = hf.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
    assert text.startswith("<|im_start|>system\nEști un asistent.\n\n# Tools\n\n<tools>\n")
    assert "<think>\nCaut legea.\n</think>\n" in text
    assert '<tool_call>\n{"name": "cauta_lege", "arguments": {"articol": 1}}\n</tool_call><|im_end|>' in text
    assert "<|im_start|>tool\n<tool_response>\nArt. 1: ...\n</tool_response><|im_end|>\n" in text
    assert text.endswith("<|im_start|>assistant\n")
    ids = hf(text, add_special_tokens=False)["input_ids"]
    assert ids.count(hf.convert_tokens_to_ids(IM_START)) == 5
    assert hf.decode(ids) == text
