---
title: Rai — Romanian LLM Preview
emoji: 🇷🇴
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
license: apache-2.0
pinned: false
short_description: Interactive Base Completion preview for Rai (Romanian LLM built from scratch)
---

# Rai — Romanian LLM Preview (`rai-llm/rai-chat`)

Interactive Gradio playground for **Rai** (`Qwen3ForCausalLM` + `bpe-96k-ro70` byte-level BPE tokenizer with built-in `ş/ţ → ș/ț` normalization).

- **Current mode (`RAI_MODEL_MODE=base`):** Base model text completion preview for `rai-llm/rai-150m-base` (`150m-bpe-96k-ro70-s0`, 240M total params, 3B tokens, pre-SFT).
- **Future mode (`RAI_MODEL_MODE=instruct`):** Switch `RAI_MODEL_ID` to `rai-llm/rai-1b-instruct` and `RAI_MODEL_MODE=instruct` to enable full ChatML / `<think>` conversational chat.
- Source code & evaluation reports: https://github.com/pax-k/rai
