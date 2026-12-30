"""Gradio playground for Rai (Base Completion preview for 150M + Instruct Chat ready for 1B+).

Environment variables:
    RAI_MODEL_ID   Hugging Face repo ID or local path (default: rai-llm/rai-150m-base)
    RAI_MODEL_MODE "base" (default, text completion) or "instruct" (ChatML chat)
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("RAI_MODEL_ID", "rai-llm/rai-150m-base")
MODEL_MODE = os.environ.get("RAI_MODEL_MODE", "base").strip().lower()

_MODEL = None
_TOKENIZER = None
_LOAD_ERROR: str | None = None
_LOCK = threading.Lock()

BASE_EXAMPLES = [
    ["România este un stat situat în sud-estul Europei Centrale, pe cursul inferior al Dunării,"],
    ["Art. 1. — (1) Prezenta lege stabilește cadrul juridic privind accesul liber la informațiile de interes public."],
    ["Definiție: Un număr prim este un număr natural mai mare decât 1 care"],
    ["def normalize_romanian(text: str) -> str:\n    \"\"\"Convert legacy cedilla diacritics to comma-below.\"\"\"\n"],
    ["In machine learning, tokenization directly affects training efficiency because"],
]


def _device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def load_model():
    global _MODEL, _TOKENIZER, _LOAD_ERROR
    if _MODEL is not None and _TOKENIZER is not None:
        return _MODEL, _TOKENIZER
    with _LOCK:
        if _MODEL is not None and _TOKENIZER is not None:
            return _MODEL, _TOKENIZER
        try:
            device, dtype = _device_and_dtype()
            tok = AutoTokenizer.from_pretrained(MODEL_ID)
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
            model.to(device)
            model.eval()
            _TOKENIZER = tok
            _MODEL = model
            _LOAD_ERROR = None
            return _MODEL, _TOKENIZER
        except Exception as exc:
            _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(
                f"Could not load `{MODEL_ID}` ({_LOAD_ERROR}). "
                "Make sure the model repo is public on Hugging Face or set RAI_MODEL_ID."
            ) from exc


def complete_stream(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> Iterator[tuple[str, str]]:
    if not prompt or not prompt.strip():
        yield "", "Introdu un text de început (prompt)."
        return

    try:
        model, tok = load_model()
    except RuntimeError as exc:
        yield "", str(exc)
        return

    device = next(model.parameters()).device
    encoded = tok(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    prompt_tokens = int(input_ids.shape[1])

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    do_sample = temperature > 0.0
    gen_kwargs = {
        "input_ids": input_ids,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "repetition_penalty": float(repetition_penalty),
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        "streamer": streamer,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    t0 = time.perf_counter()
    error_holder: list[Exception] = []

    def _run() -> None:
        try:
            with torch.inference_mode():
                model.generate(**gen_kwargs)
        except Exception as err:  # noqa: BLE001
            error_holder.append(err)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    generated = ""
    for chunk in streamer:
        generated += chunk
        elapsed = max(time.perf_counter() - t0, 1e-3)
        out_tokens = len(tok.encode(generated, add_special_tokens=False))
        status = (
            f"Prompt: {prompt_tokens} tok | Generat: {out_tokens} tok | "
            f"{out_tokens / elapsed:.1f} tok/s | device: {device.type}"
        )
        yield prompt + generated, status

    thread.join()
    if error_holder:
        yield prompt + generated, f"Generation error: {error_holder[0]}"
        return

    elapsed = max(time.perf_counter() - t0, 1e-3)
    out_tokens = len(tok.encode(generated, add_special_tokens=False))
    cpt = len(generated) / out_tokens if out_tokens else 0.0
    yield (
        prompt + generated,
        (
            f"Gata — Prompt: {prompt_tokens} tok | Generat: {out_tokens} tok ({cpt:.2f} chars/tok) | "
            f"{out_tokens / elapsed:.1f} tok/s | {elapsed:.2f}s ({device.type})"
        ),
    )


def chat_stream(
    message: str,
    history: list[dict],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Iterator[str]:
    model, tok = load_model()
    device = next(model.parameters()).device
    messages = [*history, {"role": "user", "content": message}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    do_sample = temperature > 0.0
    gen_kwargs = {
        "input_ids": input_ids,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        "streamer": streamer,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    thread = threading.Thread(target=lambda: model.generate(**gen_kwargs), daemon=True)
    thread.start()
    acc = ""
    for chunk in streamer:
        acc += chunk
        yield acc
    thread.join()


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Rai — Romanian LLM Preview") as demo:
        gr.Markdown(
            f"""
            # 🇷🇴 Rai — Romanian LLM Preview
            **Model:** `{MODEL_ID}` · **Mode:** `{MODEL_MODE}` · **Tokenizer:** `bpe-96k-ro70` (NFC + `ş/ţ → ș/ț`)

            > **Note:** `150m-bpe-96k-ro70-s0` is a **150M-body Base model** (240M total params, trained on 3B tokens, pre-SFT)
            > from Experiment 2. It **continues text** rather than following chat instructions.
            > Full Instruct Chat launches with `rai-1b-instruct`.
            """
        )

        if MODEL_MODE == "instruct":
            gr.ChatInterface(
                fn=chat_stream,
                type="messages",
                additional_inputs=[
                    gr.Slider(32, 1024, value=256, step=16, label="Max new tokens"),
                    gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature"),
                    gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p"),
                ],
            )
        else:
            with gr.Row():
                with gr.Column(scale=2):
                    prompt_box = gr.Textbox(
                        label="Prompt (text de continuat)",
                        placeholder="Scrie începutul unui paragraf în română, engleză, cod sau matematică…",
                        lines=5,
                        value=BASE_EXAMPLES[0][0],
                    )
                    with gr.Row():
                        run_btn = gr.Button("Continuă textul", variant="primary")
                        clear_btn = gr.ClearButton(value="Șterge")
                with gr.Column(scale=1):
                    max_tokens = gr.Slider(16, 512, value=160, step=16, label="Max new tokens")
                    temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature (0 = greedy)")
                    top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p")
                    rep_pen = gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="Repetition penalty")

            output_box = gr.Textbox(label="Text generat (Prompt + Continuare)", lines=10)
            status_box = gr.Markdown("")
            clear_btn.add([prompt_box, output_box, status_box])

            run_btn.click(
                fn=complete_stream,
                inputs=[prompt_box, max_tokens, temperature, top_p, rep_pen],
                outputs=[output_box, status_box],
            )
            gr.Examples(examples=BASE_EXAMPLES, inputs=[prompt_box], label="Exemple rapide")

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
