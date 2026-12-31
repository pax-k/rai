# Architecture decision records

| ADR | Decision |
|---|---|
| [0001](0001-data-pipeline.md) | Data pipeline on datatrove; cross-source dedup first; CNP masking |
| [0002](0002-tokenizer.md) | Own byte-level BPE; 128 named special tokens; ChatML chat template |
| [0003](0003-evaluation.md) | One harness; Romanian and English suites |
| [0004](0004-training-framework.md) | nanotron for the prototype; Megatron Core or TorchTitan at scale; AdamW, WSD, µP, bf16 |
| [0005](0005-architecture-and-size-ladder.md) | Dense Llama-style decoder; 4k context; 150M, 500M, 1B ladder |
| [0006](0006-prototype-mix-and-april-gate.md) | 20B-token mix, about 40% Romanian; the April gate |
| [0007](0007-hugging-face-hub.md) | Releases on the Hugging Face Hub: what is public, what stays private |
| [0008](0008-development-process.md) | Development process: Spec Kit with a constitution; Hypothesis property tests; not PDD Kit |
| [0009](0009-inference-infrastructure.md) | Inference infrastructure: vLLM / llama.cpp, hardened OpenAI gateway, multi-target export, observability |
| [0010](0010-community-compute-and-diloco.md) | Community compute network: Tailscale mesh, sole-operator VPS coordinator, and `torchft` + `torchtitan` DiLoCo |
