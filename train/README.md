# train/

Training configs and launch scripts. Prototype framework: nanotron ([ADR 0004](../docs/adr/0004-training-framework.md)),
which reads datatrove's tokenized output directly. Scale-up framework (Megatron Core or
TorchTitan) is chosen once the EuroHPC machine is known. Model shapes and the size ladder:
[ADR 0005](../docs/adr/0005-architecture-and-size-ladder.md).
