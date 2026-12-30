"""Config-driven post-training pipeline (SFT & DPO) for Rai.

Pure library modules used by the thin CLI entrypoints in `posttrain/`:
- `schema`: canonical SFT & DPO JSONL schemas and I/O helpers
- `config`: strict YAML recipe parsing and validation
- `ingest`: format adapters for external datasets and third-party synthetic generators
- `generate`: resumable OpenAI-compatible seed-grounded SFT & multi-sample DPO generation
- `judge`: deterministic quality checks, optional rubric judge, and DPO preference pair builder
- `prepare`: hygiene (`rai.text`), licence gate, dedup, decontamination, length filter, split
- `train`: config-driven SFT/DPO trainer wrapper, assistant-only loss masking, compatibility checks
"""

from rai.posttrain.quality import (
    BlindDecontamIndex,
    MinHashLSH,
    PilotRubricConfig,
    audit_sft_jsonl,
    compute_iaa,
    validate_pilot_record,
)
from rai.posttrain.schema import (
    VALID_METHODS,
    VALID_ROLES,
    StrictJSONError,
    canonical_record_id,
    iter_jsonl,
    validate_dpo_record,
    validate_record,
    validate_sft_record,
    write_jsonl,
)

__all__ = [
    "VALID_METHODS",
    "VALID_ROLES",
    "BlindDecontamIndex",
    "MinHashLSH",
    "PilotRubricConfig",
    "StrictJSONError",
    "audit_sft_jsonl",
    "canonical_record_id",
    "compute_iaa",
    "iter_jsonl",
    "validate_dpo_record",
    "validate_pilot_record",
    "validate_record",
    "validate_sft_record",
    "write_jsonl",
]
