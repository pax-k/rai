"""TorchTitan `qwen3` flavor registry and deterministic sharded dataset adapter for Rai (ADR 0010).

Imports Rai's single-source-of-truth shapes from `src/rai/model_shapes.py` so prototype (`150m`,
`500m`, `1b`) and scale-up (`3b-deep`, `3b-balanced`, `8b`, `8b-deep`) models register directly
into TorchTitan without duplicating architectural numbers.

Also implements `RaiShardedTokenDataset` for Rai's raw `<u2`/`<u4` `tokens.ds` + `manifest.json`
format (`train/tokenize.py`), partitioning sequences deterministically across DiLoCo replicas
`(replica_id, group_size)` and local FSDP2 ranks `(dp_rank, dp_world_size)`.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rai.compute.torchtitan import ALL_SHAPES, flavor_name, qwen3_model_args, shard_indices_for_replica

DEFAULT_VOCAB_SIZE = 96_000


def configured_vocab_size(vocab_size: int | None = None) -> int:
    """Resolve vocab_size from explicit arg or `RAI_VOCAB_SIZE` environment variable."""
    if vocab_size is not None:
        return int(vocab_size)
    raw = os.environ.get("RAI_VOCAB_SIZE", "").strip()
    return int(raw) if raw else DEFAULT_VOCAB_SIZE


def rai_qwen3_flavor_specs(vocab_size: int | None = None) -> dict[str, dict[str, Any]]:
    """Return `{flavor_name: qwen3_model_args_dict}` for every Rai shape."""
    resolved_vocab = configured_vocab_size(vocab_size)
    return {flavor_name(name): qwen3_model_args(shape, vocab_size=resolved_vocab) for name, shape in ALL_SHAPES.items()}


def register_with_torchtitan(vocab_size: int | None = None) -> list[str]:
    """Register Rai's `qwen3` flavors into an installed `torchtitan` registry.

    Returns the list of registered flavor names. Raises `ImportError` if `torchtitan` is not
    installed in the current environment (e.g. CPU-only dev machines).
    """
    from torchtitan.models.qwen3 import qwen3_configs  # type: ignore[import-not-found]
    from torchtitan.models.qwen3.model.args import Qwen3ModelArgs  # type: ignore[import-not-found]

    resolved_vocab = configured_vocab_size(vocab_size)
    registered: list[str] = []
    for fname, kwargs in rai_qwen3_flavor_specs(vocab_size=resolved_vocab).items():
        # Filter to fields accepted by the installed TorchTitan version's Qwen3ModelArgs.
        valid_fields = getattr(Qwen3ModelArgs, "__dataclass_fields__", {})
        filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
        qwen3_configs[fname] = Qwen3ModelArgs(**filtered)
        registered.append(fname)
    return registered


def build_rai_sharded_dataloader(
    *,
    dataset_path: str | Path,
    seq_len: int,
    batch_size: int = 1,
    dp_rank: int = 0,
    dp_world_size: int = 1,
    replica_id: int = 0,
    group_size: int = 1,
    **_kwargs: Any,
) -> Any:
    """Build a TorchTitan-compatible dataloader over Rai's `tokens.ds` + `manifest.json` shards."""
    ds = RaiShardedTokenDataset(
        dataset_path,
        seq_len=seq_len,
        replica_id=replica_id,
        group_size=group_size,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
    )
    try:
        import torch
        from torch.utils.data import DataLoader, IterableDataset

        class _TorchRaiIterableDataset(IterableDataset):
            def __iter__(self):
                for x, y in ds:
                    yield {"input": torch.tensor(x, dtype=torch.long)}, torch.tensor(y, dtype=torch.long)

        return DataLoader(_TorchRaiIterableDataset(), batch_size=batch_size)
    except ImportError:
        return ds


def register_dataset_with_torchtitan() -> bool:
    """Register Rai's `rai_sharded` dataset/dataloader hook into an installed `torchtitan` registry.

    Returns True if registered into TorchTitan's dataset registry, False if no supported registry
    module is present.
    """
    try:
        from torchtitan.datasets import hf_datasets  # type: ignore[import-not-found]
    except ImportError:
        return False

    datasets_map = getattr(hf_datasets, "DATASETS", None)
    if not isinstance(datasets_map, dict):
        return False

    dataset_config_cls = getattr(hf_datasets, "DatasetConfig", None)
    if dataset_config_cls is not None:
        datasets_map["rai_sharded"] = dataset_config_cls(
            path="rai_sharded",
            loader=build_rai_sharded_dataloader,
            sample_processor=None,
        )
    else:
        datasets_map["rai_sharded"] = {
            "path": "rai_sharded",
            "loader": build_rai_sharded_dataloader,
        }
    return True


def auto_register(vocab_size: int | None = None) -> dict[str, Any]:
    """Auto-register Rai `qwen3` flavors and `rai_sharded` dataset when imported by TorchTitan."""
    resolved_vocab = configured_vocab_size(vocab_size)
    flavors: list[str] = []
    dataset_registered = False
    try:
        flavors = register_with_torchtitan(vocab_size=resolved_vocab)
    except ImportError:
        flavors = []
    try:
        dataset_registered = register_dataset_with_torchtitan()
    except ImportError:
        dataset_registered = False
    return {
        "vocab_size": resolved_vocab,
        "flavors": flavors,
        "dataset_registered": dataset_registered,
    }


class RaiShardedTokenDataset:
    """Deterministic zero-overlap sequence reader over Rai's `tokens.ds` + `manifest.json` shards.

    Each DiLoCo replica `(replica_id, group_size)` receives a disjoint stride of chunks, further
    sub-partitioned by local FSDP2 rank `(dp_rank, dp_world_size)`. Works without requiring
    `torch` so it can be unit- and property-tested offline on any machine.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        seq_len: int,
        replica_id: int = 0,
        group_size: int = 1,
        dp_rank: int = 0,
        dp_world_size: int = 1,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        manifest_path = self.shard_dir / "manifest.json"
        tokens_path = self.shard_dir / "tokens.ds"
        if not manifest_path.is_file() or not tokens_path.is_file():
            raise FileNotFoundError(f"expected tokens.ds and manifest.json in {self.shard_dir}")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.tokens_path = tokens_path
        self.token_size = int(self.manifest["token_size_in_bytes"])
        if self.token_size not in (2, 4):
            raise ValueError(f"unsupported token_size_in_bytes: {self.token_size}")
        self.fmt_char = "H" if self.token_size == 2 else "I"
        self.total_tokens = int(self.manifest["tokens"])
        self.seq_len = int(seq_len)
        self.chunk_tokens = self.seq_len + 1
        self.total_chunks = self.total_tokens // self.chunk_tokens

        if dp_world_size < 1 or not (0 <= dp_rank < dp_world_size):
            raise ValueError(f"invalid dp_rank/dp_world_size: {dp_rank}/{dp_world_size}")

        # Flatten (replica_id, dp_rank) into one global disjoint stride over total_chunks.
        self.global_world = group_size * dp_world_size
        self.global_rank = replica_id * dp_world_size + dp_rank
        self._chunk_indices = shard_indices_for_replica(self.total_chunks, self.global_rank, self.global_world)

    def __len__(self) -> int:
        return len(self._chunk_indices)

    def __iter__(self) -> Iterator[tuple[list[int], list[int]]]:
        byte_width = self.chunk_tokens * self.token_size
        unpack_fmt = f"<{self.chunk_tokens}{self.fmt_char}"
        with self.tokens_path.open("rb") as f:
            for chunk_idx in self._chunk_indices:
                f.seek(chunk_idx * byte_width)
                raw = f.read(byte_width)
                if len(raw) < byte_width:
                    break
                toks = list(struct.unpack(unpack_fmt, raw))
                yield toks[:-1], toks[1:]


# Auto-register Rai Qwen3 flavors and `rai_sharded` dataset when TorchTitan imports
# `job.custom_config_module = "compute.rai_torchtitan_models"`.
AUTO_REGISTRATION_STATUS = auto_register()
