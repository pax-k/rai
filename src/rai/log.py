"""Structured run logger writing human-readable stderr and JSONL events to a run directory (roadmap F3)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class RunLogger:
    """Lightweight structured logger for pipeline, tokenizer, train, and eval stage scripts."""

    def __init__(self, stage: str, run_dir: str | Path | None = None, *, stream=None):
        self.stage = stage
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.stream = stream if stream is not None else sys.stderr
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._jsonl_path: Path | None = self.run_dir / "events.jsonl"
        else:
            self._jsonl_path = None

    def log(self, level: str, message: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": level.upper(),
            "stage": self.stage,
            "msg": message,
            **fields,
        }
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        line = f"[{record['level']}] {self.stage}: {message}" + (f" ({extra})" if extra else "")
        print(line, file=self.stream)
        if self._jsonl_path is not None:
            with self._jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def info(self, message: str, **fields: Any) -> dict[str, Any]:
        return self.log("INFO", message, **fields)

    def warning(self, message: str, **fields: Any) -> dict[str, Any]:
        return self.log("WARNING", message, **fields)

    def error(self, message: str, **fields: Any) -> dict[str, Any]:
        return self.log("ERROR", message, **fields)
