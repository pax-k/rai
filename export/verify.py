"""Verify exported release artifacts against the Rai contract (public-release Phase 3)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from rai.export.verify import verify_export_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--chat-template", type=Path, default=Path("src/rai/chat_template.jinja"))
    args = ap.parse_args(argv)

    rep = verify_export_dir(
        args.export_dir,
        expected_chat_template=args.chat_template if args.chat_template.is_file() else None,
    )
    print(json.dumps(asdict(rep), indent=2))
    if not rep.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
