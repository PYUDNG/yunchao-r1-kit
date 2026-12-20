#!/usr/bin/env python3
"""Validates the frozen budget protocol and resolves post-training hashes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_budget_pilot import (  # noqa: E402
    build_evaluation_protocol,
    load_preregistration,
)
from ml.coevo_stress import load_protocol  # noqa: E402


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate")
    check.add_argument("--protocol", type=Path, required=True)
    build = sub.add_parser("make-eval-protocol")
    build.add_argument("--protocol", type=Path, required=True)
    build.add_argument("--trained-models", type=Path, required=True)
    build.add_argument("--root", type=Path, default=ROOT)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    preregistration = load_preregistration(args.protocol)
    if args.command == "validate":
        print(
            json.dumps(
                {
                    "protocol": preregistration["protocol"],
                    "blocks": len(preregistration["blocks"]),
                    "runs": len(preregistration["runs"]),
                    "candidates": len(preregistration["candidates"]),
                    "training_games": preregistration["training_totals"][
                        "total_training_games"
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.out.exists() and not args.overwrite:
        parser.error("输出已存在；确认覆盖时传 --overwrite")
    trained = json.loads(args.trained_models.read_text(encoding="utf-8"))
    resolved = build_evaluation_protocol(
        preregistration, trained, root=args.root
    )
    _write(args.out, resolved)
    checked = load_protocol(args.out)
    print(
        json.dumps(
            {
                "protocol": checked["protocol"],
                "targets": 1 + len(checked["candidates"]),
                "tasks": (1 + len(checked["candidates"]))
                * (len(checked["opponents"]) + len(checked["mixed"]["players"])),
                "total_games": (1 + len(checked["candidates"]))
                * int(preregistration["evaluation"]["games_per_target"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
