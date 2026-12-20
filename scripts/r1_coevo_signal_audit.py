#!/usr/bin/env python3
"""Summarizes a stored read-only learning-signal dump without touching models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_signal_audit import analyze_signal_records  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.overwrite:
        parser.error("输出已存在；确认覆盖时传 --overwrite")
    with np.load(args.records, allow_pickle=False) as payload:
        result = analyze_signal_records({key: payload[key] for key in payload.files})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.out)
    raw = result["raw_advantage_decomposition"]
    normalized = result["normalized_advantage_decomposition"]
    print(
        json.dumps(
            {
                "records": result["records"],
                "games": result["games"],
                "player_games": result["player_games"],
                "raw_within_player_game_share": raw[
                    "varies_within_player_game_share"
                ],
                "normalized_within_player_game_share": normalized[
                    "varies_within_player_game_share"
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
