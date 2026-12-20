#!/usr/bin/env python3
"""Replays GAE on existing read-only rollout records; never trains or writes weights."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_gae_replay import (  # noqa: E402
    DEFAULT_LAMBDAS,
    load_replay_records,
    replay_gae_records,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.overwrite:
        parser.error("输出已存在；确认覆盖时传 --overwrite")
    result = replay_gae_records(
        load_replay_records(args.records), lambdas=args.lambdas, gamma=args.gamma
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.out)
    primary = result["by_lambda"]["0.95"]
    print(
        json.dumps(
            {
                "records": result["records"],
                "player_games": result["player_games"],
                "lambda": primary["lambda"],
                "gamma": primary["gamma"],
                "raw_advantage_std": primary["raw_advantage"]["std"],
                "raw_within_player_game_share": primary[
                    "raw_advantage_decomposition"
                ]["varies_within_player_game_share"],
                "legacy_identity_check": result["by_lambda"]["1.00"][
                    "legacy_identity_check"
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
