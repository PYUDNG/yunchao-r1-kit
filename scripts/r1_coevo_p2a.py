#!/usr/bin/env python3
"""Writes the frozen 40-run P2-A execution plan without running training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_p2a import (  # noqa: E402
    check_confirm_is_disjoint,
    command_for_run,
    final_candidates,
    load_protocol,
    paired_blocks,
    plan_runs,
    stage_groups,
    training_games,
    validate_plan,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "experiments" / "r1-coevolution-p2a.json",
    )
    parser.add_argument(
        "--repo", type=Path, default=Path("/root/autodl-tmp/coevo-p2a/repo")
    )
    parser.add_argument(
        "--run-root", type=Path, default=Path("/root/autodl-tmp/coevo-p2a")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    runs = plan_runs(protocol)
    validate_plan(protocol, runs)
    check_confirm_is_disjoint(protocol)
    payload = {
        "protocol": protocol["protocol"],
        "prior_development_protocol": "r1-coevolution-p1a-stress-v1",
        "confirmation": protocol["confirmation"],
        "training_games": training_games(protocol, runs),
        "confirmed_but_not_run": True,
        "final_candidates": [
            {
                **row,
                "expected_path": (
                    args.run_root
                    / next(run for run in runs if run["id"] == row["run_id"])[
                        "output_rel"
                    ]
                    / "latest.pt"
                ).as_posix(),
            }
            for row in final_candidates(protocol)
        ],
        "paired_blocks": paired_blocks(protocol),
        "stages": [
            {
                "replicate": group[0]["replicate"],
                "generation": group[0]["generation"],
                "role": group[0]["role"],
                "runs": [
                    {
                        "id": run["id"],
                        "name": run["name"],
                        "seed": run["seed"],
                        "parent_ref": run["parent_ref"],
                        "opponent_refs": run["opponent_refs"],
                        "output_dir": (
                            args.run_root / run["output_rel"]
                        ).as_posix(),
                        "command": command_for_run(
                            protocol,
                            runs,
                            run,
                            repo=args.repo,
                            run_root=args.run_root,
                        ),
                    }
                    for run in group
                ],
            }
            for group in stage_groups(runs)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"saved {args.out}; runs={len(runs)} stages={len(payload['stages'])} "
        f"games={payload['training_games']['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
