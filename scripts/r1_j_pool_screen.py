#!/usr/bin/env python3
"""Pools the two pre-registered R1-J screen summaries and applies ADR-067."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.pooled_duel import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, pool_screen  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", nargs=2, type=Path, required=True)
    parser.add_argument("--labels", nargs=2, default=["s1", "s2"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="确认阶段：每单元 120 局、每种子 7,560 局，并检查无事件/有事件汇总",
    )
    args = parser.parse_args()
    screens = [json.loads(path.read_text(encoding="utf-8")) for path in args.screen]
    result = pool_screen(
        screens,
        labels=list(args.labels),
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        confirm=args.confirm,
    )
    result["screen_files"] = [str(path) for path in args.screen]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(args.out)
    print(json.dumps(result["gate"], ensure_ascii=False), flush=True)
    aggregate = result["pooled"]["aggregate"]
    print(
        f"pooled mean={aggregate['candidate_mean_normalized_score']:.3f} "
        f"CI=[{aggregate['candidate_normalized_ci95_low']:.3f},"
        f"{aggregate['candidate_normalized_ci95_high']:.3f}] "
        f"games={aggregate['games']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
