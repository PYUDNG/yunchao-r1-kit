#!/usr/bin/env python3
"""Summarizes the preregistered budget-pilot development comparisons."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_budget_analysis import analyze_budget_protocol  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    result = analyze_budget_protocol(protocol, args.out_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.out)
    print(
        json.dumps(
            {
                name: {
                    "mean": row["domains"]["pooled"]["mean"],
                    "ci95": [
                        row["domains"]["pooled"]["ci95_low"],
                        row["domains"]["pooled"]["ci95_high"],
                    ],
                    "positive_blocks": row["positive_blocks"],
                    "classification": row["classification"],
                }
                for name, row in result["contrasts"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
