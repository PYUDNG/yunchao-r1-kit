#!/usr/bin/env python3
"""Summarizes the preregistered read-only generation-trajectory diagnostic."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_generation_trace import (  # noqa: E402
    analyze_protocol,
    summarize_training_logs,
)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--training-out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    result = analyze_protocol(protocol, args.out_dir)
    _write(args.out, result)
    training = summarize_training_logs(
        args.log_dir,
        manifest["runs"],
        iterations=int(manifest["training"]["iterations"]),
    )
    _write(args.training_out, training)
    pooled = result["across_runs"]["pooled"]
    print(json.dumps({
        "snapshot_curve": pooled["mean_curve"],
        "post_cutoff_change": pooled["post_cutoff_change"],
        "early_gain_to_cutoff": pooled["early_gain_to_cutoff"],
        "end_vs_parent": pooled["end_vs_parent"],
        "preregistered_read": result["preregistered_read"],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
