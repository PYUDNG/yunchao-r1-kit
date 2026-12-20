#!/usr/bin/env python3
"""Read-only critic calibration report for an R1 diagnostic records dump."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.generator_calibration import critic_calibration_report  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="R1 生成器只读 critic 校准")
    parser.add_argument(
        "--records",
        type=Path,
        default=ROOT / "checkpoints/r1/diagnostics/signal-v1/records.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "checkpoints/r1/diagnostics/generator-readonly-v1/signal-v1-calibration.json",
    )
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在，拒绝覆盖：{args.output}")
    with np.load(args.records, allow_pickle=False) as loaded:
        records = {key: loaded[key] for key in loaded.files}
    report = critic_calibration_report(
        records, gae_lambda=args.gae_lambda, gamma=args.gamma
    )
    payload = {
        "diagnostic": "r1-generator-critic-calibration-v1",
        "scope": (
            "read-only descriptive calibration of recorded old-value and recomputed "
            "GAE targets against actual terminal returns; no training or model update; "
            "not a policy-quality measurement or independent confirmation"
        ),
        "records_path": str(args.records.resolve()),
        "records_sha256": _sha256(args.records),
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
        "report": _json_safe(report),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    old = report["predictors"]["old_value"]["overall"]
    gae = report["predictors"]["gae_target"]["overall"]
    print(
        f"saved {args.output}; decisions={report['decisions']} "
        f"old_value_ev={old['explained_variance']:.4f} "
        f"gae_target_ev={gae['explained_variance']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
