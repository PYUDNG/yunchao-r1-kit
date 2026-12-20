#!/usr/bin/env python3
"""Merges grouped paired-comparison JSONs and checks the M2 paired gates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pooled_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(int(result["pairs"]) for result in results)
    if total == 0:
        return {
            "pairs": 0,
            "new_mean_rank_score": 0.0,
            "old_mean_rank_score": 0.0,
            "mean_diff": 0.0,
            "diff_std": 0.0,
            "diff_ci95_low": 0.0,
            "diff_ci95_high": 0.0,
        }
    mean = sum(result["mean_diff"] * result["pairs"] for result in results) / total
    new_mean = (
        sum(result["new_mean_rank_score"] * result["pairs"] for result in results)
        / total
    )
    old_mean = (
        sum(result["old_mean_rank_score"] * result["pairs"] for result in results)
        / total
    )
    within = sum(
        (result["pairs"] - 1) * result["diff_std"] ** 2 for result in results
    )
    between = sum(
        result["pairs"] * (result["mean_diff"] - mean) ** 2 for result in results
    )
    variance = (within + between) / (total - 1) if total > 1 else 0.0
    standard_error = math.sqrt(variance / total) if total > 0 else 0.0
    return {
        "pairs": total,
        "new_mean_rank_score": new_mean,
        "old_mean_rank_score": old_mean,
        "mean_diff": mean,
        "diff_std": math.sqrt(variance),
        "diff_ci95_low": mean - 1.96 * standard_error,
        "diff_ci95_high": mean + 1.96 * standard_error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="合并分组配对比较并应用 M2 门槛")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    sources: list[str] = []
    for path in args.inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sources.append(str(path))
        comparison = payload.get("comparison", payload)
        results.extend(comparison.get("results", []))
    none_results = [result for result in results if result["event"] == "none"]
    event_results = [result for result in results if result["event"] != "none"]
    summary = {
        "sources": sources,
        "cells": len(results),
        "aggregate_none": pooled_stats(none_results),
        "aggregate_events": pooled_stats(event_results),
        "results": results,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    for label in ("none", "events"):
        aggregate = summary[f"aggregate_{label}"]
        print(
            f"aggregate {label}: pairs={aggregate['pairs']} "
            f"new={aggregate['new_mean_rank_score']:.2f} "
            f"old={aggregate['old_mean_rank_score']:.2f} "
            f"diff={aggregate['mean_diff']:.2f} "
            f"CI=[{aggregate['diff_ci95_low']:.2f}, "
            f"{aggregate['diff_ci95_high']:.2f}]"
        )
    if args.gate:
        failures = []
        none_stats = summary["aggregate_none"]
        events_stats = summary["aggregate_events"]
        if none_stats["pairs"] and none_stats["diff_ci95_low"] <= -5.0:
            failures.append("no-event diff CI low <= -5.0")
        if not events_stats["pairs"] or events_stats["diff_ci95_low"] <= 0.0:
            failures.append("event diff CI low <= 0")
        if failures:
            print("M2 paired gate failed:", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            return 1
        print("M2 paired gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
