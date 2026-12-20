#!/usr/bin/env python3
"""Paired search-vs-direct strength evaluation for M3.

Every pair uses the same engine seed, event, and search seat.  The search run
has one searched seat; the direct run has all seats controlled by the direct
policy.  Results are written after every player/event group so a long matrix
can be resumed without discarding completed cells.
"""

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

from ml.analysis import ModelAnalyzer  # noqa: E402
from ml.engine import EngineClient  # noqa: E402
from ml.games import parse_event_choices  # noqa: E402
from ml.paths import default_model_path  # noqa: E402
from ml.search import SearchConfig  # noqa: E402
from ml.search_eval import evaluate_search_vs_direct  # noqa: E402


def parse_players(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value < 2 or value > 8 for value in values):
        raise argparse.ArgumentTypeError("players 必须是 2~8 的逗号分隔列表")
    return values


def parse_phases(text: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    allowed = {"initial", "normal", "selection"}
    if not values or any(value not in allowed for value in values):
        raise argparse.ArgumentTypeError("phases 必须是 initial,normal,selection 的列表")
    return values


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def combine_groups(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Pools group-level paired differences exactly from mean and std."""
    pairs = [int(group["pairs"]) for group in groups]
    total = int(sum(pairs))
    if total == 0:
        return {"pairs": 0}
    means = np.asarray([float(group["mean_diff"]) for group in groups])
    stds = np.asarray([float(group["diff_std"]) for group in groups])
    counts = np.asarray(pairs, dtype=np.float64)
    overall_mean = float(np.sum(means * counts) / total)
    sum_squares = float(
        np.sum(counts * (means - overall_mean) ** 2)
        + np.sum(np.maximum(counts - 1.0, 0.0) * stds**2)
    )
    standard_error = (sum_squares / max(total - 1, 1) / total) ** 0.5
    return {
        "pairs": total,
        "search_mean_rank_score": float(
            np.sum(
                [
                    float(group["search_mean_rank_score"]) * int(group["pairs"])
                    for group in groups
                ]
            )
            / total
        ),
        "direct_mean_rank_score": float(
            np.sum(
                [
                    float(group["direct_mean_rank_score"]) * int(group["pairs"])
                    for group in groups
                ]
            )
            / total
        ),
        "mean_diff": overall_mean,
        "diff_ci95_low": overall_mean - 1.96 * standard_error,
        "diff_ci95_high": overall_mean + 1.96 * standard_error,
    }


def aggregate_search_stats(groups: list[dict[str, Any]]) -> dict[str, Any]:
    total: dict[str, Any] = {
        "search_requests": 0,
        "search_effective": 0,
        "search_fallbacks": 0,
        "search_changes": 0,
        "search_samples": 0,
        "search_rollouts": 0,
        "search_elapsed_ms": 0.0,
        "search_fallback_reasons": {},
    }
    for group in groups:
        stats = group.get("search", {})
        for key in total:
            if key == "search_fallback_reasons":
                for reason, count in stats.get(key, {}).items():
                    total[key][reason] = int(total[key].get(reason, 0)) + int(count)
            else:
                total[key] += stats.get(key, 0)
    return total


def build_output(
    *,
    checkpoint: Path,
    identity: dict[str, Any],
    groups: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "protocol": identity,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": file_sha256(checkpoint),
        },
        "groups": groups,
        "aggregate": combine_groups(groups),
        "search": aggregate_search_stats(groups),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 搜索对直接模型的配对强度评测")
    parser.add_argument(
        "--checkpoint",
        default=str(default_model_path()),
        help="模型检查点（默认优先 M2 latest）",
    )
    parser.add_argument("--players", type=parse_players, default=(2, 4, 8))
    parser.add_argument("--events", default="none")
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--budget-ms", type=int, default=1000)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--min-probability", type=float, default=0.01)
    parser.add_argument("--min-relative-probability", type=float, default=0.25)
    parser.add_argument("--min-switch-gain", type=float, default=50.0)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument(
        "--leaf-value-mode",
        choices=("normalized", "raw"),
        default="normalized",
    )
    parser.add_argument(
        "--phases",
        type=parse_phases,
        default=("initial", "normal", "selection"),
    )
    parser.add_argument("--seed-base", default="m3-search")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument(
        "--out",
        default=str(ROOT / "checkpoints" / "m3" / "search-eval.json"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.pairs < 1:
        parser.error("pairs 必须为正数")
    events = parse_event_choices(args.events)
    if "random" in events:
        parser.error("搜索强度矩阵需要已结算事件，请使用显式事件列表")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"检查点不存在：{checkpoint}")

    search_config = SearchConfig(
        budget_ms=args.budget_ms,
        max_samples=args.max_samples,
        min_probability=args.min_probability,
        min_relative_probability=args.min_relative_probability,
        min_switch_gain=args.min_switch_gain,
        min_samples=args.min_samples,
        normalize_leaf_value=args.leaf_value_mode == "normalized",
    )
    search_config.validate()
    identity = {
        "kind": "m3-search-strength",
        "players": list(args.players),
        "events": list(events),
        "pairs": args.pairs,
        "search_config": {
            "budget_ms": search_config.budget_ms,
            "max_candidates": search_config.max_candidates,
            "max_samples": search_config.max_samples,
            "min_probability": search_config.min_probability,
            "min_relative_probability": search_config.min_relative_probability,
            "min_switch_gain": search_config.min_switch_gain,
            "min_samples": search_config.min_samples,
            "normalize_leaf_value": search_config.normalize_leaf_value,
        },
        "search_phases": list(args.phases),
        "seed_base": args.seed_base,
        "max_steps": args.max_steps,
    }
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    groups: list[dict[str, Any]] = []
    completed: set[tuple[int, str]] = set()
    if args.resume and output_path.is_file():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing.get("protocol") != identity:
            parser.error("已有输出与当前评测配置不一致，请换输出路径")
        groups = list(existing.get("groups", []))
        completed = {
            (int(group["players"]), str(group["event"])) for group in groups
        }
        print(f"继续已有结果：{len(groups)} 个分组")

    with EngineClient() as client:
        analyzer = ModelAnalyzer(checkpoint)
        for players in args.players:
            for event in events:
                label = (players, event)
                if label in completed:
                    print(f"跳过已完成：{players} 人 / {event}")
                    continue
                print(f"评测：{players} 人 / {event} / {args.pairs} 对")
                result = evaluate_search_vs_direct(
                    client,
                    analyzer,
                    players=players,
                    event=event,
                    pairs=args.pairs,
                    seed_base=args.seed_base,
                    search_config=search_config,
                    search_phases=args.phases,
                    max_steps=args.max_steps,
                )
                groups.append(result)
                completed.add(label)
                output = build_output(
                    checkpoint=checkpoint,
                    identity=identity,
                    groups=groups,
                )
                output_path.write_text(
                    json.dumps(output, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"  mean diff {result['mean_diff']:+.2f}, "
                    f"95% CI [{result['diff_ci95_low']:.2f}, "
                    f"{result['diff_ci95_high']:.2f}], "
                    f"有效搜索 {result['search']['search_effective']}"
                )

    final = build_output(
        checkpoint=checkpoint,
        identity=identity,
        groups=groups,
    )
    output_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    aggregate = final["aggregate"]
    print(
        f"汇总：{aggregate['pairs']} 对，差值 {aggregate['mean_diff']:+.2f}，"
        f"95% CI [{aggregate['diff_ci95_low']:.2f}, "
        f"{aggregate['diff_ci95_high']:.2f}]"
    )
    print(f"结果已写入：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
