#!/usr/bin/env python3
"""Paired search comparison for the M3 value-training pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.analysis import ModelAnalyzer  # noqa: E402
from ml.engine import EngineClient  # noqa: E402
from ml.games import parse_event_choices  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.search import SearchConfig  # noqa: E402
from ml.search_compare import (  # noqa: E402
    combine_comparison_groups,
    compare_search_checkpoints,
)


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


def build_output(
    *,
    identity: dict[str, Any],
    groups: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "protocol": identity,
        "groups": groups,
        "aggregate": {
            "parent_vs_direct": combine_comparison_groups(
                groups,
                "parent_vs_direct",
            ),
            "candidate_vs_direct": combine_comparison_groups(
                groups,
                "candidate_vs_direct",
            ),
            "candidate_vs_parent": combine_comparison_groups(
                groups,
                "candidate_vs_parent",
            ),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": code_commit(),
        "git_dirty": code_dirty(),
    }


def print_comparison(label: str, comparison: dict[str, Any]) -> None:
    print(
        f"  {label}: 差值 {comparison['mean_diff']:+.2f}，"
        f"95% CI [{comparison['diff_ci95_low']:.2f}, "
        f"{comparison['diff_ci95_high']:.2f}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 搜索分支价值训练配对比较")
    parser.add_argument("--parent", required=True, help="训练前检查点")
    parser.add_argument("--candidate", required=True, help="训练后检查点")
    parser.add_argument("--players", type=parse_players, default=(2, 4, 8))
    parser.add_argument("--events", default="none,valuable_one")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--budget-ms", type=int, default=1000)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--min-probability", type=float, default=0.01)
    parser.add_argument("--min-relative-probability", type=float, default=0.25)
    parser.add_argument("--min-switch-gain", type=float, default=50.0)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument(
        "--phases",
        type=parse_phases,
        default=("initial", "normal", "selection"),
    )
    parser.add_argument("--seed-base", default="m3-search")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument(
        "--out",
        default=str(
            ROOT
            / "checkpoints"
            / "m3"
            / "search-train"
            / "pilot"
            / "search-compare.json"
        ),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    events = parse_event_choices(args.events)
    if "random" in events:
        parser.error("搜索强度矩阵需要已结算事件，请使用显式事件列表")
    if args.pairs < 1:
        parser.error("pairs 必须为正数")
    parent = Path(args.parent)
    candidate = Path(args.candidate)
    for path in (parent, candidate):
        if not path.is_file():
            parser.error(f"检查点不存在：{path}")
    search_config = SearchConfig(
        budget_ms=args.budget_ms,
        max_samples=args.max_samples,
        min_probability=args.min_probability,
        min_relative_probability=args.min_relative_probability,
        min_switch_gain=args.min_switch_gain,
        min_samples=args.min_samples,
    )
    search_config.validate()
    identity = {
        "kind": "m3-search-training-paired-compare",
        "parent": {
            "path": str(parent),
            "sha256": file_sha256(parent),
        },
        "candidate": {
            "path": str(candidate),
            "sha256": file_sha256(candidate),
        },
        "players": list(args.players),
        "events": list(events),
        "pairs": int(args.pairs),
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
        "max_steps": int(args.max_steps),
    }
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    groups: list[dict[str, Any]] = []
    completed: set[tuple[int, str]] = set()
    if args.resume and output_path.is_file():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing.get("protocol") != identity:
            parser.error("已有输出与当前比较配置不一致，请换输出路径")
        groups = list(existing.get("groups", []))
        completed = {
            (int(group["players"]), str(group["event"])) for group in groups
        }
        print(f"继续已有结果：{len(groups)} 个分组")

    with EngineClient() as client:
        parent_analyzer = ModelAnalyzer(parent)
        candidate_analyzer = ModelAnalyzer(candidate)
        for players in args.players:
            for event in events:
                label = (players, event)
                if label in completed:
                    print(f"跳过已完成：{players} 人 / {event}")
                    continue
                print(f"比较：{players} 人 / {event} / {args.pairs} 对")
                result = compare_search_checkpoints(
                    client,
                    parent_analyzer,
                    candidate_analyzer,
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
                print_comparison(
                    "候选搜索 - 父搜索",
                    result["candidate_vs_parent"],
                )
                print_comparison(
                    "候选搜索 - 直接",
                    result["candidate_vs_direct"],
                )
                print_comparison(
                    "父搜索 - 直接",
                    result["parent_vs_direct"],
                )
                output_path.write_text(
                    json.dumps(
                        build_output(identity=identity, groups=groups),
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
    final = build_output(identity=identity, groups=groups)
    output_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("总体：")
    print_comparison(
        "候选搜索 - 父搜索",
        final["aggregate"]["candidate_vs_parent"],
    )
    print_comparison(
        "候选搜索 - 直接",
        final["aggregate"]["candidate_vs_direct"],
    )
    print_comparison(
        "父搜索 - 直接",
        final["aggregate"]["parent_vs_direct"],
    )
    print(f"结果已写入：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
