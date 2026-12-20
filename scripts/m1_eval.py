#!/usr/bin/env python3
"""Evaluates a checkpoint against engine baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.engine import EngineClient  # noqa: E402
from ml.evaluate import evaluate_model  # noqa: E402
from ml.games import parse_event_choices  # noqa: E402
from ml.model import load_model  # noqa: E402


def parse_players(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value < 2 or value > 8 for value in values):
        raise argparse.ArgumentTypeError("players 必须是 2~8 的逗号分隔列表")
    return values


def parse_opponents(text: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    if not values or any(value not in {"random", "greedy", "timeout"} for value in values):
        raise argparse.ArgumentTypeError("opponents 只能包含 random/greedy/timeout")
    return values


def parse_events(text: str) -> tuple[str, ...]:
    try:
        return parse_event_choices(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("请求了 CUDA，但当前环境没有可用的 CUDA GPU")
    return device


def main() -> int:
    parser = argparse.ArgumentParser(description="模型基线联赛评测")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--games", type=int, default=60, help="每个（人数，基线）组合的局数")
    parser.add_argument("--players", type=parse_players, default=(2, 4, 5))
    parser.add_argument(
        "--events",
        type=parse_events,
        default=("none",),
        help="all、none、random 或逗号分隔的已结算事件列表",
    )
    parser.add_argument("--opponents", type=parse_opponents, default=("random", "greedy", "timeout"))
    parser.add_argument("--seed", default="m1-eval")
    parser.add_argument("--out", type=Path, default=None, help="可选：评测结果 JSON 路径")
    parser.add_argument("--gate", action="store_true", help="所有组合的 95% 置信区间下界都必须大于 0")
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, metadata = load_model(args.checkpoint)
    model.to(device)
    print(
        f"checkpoint={args.checkpoint} model={metadata.get('name', 'unknown')} "
        f"iteration={metadata.get('iteration', '?')} games={args.games} device={device}"
    )
    client = EngineClient()
    try:
        results = evaluate_model(
            client,
            model,
            players_list=args.players,
            events=args.events,
            opponents=args.opponents,
            games=args.games,
            seed_base=args.seed,
        )
    finally:
        client.close()
    print(
        f"{'players':>7} {'event':>14} {'opponent':>10} {'games':>5} {'rank_score':>11} "
        f"{'95% CI':>20} {'first':>7} {'avg_place':>9} {'baseline':>9}"
    )
    for result in results:
        print(
            f"{result['players']:7d} {result['event']:>14} {result['opponent']:>10} "
            f"{result['games']:5d} "
            f"{result['model_mean_rank_score']:11.2f} "
            f"[{result['model_ci95_low']:7.2f}, {result['model_ci95_high']:7.2f}] "
            f"{result['model_first_rate']:7.3f} "
            f"{result['model_average_place']:9.2f} "
            f"{result['baseline_mean_rank_score']:9.2f}"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "checkpoint": str(args.checkpoint),
                    "players": list(args.players),
                    "events": list(args.events),
                    "opponents": list(args.opponents),
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.gate:
        failed = [result for result in results if result["model_ci95_low"] <= 0.0]
        if failed:
            print(
                "strength gate failed: 以下组合的 95% 置信区间下界未大于 0",
                file=sys.stderr,
            )
            for result in failed:
                print(
                    f"  players={result['players']} event={result['event']} "
                    f"opponent={result['opponent']} "
                    f"ci_low={result['model_ci95_low']:.2f}",
                    file=sys.stderr,
                )
            return 1
        print("strength gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
