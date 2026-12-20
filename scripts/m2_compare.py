#!/usr/bin/env python3
"""Compares two checkpoints on identical M2 event/no-event games."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.compare import compare_models, paired_gate_failures  # noqa: E402
from ml.engine import EngineClient  # noqa: E402
from ml.games import ALL_EVENTS, parse_event_choices  # noqa: E402
from ml.model import load_model  # noqa: E402


def parse_players(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value < 2 or value > 8 for value in values):
        raise argparse.ArgumentTypeError("players 必须是 2~8 的逗号分隔列表")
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
    parser = argparse.ArgumentParser(description="M2 两个检查点的同种子配对比较")
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--players", type=parse_players, default=(2, 3, 4, 5, 6, 7, 8))
    parser.add_argument(
        "--events",
        type=parse_events,
        default=ALL_EVENTS,
        help="all、none 或逗号分隔的事件列表",
    )
    parser.add_argument("--opponent", default="greedy")
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--seed", default="m2-compare")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.opponent not in {"random", "greedy", "timeout"}:
        parser.error("opponent 只能是 random/greedy/timeout")

    device = resolve_device(args.device)
    new_model, new_metadata = load_model(args.new)
    old_model, old_metadata = load_model(args.old)
    new_model.to(device)
    old_model.to(device)
    print(
        f"new={args.new} ({new_metadata.get('name', 'unknown')} "
        f"feature v{new_model.config.feature_version}) "
        f"old={args.old} ({old_metadata.get('name', 'unknown')} "
        f"feature v{old_model.config.feature_version}) "
        f"events={args.events} games={args.games} device={device}"
    )
    client = EngineClient()
    try:
        comparison = compare_models(
            client,
            new_model,
            old_model,
            players_list=args.players,
            events=args.events,
            opponent=args.opponent,
            games=args.games,
            seed_base=args.seed,
        )
    finally:
        client.close()
    print(
        f"{'players':>7} {'event':>14} {'pairs':>5} {'new':>8} {'old':>8} "
        f"{'diff':>8} {'95% CI':>20}"
    )
    for result in comparison["results"]:
        print(
            f"{result['players']:7d} {result['event']:>14} {result['pairs']:5d} "
            f"{result['new_mean_rank_score']:8.2f} "
            f"{result['old_mean_rank_score']:8.2f} "
            f"{result['mean_diff']:8.2f} "
            f"[{result['diff_ci95_low']:7.2f}, {result['diff_ci95_high']:7.2f}]"
        )
    for label in ("none", "events"):
        aggregate = comparison[f"aggregate_{label}"]
        print(
            f"aggregate {label}: pairs={aggregate['pairs']} "
            f"new={aggregate['new_mean_rank_score']:.2f} "
            f"old={aggregate['old_mean_rank_score']:.2f} "
            f"diff={aggregate['mean_diff']:.2f} "
            f"CI=[{aggregate['diff_ci95_low']:.2f}, "
            f"{aggregate['diff_ci95_high']:.2f}]"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "new_checkpoint": str(args.new),
                    "old_checkpoint": str(args.old),
                    "players": list(args.players),
                    "events": list(args.events),
                    "opponent": args.opponent,
                    "games": args.games,
                    "comparison": comparison,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.gate:
        failures = paired_gate_failures(comparison)
        if failures:
            print("M2 paired gate failed:", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            return 1
        print("M2 paired gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
