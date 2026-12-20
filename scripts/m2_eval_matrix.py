#!/usr/bin/env python3
"""Runs the M2 strength matrix cell-by-cell with resumable JSON cache files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.engine import EngineClient  # noqa: E402
from ml.evaluate import evaluate_matchup  # noqa: E402
from ml.games import ALL_EVENTS, parse_event_choices  # noqa: E402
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


def cell_path(
    out_dir: Path,
    players: int,
    event: str,
    opponent: str,
) -> Path:
    return out_dir / f"p{players}-e{event}-o{opponent}.json"


def run_cell(
    client: EngineClient,
    model: Any,
    *,
    out_dir: Path,
    checkpoint: Path,
    checkpoint_sha256: str,
    players: int,
    event: str,
    opponent: str,
    games: int,
    seed_base: str,
    overwrite: bool,
) -> dict[str, Any]:
    path = cell_path(out_dir, players, event, opponent)
    if path.is_file() and not overwrite:
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = payload.get("result")
        if (
            isinstance(result, dict)
            and payload.get("checkpoint_sha256") == checkpoint_sha256
            and payload.get("games") == games
            and payload.get("seed") == seed_base
        ):
            print(f"cached {path.name}", flush=True)
            return result
    result = evaluate_matchup(
        client,
        model,
        players=players,
        opponent=opponent,
        games=games,
        seed_base=seed_base,
        event=event,
    )
    payload = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "games": games,
        "seed": seed_base,
        "result": result,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"evaluated {path.name}: rank_score={result['model_mean_rank_score']:.2f} "
        f"CI=[{result['model_ci95_low']:.2f}, {result['model_ci95_high']:.2f}]",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="M2 可恢复的分人数/事件/基线评测矩阵")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--players", type=parse_players, default=(2, 3, 4, 5, 6, 7, 8))
    parser.add_argument("--events", type=parse_events, default=ALL_EVENTS)
    parser.add_argument(
        "--cells",
        nargs="+",
        default=None,
        help="可选：用 players:event 指定单元，例如 2:valuable_one 8:april_fool",
    )
    parser.add_argument(
        "--opponents",
        type=parse_opponents,
        default=("random", "greedy", "timeout"),
    )
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--seed", default="m2-eval")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()

    if args.games < 1:
        parser.error("games 必须为正数")
    device = resolve_device(args.device)
    model, metadata = load_model(args.checkpoint)
    model.to(device)
    checkpoint_sha256 = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"checkpoint={args.checkpoint} model={metadata.get('name', 'unknown')} "
        f"iteration={metadata.get('iteration', '?')} "
        f"feature_version={model.config.feature_version} sha256={checkpoint_sha256}",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    if args.cells:
        cells: list[tuple[int, str]] = []
        for text in args.cells:
            try:
                players_text, event = text.split(":", 1)
                players = int(players_text)
            except ValueError as error:
                parser.error(f"无效单元 {text!r}，格式应为 players:event")
                raise error
            if players < 2 or players > 8:
                parser.error(f"无效人数 {players}")
            if event not in ALL_EVENTS:
                parser.error(f"无效事件 {event}")
            cells.append((players, event))
        cells = sorted(set(cells))
    else:
        cells = [
            (players, event)
            for players in args.players
            for event in args.events
        ]
    with EngineClient() as client:
        for players, event in cells:
            for opponent in args.opponents:
                results.append(
                    run_cell(
                        client,
                        model,
                        out_dir=args.out_dir,
                        checkpoint=args.checkpoint,
                        checkpoint_sha256=checkpoint_sha256,
                        players=players,
                        event=event,
                        opponent=opponent,
                        games=args.games,
                        seed_base=args.seed,
                        overwrite=args.overwrite,
                    )
                )
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "cells": [[players, event] for players, event in cells],
        "players": list(args.players),
        "events": list(args.events),
        "opponents": list(args.opponents),
        "games": args.games,
        "seed": args.seed,
        "results": results,
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"summary: {summary_path}", flush=True)
    if args.gate:
        failed = [result for result in results if result["model_ci95_low"] <= 0.0]
        if failed:
            print(
                "M2 strength gate failed: 以下组合的 95% 置信区间下界未大于 0",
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
        print("M2 strength matrix gate passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
