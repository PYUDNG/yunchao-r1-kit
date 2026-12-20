#!/usr/bin/env python3
"""Runs the R1 candidate-vs-incumbent strength ladder with resumable cells."""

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

from ml.duel import evaluate_duel_cell, summarize_duel_cells  # noqa: E402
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


def cell_path(out_dir: Path, players: int, event: str) -> Path:
    return out_dir / f"p{players}-e{event}.json"


def run_cell(
    client: EngineClient,
    candidate_model: Any,
    incumbent_model: Any,
    *,
    out_dir: Path,
    candidate: Path,
    incumbent: Path,
    candidate_sha256: str,
    incumbent_sha256: str,
    players: int,
    event: str,
    games: int,
    seed_base: str,
    candidate_seats: int,
    overwrite: bool,
) -> dict[str, Any]:
    path = cell_path(out_dir, players, event)
    if path.is_file() and not overwrite:
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = payload.get("result")
        if (
            isinstance(result, dict)
            and payload.get("candidate_sha256") == candidate_sha256
            and payload.get("incumbent_sha256") == incumbent_sha256
            and payload.get("games") == games
            and payload.get("seed") == seed_base
            and payload.get("candidate_seats") == candidate_seats
        ):
            print(f"cached {path.name}", flush=True)
            return result
    result = evaluate_duel_cell(
        client,
        candidate_model,
        incumbent_model,
        players=players,
        event=event,
        games=games,
        seed_base=seed_base,
        candidate_seats=candidate_seats,
    )
    payload = {
        "candidate": str(candidate),
        "incumbent": str(incumbent),
        "candidate_sha256": candidate_sha256,
        "incumbent_sha256": incumbent_sha256,
        "games": games,
        "seed": seed_base,
        "candidate_seats": candidate_seats,
        "result": result,
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    print(
        f"evaluated {path.name}: n={result['games']} "
        f"norm={result['candidate_mean_normalized_score']:.2f} "
        f"CI=[{result['candidate_normalized_ci95_low']:.2f}, "
        f"{result['candidate_normalized_ci95_high']:.2f}] "
        f"first={result['candidate_first_rate']:.1%} "
        f"place={result['candidate_average_place']:.2f}",
        flush=True,
    )
    return result


def print_summary(summary: dict[str, Any]) -> None:
    for label in ("aggregate", "aggregate_none", "aggregate_events"):
        row = summary[label]
        print(
            f"{label}: games={row['games']} "
            f"norm={row['candidate_mean_normalized_score']:.2f} "
            f"CI=[{row['candidate_normalized_ci95_low']:.2f}, "
            f"{row['candidate_normalized_ci95_high']:.2f}] "
            f"first={row['candidate_first_rate']:.1%} "
            f"place={row['candidate_average_place']:.2f}"
        )
    print("by players:")
    for row in summary["by_players"]:
        print(
            f"  p{row['players']}: games={row['games']} "
            f"norm={row['candidate_mean_normalized_score']:.2f} "
            f"CI=[{row['candidate_normalized_ci95_low']:.2f}, "
            f"{row['candidate_normalized_ci95_high']:.2f}] "
            f"first={row['candidate_first_rate']:.1%}"
        )
    print("by event:")
    for row in summary["by_event"]:
        print(
            f"  {row['event']}: games={row['games']} "
            f"norm={row['candidate_mean_normalized_score']:.2f} "
            f"CI=[{row['candidate_normalized_ci95_low']:.2f}, "
            f"{row['candidate_normalized_ci95_high']:.2f}] "
            f"first={row['candidate_first_rate']:.1%}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="R1 检查点间直接配对强度标尺")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--players", type=parse_players, default=(2, 3, 4, 5, 6, 7, 8))
    parser.add_argument("--events", type=parse_events, default=ALL_EVENTS)
    parser.add_argument(
        "--cells",
        nargs="+",
        default=None,
        help="可选：用 players:event 指定单元，例如 2:none 8:april_fool",
    )
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", default="r1-duel")
    parser.add_argument("--candidate-seats", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.games < 1:
        parser.error("games 必须为正数")
    if args.threads < 0:
        parser.error("threads 不能为负数")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    candidate_model, candidate_metadata = load_model(args.candidate)
    incumbent_model, incumbent_metadata = load_model(args.incumbent)
    candidate_model.to(device)
    incumbent_model.to(device)
    candidate_sha256 = hashlib.sha256(args.candidate.read_bytes()).hexdigest()
    incumbent_sha256 = hashlib.sha256(args.incumbent.read_bytes()).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"candidate={args.candidate} "
        f"({candidate_metadata.get('name', 'unknown')} "
        f"feature_v{candidate_model.config.feature_version}) "
        f"sha256={candidate_sha256}",
        flush=True,
    )
    print(
        f"incumbent={args.incumbent} "
        f"({incumbent_metadata.get('name', 'unknown')} "
        f"feature_v{incumbent_model.config.feature_version}) "
        f"sha256={incumbent_sha256}",
        flush=True,
    )
    print(
        f"games={args.games} seed={args.seed} "
        f"candidate_seats={args.candidate_seats} device={device}",
        flush=True,
    )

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

    results: list[dict[str, Any]] = []
    with EngineClient() as client:
        for players, event in cells:
            results.append(
                run_cell(
                    client,
                    candidate_model,
                    incumbent_model,
                    out_dir=args.out_dir,
                    candidate=args.candidate,
                    incumbent=args.incumbent,
                    candidate_sha256=candidate_sha256,
                    incumbent_sha256=incumbent_sha256,
                    players=players,
                    event=event,
                    games=args.games,
                    seed_base=args.seed,
                    candidate_seats=args.candidate_seats,
                    overwrite=args.overwrite,
                )
            )
    summaries = summarize_duel_cells(results)
    summary = {
        "protocol": "single-seat deterministic argmax checkpoint-vs-checkpoint duel",
        "primary_metric": "candidate normalized rank score = rank_score / (players - 1)",
        "normalized_score_range": [-100.0, 100.0],
        "candidate": str(args.candidate),
        "candidate_sha256": candidate_sha256,
        "candidate_name": candidate_metadata.get("name", "unknown"),
        "candidate_iteration": candidate_metadata.get("iteration"),
        "candidate_feature_version": candidate_model.config.feature_version,
        "incumbent": str(args.incumbent),
        "incumbent_sha256": incumbent_sha256,
        "incumbent_name": incumbent_metadata.get("name", "unknown"),
        "incumbent_iteration": incumbent_metadata.get("iteration"),
        "incumbent_feature_version": incumbent_model.config.feature_version,
        "games_per_cell": args.games,
        "seed": args.seed,
        "candidate_seats": args.candidate_seats,
        "cells": [[players, event] for players, event in cells],
        "results": results,
        "summaries": summaries,
    }
    summary_path = args.out_dir / "summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(summary_path)
    print_summary(summaries)
    print(f"summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
