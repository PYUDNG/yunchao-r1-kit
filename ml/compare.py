"""Paired comparisons between two checkpoints on identical games.

This is used by M2 to check that the event-conditioned model is stronger on
event games than the previous M1 model while not regressing on no-event games.
Both models see the same seat assignment, engine seed and event for every pair.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .engine import EngineClient
from .evaluate import (
    BOT_NAMES,
    _confidence_interval,
    _randomize_seats,
    play_game,
)
from .model import PolicyValueNet


def _model_score(result: dict[str, Any], seat_controllers: list[str]) -> float:
    scores = [
        float(rank_score)
        for seat, rank_score in enumerate(result["rank_scores"])
        if seat_controllers[seat] == "model"
    ]
    if not scores:
        raise ValueError("对局中没有模型座位")
    return float(np.mean(scores))


def _paired_stats(
    new_scores: list[float],
    old_scores: list[float],
) -> dict[str, Any]:
    if len(new_scores) != len(old_scores):
        raise ValueError("配对样本数量不一致")
    differences = np.asarray(new_scores, dtype=np.float64) - np.asarray(
        old_scores, dtype=np.float64
    )
    new_values = np.asarray(new_scores, dtype=np.float64)
    old_values = np.asarray(old_scores, dtype=np.float64)
    low, high = _confidence_interval(differences)
    return {
        "pairs": len(differences),
        "new_mean_rank_score": float(new_values.mean()) if len(new_values) else 0.0,
        "old_mean_rank_score": float(old_values.mean()) if len(old_values) else 0.0,
        "mean_diff": float(differences.mean()) if len(differences) else 0.0,
        "diff_std": float(differences.std(ddof=1)) if len(differences) > 1 else 0.0,
        "diff_ci95_low": low,
        "diff_ci95_high": high,
    }


def compare_models(
    client: EngineClient,
    new_model: PolicyValueNet,
    old_model: PolicyValueNet,
    *,
    players_list: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8),
    events: tuple[str, ...] = ("none",),
    opponent: str = "greedy",
    games: int = 60,
    seed_base: str = "m2-compare",
    model_seats: int = 1,
) -> dict[str, Any]:
    if opponent not in BOT_NAMES:
        raise ValueError(f"未知基线：{opponent}")
    if games < 1:
        raise ValueError("games 必须为正数")
    results: list[dict[str, Any]] = []
    event_only_new: list[float] = []
    event_only_old: list[float] = []
    none_new: list[float] = []
    none_old: list[float] = []
    for players in players_list:
        if not 1 <= model_seats < players:
            raise ValueError("model_seats 必须小于玩家数且至少为 1")
        for event in events:
            base_controllers = (
                ["model"] * model_seats + [opponent] * (players - model_seats)
            )
            rng = np.random.default_rng(
                int.from_bytes(seed_base.encode("utf-8")[-8:], "little")
            )
            new_scores: list[float] = []
            old_scores: list[float] = []
            for game_index in range(games):
                seat_controllers = _randomize_seats(base_controllers, rng)
                seed = (
                    f"{seed_base}-{players}-{event}-{opponent}-{game_index}"
                )
                new_result = play_game(
                    client,
                    new_model,
                    seat_controllers,
                    seed=seed,
                    event=event,
                )
                old_result = play_game(
                    client,
                    old_model,
                    seat_controllers,
                    seed=seed,
                    event=event,
                )
                new_scores.append(_model_score(new_result, seat_controllers))
                old_scores.append(_model_score(old_result, seat_controllers))
            stats = _paired_stats(new_scores, old_scores)
            results.append(
                {
                    "players": players,
                    "event": event,
                    "opponent": opponent,
                    "games": games,
                    **stats,
                }
            )
            if event == "none":
                none_new.extend(new_scores)
                none_old.extend(old_scores)
            else:
                event_only_new.extend(new_scores)
                event_only_old.extend(old_scores)
    return {
        "results": results,
        "aggregate_none": _paired_stats(none_new, none_old),
        "aggregate_events": _paired_stats(event_only_new, event_only_old),
    }


def paired_gate_failures(
    comparison: dict[str, Any],
    *,
    no_event_floor: float = -5.0,
) -> list[str]:
    failures: list[str] = []
    none_stats = comparison["aggregate_none"]
    if none_stats["pairs"] and none_stats["diff_ci95_low"] <= no_event_floor:
        failures.append(
            f"no-event diff CI low {none_stats['diff_ci95_low']:.2f} "
            f"<= {no_event_floor:.2f}"
        )
    event_stats = comparison["aggregate_events"]
    if event_stats["pairs"] and event_stats["diff_ci95_low"] <= 0.0:
        failures.append(
            f"event diff CI low {event_stats['diff_ci95_low']:.2f} <= 0"
        )
    return failures
