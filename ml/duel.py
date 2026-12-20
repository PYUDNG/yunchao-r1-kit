"""Direct checkpoint-vs-checkpoint strength comparisons for the R1 ladder.

The game rules stay in the C++ engine.  This module only encodes the public view
for each checkpoint, selects deterministic argmax actions and records scores.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .engine import EngineClient
from .evaluate import _confidence_interval, _randomize_seats
from .features import (
    action_count,
    action_from_index,
    actors_for,
    build_action_features,
    encode_view,
)
from .games import event_label
from .model import PolicyValueNet, masked_log_softmax


def _select_actions(
    model: PolicyValueNet,
    view: dict[str, Any],
    actors: list[int],
    analysis_by_player: dict[int, list[dict[str, Any]]],
    *,
    device: torch.device,
) -> dict[int, dict[str, int]]:
    observations = np.stack(
        [
            encode_view(
                view,
                actor,
                feature_version=model.config.feature_version,
            )
            for actor in actors
        ]
    )
    action_features = np.stack(
        [
            build_action_features(view, analysis_by_player[actor])
            for actor in actors
        ]
    )
    counts = np.full(len(actors), action_count(view), dtype=np.int64)
    with torch.no_grad():
        logits, _ = model(
            torch.from_numpy(observations).to(device),
            torch.from_numpy(action_features).to(device),
        )
        probabilities = masked_log_softmax(
            logits, torch.from_numpy(counts).to(device)
        )
        selected = probabilities.argmax(dim=-1)

    actions: dict[int, dict[str, int]] = {}
    for index, actor in enumerate(actors):
        action_value = int(selected[index].detach().cpu().item())
        card_id, position = action_from_index(view, action_value)
        action: dict[str, int] = {"player": actor, "position": position}
        if card_id:
            action["card"] = card_id
        actions[actor] = action
    return actions


def play_duel_game(
    client: EngineClient,
    candidate_model: PolicyValueNet,
    incumbent_model: PolicyValueNet,
    seat_controllers: list[str],
    *,
    seed: str,
    event: str = "none",
    max_steps: int = 5000,
) -> dict[str, Any]:
    """Plays one game with both checkpoints seated in the same match.

    ``seat_controllers`` contains ``candidate`` or ``incumbent`` for every seat.
    The C++ engine generates legal actions and resolves the round; both models
    only choose from the engine's analysis candidates with deterministic argmax.
    """
    if not seat_controllers:
        raise ValueError("至少需要一个座位")
    if "candidate" not in seat_controllers or "incumbent" not in seat_controllers:
        raise ValueError("同局比较必须同时有候选模型和现任模型座位")
    for controller in seat_controllers:
        if controller not in {"candidate", "incumbent"}:
            raise ValueError(f"未知控制器：{controller}")

    response = client.call(
        "new_game",
        players=len(seat_controllers),
        event=event,
        initial_hp=150,
        select_order="random",
        score_mode="rank",
        seed=seed,
    )
    state = response["state"]
    view = response["view"]
    candidate_model.eval()
    incumbent_model.eval()
    candidate_device = next(candidate_model.parameters()).device
    incumbent_device = next(incumbent_model.parameters()).device
    steps = 0
    with torch.no_grad():
        while not view["game_over"]:
            if steps >= max_steps:
                raise RuntimeError(f"直接模型比较对局超过最大步数 {max_steps}")
            actors = actors_for(view)
            if not actors:
                raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
            analysis = client.call("analyze_all", state=state)
            analysis_by_player = {
                int(result["player"]): result["candidates"]
                for result in analysis["results"]
            }
            actions_by_player: dict[int, dict[str, int]] = {}
            for controller, model, device in (
                ("candidate", candidate_model, candidate_device),
                ("incumbent", incumbent_model, incumbent_device),
            ):
                group = [
                    actor
                    for actor in actors
                    if seat_controllers[actor] == controller
                ]
                if group:
                    actions_by_player.update(
                        _select_actions(
                            model,
                            view,
                            group,
                            analysis_by_player,
                            device=device,
                        )
                    )
            actions = [actions_by_player[actor] for actor in actors]
            response = client.call("step", state=state, actions=actions)
            state = response["state"]
            view = response["view"]
            steps += 1
    players = view["players"]
    return {
        "seed": seed,
        "event": event_label(view),
        "steps": steps,
        "seat_controllers": list(seat_controllers),
        "rank_scores": [int(player["rank_score"]) for player in players],
        "normalized_rank_scores": [
            float(player["rank_score"]) / (len(players) - 1)
            for player in players
        ],
        "total_scores": [int(player["total_score"]) for player in players],
        "alive": [bool(player["alive"]) for player in players],
        "out_rounds": [int(player["out_round"]) for player in players],
    }


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return {
            "games": 0,
            "mean": 0.0,
            "std": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    low, high = _confidence_interval(array)
    return {
        "games": int(len(array)),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def aggregate_duel_games(games: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates the per-game records kept by ``evaluate_duel_cell``."""
    candidate_normalized = [row["candidate_normalized_score"] for row in games]
    incumbent_normalized = [row["incumbent_normalized_score"] for row in games]
    candidate_raw = [row["candidate_rank_score"] for row in games]
    gaps = [
        float(candidate) - float(incumbent)
        for candidate, incumbent in zip(candidate_normalized, incumbent_normalized)
    ]
    candidate_summary = _summary(candidate_normalized)
    gap_summary = _summary(gaps)
    return {
        "games": len(games),
        "candidate_mean_normalized_score": candidate_summary["mean"],
        "candidate_normalized_ci95_low": candidate_summary["ci95_low"],
        "candidate_normalized_ci95_high": candidate_summary["ci95_high"],
        "candidate_normalized_std": candidate_summary["std"],
        "candidate_mean_rank_score": float(np.mean(candidate_raw)) if games else 0.0,
        "candidate_first_rate": (
            float(np.mean([row["candidate_first"] for row in games])) if games else 0.0
        ),
        "candidate_average_place": (
            float(np.mean([row["candidate_place"] for row in games])) if games else 0.0
        ),
        "incumbent_mean_normalized_score": (
            float(np.mean(incumbent_normalized)) if games else 0.0
        ),
        "mean_normalized_gap": gap_summary["mean"],
        "gap_ci95_low": gap_summary["ci95_low"],
        "gap_ci95_high": gap_summary["ci95_high"],
    }


def summarize_duel_cells(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Builds overall and per-player/event summaries from evaluated cells."""
    def aggregate(selected_cells: list[dict[str, Any]]) -> dict[str, Any]:
        selected_records = [
            game for cell in selected_cells for game in cell["per_game"]
        ]
        return aggregate_duel_games(selected_records)

    by_players = []
    for players in sorted({int(cell["players"]) for cell in cells}):
        selected = [cell for cell in cells if int(cell["players"]) == players]
        by_players.append({"players": players, **aggregate(selected)})

    by_event = []
    seen_events = {str(cell["event"]) for cell in cells}
    for event in sorted(seen_events):
        selected = [cell for cell in cells if str(cell["event"]) == event]
        by_event.append({"event": event, **aggregate(selected)})

    return {
        "aggregate": aggregate(cells),
        "aggregate_none": aggregate(
            [cell for cell in cells if str(cell["event"]) == "none"]
        ),
        "aggregate_events": aggregate(
            [cell for cell in cells if str(cell["event"]) != "none"]
        ),
        "by_players": by_players,
        "by_event": by_event,
    }


def evaluate_duel_cell(
    client: EngineClient,
    candidate_model: PolicyValueNet,
    incumbent_model: PolicyValueNet,
    *,
    players: int,
    event: str,
    games: int,
    seed_base: str,
    candidate_seats: int = 1,
) -> dict[str, Any]:
    """Evaluates one player-count/event cell with randomized seat assignment."""
    if games < 1:
        raise ValueError("games 必须为正数")
    if not 1 <= candidate_seats < players:
        raise ValueError("candidate_seats 必须至少为 1 且小于玩家数")
    controllers = ["candidate"] * candidate_seats + ["incumbent"] * (
        players - candidate_seats
    )
    rng = np.random.default_rng(
        int.from_bytes(seed_base.encode("utf-8")[-8:], "little")
    )
    games_data: list[dict[str, Any]] = []
    incumbent_raw_scores: list[float] = []
    for game_index in range(games):
        seat_controllers = _randomize_seats(controllers, rng)
        seed = f"{seed_base}-{players}-{event}-{game_index}"
        result = play_duel_game(
            client,
            candidate_model,
            incumbent_model,
            seat_controllers,
            seed=seed,
            event=event,
        )
        raw_scores = result["rank_scores"]
        normalized_scores = result["normalized_rank_scores"]
        best_score = max(raw_scores)
        candidate_games = [
            seat
            for seat, controller in enumerate(seat_controllers)
            if controller == "candidate"
        ]
        incumbent_games = [
            seat
            for seat, controller in enumerate(seat_controllers)
            if controller == "incumbent"
        ]
        candidate_game_raw = float(
            np.mean([raw_scores[seat] for seat in candidate_games])
        )
        candidate_game_normalized = float(
            np.mean([normalized_scores[seat] for seat in candidate_games])
        )
        incumbent_game_normalized = float(
            np.mean([normalized_scores[seat] for seat in incumbent_games])
        )
        candidate_first = float(
            np.mean(
                [
                    1.0 if raw_scores[seat] == best_score else 0.0
                    for seat in candidate_games
                ]
            )
        )
        candidate_places = [
            1 + sum(other > raw_scores[seat] for other in raw_scores)
            for seat in candidate_games
        ]
        game_row = {
            "game_index": game_index,
            "seed": seed,
            "seat_controllers": list(seat_controllers),
            "candidate_rank_score": candidate_game_raw,
            "candidate_normalized_score": candidate_game_normalized,
            "incumbent_normalized_score": incumbent_game_normalized,
            "candidate_first": candidate_first,
            "candidate_place": float(np.mean(candidate_places)),
            "steps": int(result["steps"]),
        }
        games_data.append(game_row)
        incumbent_raw_scores.extend(raw_scores[seat] for seat in incumbent_games)

    summary = aggregate_duel_games(games_data)
    return {
        "players": players,
        "event": event,
        "candidate_seats": candidate_seats,
        "games": games,
        "normalized_score_range": [-100.0, 100.0],
        **summary,
        "incumbent_mean_rank_score": (
            float(np.mean(incumbent_raw_scores)) if incumbent_raw_scores else 0.0
        ),
        "per_game": games_data,
    }
