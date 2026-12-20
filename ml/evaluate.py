"""Model-vs-baseline evaluation on fixed, reproducible seeds."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .engine import EngineClient
from .features import (
    action_count,
    actors_for,
    build_action_features,
    encode_view,
)
from .games import event_label
from .model import PolicyValueNet, masked_log_softmax

BOT_NAMES = {"greedy", "random", "timeout"}


def _randomize_seats(controllers: list[str], rng: np.random.Generator) -> list[str]:
    order = rng.permutation(len(controllers))
    return [controllers[int(index)] for index in order]


def play_game(
    client: EngineClient,
    model: PolicyValueNet,
    seat_controllers: list[str],
    *,
    seed: str,
    event: str = "none",
    max_steps: int = 5000,
) -> dict[str, Any]:
    """Plays one game with a controller per seat and returns final scores."""
    if not seat_controllers:
        raise ValueError("至少需要一个座位")
    for controller in seat_controllers:
        if controller != "model" and controller not in BOT_NAMES:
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
    device = next(model.parameters()).device
    model.eval()
    feature_version = model.config.feature_version
    steps = 0
    with torch.no_grad():
        while not view["game_over"]:
            if steps >= max_steps:
                raise RuntimeError(f"评测对局超过最大步数 {max_steps}")
            actors = actors_for(view)
            if not actors:
                raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
            model_actors = [actor for actor in actors if seat_controllers[actor] == "model"]
            actions_by_player: dict[int, dict[str, int]] = {}
            if model_actors:
                analysis = client.call("analyze_all", state=state)
                analysis_by_player = {
                    int(result["player"]): result["candidates"]
                    for result in analysis["results"]
                }
                observations = np.stack(
                    [
                        encode_view(view, actor, feature_version=feature_version)
                        for actor in model_actors
                    ]
                )
                action_features = np.stack(
                    [
                        build_action_features(view, analysis_by_player[actor])
                        for actor in model_actors
                    ]
                )
                counts = np.full(
                    len(model_actors), action_count(view), dtype=np.int64
                )
                logits, _ = model(
                    torch.from_numpy(observations).to(device),
                    torch.from_numpy(action_features).to(device),
                )
                masked = masked_log_softmax(
                    logits, torch.from_numpy(counts).to(device)
                )
                selected = masked.argmax(dim=-1)
                for index, actor in enumerate(model_actors):
                    action_value = int(selected[index].detach().cpu().item())
                    card_id = action_value // 20 + 1 if view["phase"] == "selection" else 0
                    action: dict[str, int] = {"player": actor, "position": action_value % 20}
                    if card_id:
                        action["card"] = card_id
                    actions_by_player[actor] = action
            if len(actions_by_player) < len(actors):
                bots = [
                    "timeout" if controller == "model" else controller
                    for controller in seat_controllers
                ]
                bot_response = client.call("bot_actions", state=state, bots=bots)
                for action in bot_response["actions"]:
                    actor = int(action["player"])
                    if actor not in actions_by_player:
                        actions_by_player[actor] = action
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
        "total_scores": [int(player["total_score"]) for player in players],
        "alive": [bool(player["alive"]) for player in players],
        "out_rounds": [int(player["out_round"]) for player in players],
    }


def _confidence_interval(values: np.ndarray) -> tuple[float, float]:
    if len(values) < 2:
        mean = float(values.mean()) if len(values) else 0.0
        return mean, mean
    standard_error = float(values.std(ddof=1) / np.sqrt(len(values)))
    mean = float(values.mean())
    return mean - 1.96 * standard_error, mean + 1.96 * standard_error


def evaluate_matchup(
    client: EngineClient,
    model: PolicyValueNet,
    *,
    players: int,
    opponent: str,
    games: int,
    seed_base: str,
    model_seats: int = 1,
    event: str = "none",
) -> dict[str, Any]:
    """Evaluates the model at a random seat against baseline-controlled seats."""
    if opponent not in BOT_NAMES:
        raise ValueError(f"未知基线：{opponent}")
    if not 1 <= model_seats < players:
        raise ValueError("model_seats 必须小于玩家数且至少为 1")
    base_controllers = ["model"] * model_seats + [opponent] * (players - model_seats)
    rng = np.random.default_rng(int.from_bytes(seed_base.encode("utf-8")[-8:], "little"))
    model_rank_scores: list[float] = []
    model_places: list[float] = []
    baseline_rank_scores: list[float] = []
    first_flags: list[float] = []
    total_scores: list[float] = []
    for game_index in range(games):
        seat_controllers = _randomize_seats(base_controllers, rng)
        seed = f"{seed_base}-{players}-{opponent}-{game_index}"
        result = play_game(client, model, seat_controllers, seed=seed, event=event)
        rank_scores = result["rank_scores"]
        best_rank_score = max(rank_scores)
        for seat, controller in enumerate(seat_controllers):
            if controller == "model":
                score = float(rank_scores[seat])
                model_rank_scores.append(score)
                model_places.append(float(1 + sum(other > score for other in rank_scores)))
                first_flags.append(1.0 if score == best_rank_score else 0.0)
                total_scores.append(float(result["total_scores"][seat]))
            else:
                baseline_rank_scores.append(float(rank_scores[seat]))
    model_values = np.asarray(model_rank_scores, dtype=np.float64)
    low, high = _confidence_interval(model_values)
    return {
        "players": players,
        "event": event,
        "opponent": opponent,
        "games": games,
        "model_seats": model_seats,
        "model_mean_rank_score": float(model_values.mean()),
        "model_ci95_low": low,
        "model_ci95_high": high,
        "model_first_rate": float(np.mean(first_flags)),
        "model_average_place": float(np.mean(model_places)),
        "model_mean_total_score": float(np.mean(total_scores)),
        "baseline_mean_rank_score": float(np.mean(baseline_rank_scores)),
    }


def evaluate_model(
    client: EngineClient,
    model: PolicyValueNet,
    *,
    players_list: tuple[int, ...] = (2, 4, 5),
    events: tuple[str, ...] = ("none",),
    opponents: tuple[str, ...] = ("random", "greedy", "timeout"),
    games: int = 60,
    seed_base: str = "m1-eval",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for players in players_list:
        for event in events:
            for opponent in opponents:
                results.append(
                    evaluate_matchup(
                        client,
                        model,
                        players=players,
                        opponent=opponent,
                        games=games,
                        seed_base=seed_base,
                        event=event,
                    )
                )
    return results
