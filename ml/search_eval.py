"""Paired search-vs-direct games and prediction-calibration collection.

This module uses the same C++ engine boundary as training and evaluation.  It
does not train or change checkpoints; search is only an inference-time
controller.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .analysis import ModelAnalyzer
from .features import action_count, action_from_index, actors_for
from .search import SearchConfig, search_decision


def _direct_action(
    analyzer: ModelAnalyzer,
    view: dict[str, Any],
    player: int,
    candidates: list[dict[str, Any]],
) -> dict[str, int]:
    probabilities, _ = analyzer.score(view, player, candidates)
    count = action_count(view)
    index = int(np.argmax(probabilities[:count]))
    card_id, position = action_from_index(view, index)
    action = {"player": int(player), "position": int(position)}
    if card_id:
        action["card"] = int(card_id)
    return action


def _search_action(
    analyzer: ModelAnalyzer,
    client: Any,
    state: str,
    player: int,
    candidates: list[dict[str, Any]],
    config: SearchConfig,
) -> tuple[dict[str, int], dict[str, Any]]:
    result = search_decision(
        analyzer,
        client,
        state,
        player,
        candidates=candidates,
        config=config,
        limit=1,
    )
    recommendation = result["recommendation"]
    action = {
        "player": int(player),
        "position": int(recommendation["position"]),
    }
    if int(recommendation.get("card_id", 0)):
        action["card"] = int(recommendation["card_id"])
    return action, result


def _empty_search_stats() -> dict[str, Any]:
    return {
        "search_requests": 0,
        "search_effective": 0,
        "search_fallbacks": 0,
        "search_changes": 0,
        "search_samples": 0,
        "search_rollouts": 0,
        "search_elapsed_ms": 0.0,
        "search_fallback_reasons": {},
    }


def _record_search(stats: dict[str, Any], result: dict[str, Any]) -> None:
    info = result["search"]
    stats["search_requests"] += 1
    stats["search_elapsed_ms"] += float(info.get("elapsed_ms", 0.0))
    if info.get("fallback"):
        stats["search_fallbacks"] += 1
        reason = str(info.get("fallback_reason") or "unknown")
        reasons = stats["search_fallback_reasons"]
        reasons[reason] = int(reasons.get(reason, 0)) + 1
        return
    stats["search_effective"] += 1
    stats["search_samples"] += int(info.get("samples", 0))
    stats["search_rollouts"] += int(info.get("rollouts", 0))
    if result.get("recommendation_changed"):
        stats["search_changes"] += 1


def play_game_with_controllers(
    client: Any,
    analyzer: ModelAnalyzer,
    controllers: list[str],
    *,
    seed: str,
    event: str = "none",
    search_config: SearchConfig | None = None,
    search_phases: tuple[str, ...] = ("initial", "normal", "selection"),
    record_values: bool = False,
    max_steps: int = 5000,
) -> dict[str, Any]:
    """Plays one game with ``model`` or ``search`` controllers per seat."""
    if not controllers:
        raise ValueError("至少需要一个座位")
    if any(controller not in {"model", "search"} for controller in controllers):
        raise ValueError("控制器只能是 model 或 search")
    if any(controller == "search" for controller in controllers) and search_config is None:
        search_config = SearchConfig()
    response = client.call(
        "new_game",
        players=len(controllers),
        event=event,
        initial_hp=150,
        select_order="random",
        score_mode="rank",
        seed=seed,
    )
    state = response["state"]
    view = response["view"]
    search_stats = _empty_search_stats()
    calibration: dict[int, list[dict[str, Any]]] = {}
    started = time.perf_counter()
    steps = 0
    while not view.get("game_over"):
        if steps >= max_steps:
            raise RuntimeError(f"搜索评测对局超过最大步数 {max_steps}")
        actors = actors_for(view)
        if not actors:
            raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
        if record_values:
            details = analyzer.normalized_value_map(view)
            for actor in actors:
                item = details.get(int(actor))
                if item is None:
                    continue
                calibration.setdefault(int(actor), []).append(
                    {
                        "round": int(view.get("round", 0)),
                        "phase": str(view.get("phase")),
                        "value": float(item["value"]),
                        "raw": float(item["raw"]),
                    }
                )

        if view["phase"] == "selection":
            actor = int(view.get("selection_current", -1))
            if actor < 0:
                raise RuntimeError("选秀阶段没有当前玩家")
            analysis = client.call(
                "analyze",
                state=state,
                player=actor,
                limit=180,
            )
            candidates = list(analysis.get("candidates", []))
            controller = controllers[actor]
            if (
                controller == "search"
                and search_phases
                and view["phase"] in search_phases
            ):
                action, search_result = _search_action(
                    analyzer,
                    client,
                    state,
                    actor,
                    candidates,
                    search_config or SearchConfig(),
                )
                _record_search(search_stats, search_result)
            else:
                action = _direct_action(analyzer, view, actor, candidates)
            response = client.call("step", state=state, actions=[action])
        else:
            actors = actors_for(view)
            analysis = client.call("analyze_all", state=state)
            by_player = {
                int(item["player"]): list(item.get("candidates", []))
                for item in analysis.get("results", [])
            }
            actions: list[dict[str, int]] = []
            for actor in actors:
                candidates = by_player.get(actor)
                if not candidates:
                    raise RuntimeError(f"引擎没有返回玩家 {actor + 1} 的候选行动")
                controller = controllers[actor]
                if (
                    controller == "search"
                    and search_phases
                    and view["phase"] in search_phases
                ):
                    action, search_result = _search_action(
                        analyzer,
                        client,
                        state,
                        actor,
                        candidates,
                        search_config or SearchConfig(),
                    )
                    _record_search(search_stats, search_result)
                else:
                    action = _direct_action(analyzer, view, actor, candidates)
                actions.append(action)
            response = client.call("step", state=state, actions=actions)
        state = response["state"]
        view = response["view"]
        steps += 1

    rank_scores = {
        int(player["id"]): float(player["rank_score"])
        for player in view.get("players", [])
    }
    result: dict[str, Any] = {
        "seed": seed,
        "event": str(view.get("event", {}).get("key", event)),
        "controllers": list(controllers),
        "rank_scores": rank_scores,
        "steps": steps,
        "wall_ms": (time.perf_counter() - started) * 1000.0,
        "search": search_stats,
    }
    if record_values:
        result["calibration"] = {
            int(player): {
                "actual": float(score),
                "predictions": calibration.get(int(player), []),
            }
            for player, score in rank_scores.items()
        }
    return result


def _paired_difference_stats(
    new_scores: list[float],
    old_scores: list[float],
) -> dict[str, Any]:
    if len(new_scores) != len(old_scores):
        raise ValueError("配对样本数量不一致")
    differences = np.asarray(new_scores, dtype=np.float64) - np.asarray(
        old_scores, dtype=np.float64
    )
    if len(differences) < 2:
        low = float(differences.mean()) if len(differences) else 0.0
        high = low
        spread = 0.0
    else:
        standard_error = float(differences.std(ddof=1) / np.sqrt(len(differences)))
        mean = float(differences.mean())
        low = mean - 1.96 * standard_error
        high = mean + 1.96 * standard_error
        spread = float(differences.std(ddof=1))
    return {
        "pairs": len(differences),
        "search_mean_rank_score": float(np.mean(new_scores)) if new_scores else 0.0,
        "direct_mean_rank_score": float(np.mean(old_scores)) if old_scores else 0.0,
        "mean_diff": float(differences.mean()) if len(differences) else 0.0,
        "diff_std": spread,
        "diff_ci95_low": low,
        "diff_ci95_high": high,
    }


def evaluate_search_vs_direct(
    client: Any,
    analyzer: ModelAnalyzer,
    *,
    players: int,
    event: str,
    pairs: int,
    seed_base: str = "m3-search",
    search_config: SearchConfig | None = None,
    search_phases: tuple[str, ...] = ("initial", "normal", "selection"),
    max_steps: int = 5000,
) -> dict[str, Any]:
    """Compares search at one random seat against direct model at the same seat."""
    if pairs < 1:
        raise ValueError("pairs 必须为正数")
    paired_rng = np.random.default_rng(
        int.from_bytes(seed_base.encode("utf-8")[-8:], "little")
    )
    search_scores: list[float] = []
    direct_scores: list[float] = []
    aggregate = _empty_search_stats()
    search_seats: dict[int, int] = {}
    for pair_index in range(pairs):
        seat = int(paired_rng.integers(0, players))
        search_seats[seat] = search_seats.get(seat, 0) + 1
        seed = f"{seed_base}-{players}-{event}-{pair_index}"
        search_controllers = ["model"] * players
        search_controllers[seat] = "search"
        search_result = play_game_with_controllers(
            client,
            analyzer,
            search_controllers,
            seed=seed,
            event=event,
            search_config=search_config,
            search_phases=search_phases,
            max_steps=max_steps,
        )
        direct_result = play_game_with_controllers(
            client,
            analyzer,
            ["model"] * players,
            seed=seed,
            event=event,
            max_steps=max_steps,
        )
        search_scores.append(float(search_result["rank_scores"][seat]))
        direct_scores.append(float(direct_result["rank_scores"][seat]))
        for key, value in search_result["search"].items():
            if key == "search_fallback_reasons":
                reasons = aggregate[key]
                for reason, count in value.items():
                    reasons[reason] = int(reasons.get(reason, 0)) + int(count)
            else:
                aggregate[key] += value
    stats = _paired_difference_stats(search_scores, direct_scores)
    return {
        "players": players,
        "event": event,
        "search_config": {
            "budget_ms": search_config.budget_ms if search_config else None,
            "max_candidates": search_config.max_candidates if search_config else None,
            "max_samples": search_config.max_samples if search_config else None,
            "min_probability": search_config.min_probability if search_config else None,
            "min_switch_gain": search_config.min_switch_gain if search_config else None,
            "min_samples": search_config.min_samples if search_config else None,
        },
        "search_phases": list(search_phases),
        "search_seat_counts": {str(key): value for key, value in sorted(search_seats.items())},
        **stats,
        "search": aggregate,
    }
