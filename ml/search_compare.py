"""Paired comparison of search decisions from two checkpoints.

The pilot keeps the policy fixed and changes only the value head.  A pair
uses the same engine seed, event and searched seat for the parent and the
candidate model, and also records a direct-policy run for reference.  This
separates a value-head effect from a policy change.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .search import SearchConfig
from .search_eval import _paired_difference_stats, play_game_with_controllers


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


def _merge_search_stats(total: dict[str, Any], stats: dict[str, Any]) -> None:
    for key, value in stats.items():
        if key == "search_fallback_reasons":
            reasons = total[key]
            for reason, count in value.items():
                reasons[reason] = int(reasons.get(reason, 0)) + int(count)
        else:
            total[key] += value


def _difference_stats(
    new_scores: list[float],
    old_scores: list[float],
) -> dict[str, Any]:
    stats = _paired_difference_stats(new_scores, old_scores)
    return {
        "pairs": stats["pairs"],
        "new_mean_rank_score": stats["search_mean_rank_score"],
        "old_mean_rank_score": stats["direct_mean_rank_score"],
        "mean_diff": stats["mean_diff"],
        "diff_std": stats["diff_std"],
        "diff_ci95_low": stats["diff_ci95_low"],
        "diff_ci95_high": stats["diff_ci95_high"],
    }


def compare_search_checkpoints(
    client: Any,
    parent_analyzer: Any,
    candidate_analyzer: Any,
    *,
    players: int,
    event: str,
    pairs: int,
    seed_base: str = "m3-search",
    search_config: SearchConfig | None = None,
    search_phases: tuple[str, ...] = ("initial", "normal", "selection"),
    max_steps: int = 5000,
) -> dict[str, Any]:
    if pairs < 1:
        raise ValueError("pairs 必须为正数")
    if search_config is None:
        search_config = SearchConfig()
    paired_rng = np.random.default_rng(
        int.from_bytes(seed_base.encode("utf-8")[-8:], "little")
    )
    direct_scores: list[float] = []
    parent_scores: list[float] = []
    candidate_scores: list[float] = []
    parent_search = _empty_search_stats()
    candidate_search = _empty_search_stats()
    search_seats: dict[int, int] = {}
    for pair_index in range(pairs):
        seat = int(paired_rng.integers(0, players))
        search_seats[seat] = search_seats.get(seat, 0) + 1
        seed = f"{seed_base}-{players}-{event}-{pair_index}"
        controllers = ["model"] * players
        controllers[seat] = "search"
        direct_result = play_game_with_controllers(
            client,
            candidate_analyzer,
            ["model"] * players,
            seed=seed,
            event=event,
            max_steps=max_steps,
        )
        parent_result = play_game_with_controllers(
            client,
            parent_analyzer,
            controllers,
            seed=seed,
            event=event,
            search_config=search_config,
            search_phases=search_phases,
            max_steps=max_steps,
        )
        candidate_result = play_game_with_controllers(
            client,
            candidate_analyzer,
            controllers,
            seed=seed,
            event=event,
            search_config=search_config,
            search_phases=search_phases,
            max_steps=max_steps,
        )
        direct_scores.append(float(direct_result["rank_scores"][seat]))
        parent_scores.append(float(parent_result["rank_scores"][seat]))
        candidate_scores.append(float(candidate_result["rank_scores"][seat]))
        _merge_search_stats(parent_search, parent_result["search"])
        _merge_search_stats(candidate_search, candidate_result["search"])
    return {
        "players": players,
        "event": event,
        "pairs": pairs,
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
        "search_phases": list(search_phases),
        "search_seat_counts": {
            str(key): value for key, value in sorted(search_seats.items())
        },
        "parent_vs_direct": _difference_stats(parent_scores, direct_scores),
        "candidate_vs_direct": _difference_stats(
            candidate_scores,
            direct_scores,
        ),
        "candidate_vs_parent": _difference_stats(
            candidate_scores,
            parent_scores,
        ),
        "parent_search": parent_search,
        "candidate_search": candidate_search,
    }


def combine_comparison_groups(
    groups: list[dict[str, Any]],
    key: str,
) -> dict[str, Any]:
    """Pools paired differences exactly from per-group mean and std."""
    if not groups:
        return {"pairs": 0}
    comparisons = [group[key] for group in groups]
    counts = np.asarray(
        [int(item["pairs"]) for item in comparisons],
        dtype=np.float64,
    )
    total = int(counts.sum())
    if total == 0:
        return {"pairs": 0}
    means = np.asarray(
        [float(item["mean_diff"]) for item in comparisons],
        dtype=np.float64,
    )
    stds = np.asarray(
        [float(item["diff_std"]) for item in comparisons],
        dtype=np.float64,
    )
    overall_mean = float(np.sum(means * counts) / total)
    sum_squares = float(
        np.sum(counts * (means - overall_mean) ** 2)
        + np.sum(np.maximum(counts - 1.0, 0.0) * stds**2)
    )
    standard_error = (sum_squares / max(total - 1, 1) / total) ** 0.5
    return {
        "pairs": total,
        "new_mean_rank_score": float(
            sum(
                float(item["new_mean_rank_score"]) * int(item["pairs"])
                for item in comparisons
            )
            / total
        ),
        "old_mean_rank_score": float(
            sum(
                float(item["old_mean_rank_score"]) * int(item["pairs"])
                for item in comparisons
            )
            / total
        ),
        "mean_diff": overall_mean,
        "diff_ci95_low": overall_mean - 1.96 * standard_error,
        "diff_ci95_high": overall_mean + 1.96 * standard_error,
    }
