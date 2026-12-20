"""Read-only variance decomposition for stored PPO diagnostic records.

The audit asks how much of an advantage varies inside one player's trajectory.
The component constant within a player-game can change whether that whole game
is repeated, but it cannot distinguish an earlier action from a later one.
Only the within-player-game component can assign different credit to actions
taken in the same game.  This describes existing records; it does not update a
model or estimate the returns of counterfactual actions.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


REQUIRED_FIELDS = (
    "game_id",
    "controller",
    "players",
    "decision_index",
    "seat_decisions",
    "value",
    "return",
    "normalized_value",
    "normalized_return",
    "advantage",
    "normalized_advantage",
)


def player_game_groups(records: Mapping[str, np.ndarray]) -> np.ndarray:
    """Reconstructs one contiguous group per player-game in stored order.

    The diagnostic writer appends each player's decisions contiguously.  The
    decision index restarts at zero for every player.  Validate that boundary
    and the recorded trajectory length instead of guessing seats from returns:
    two players in the same game may legitimately have the same rank reward.
    """

    game_id = np.asarray(records["game_id"])
    decision_index = np.asarray(records["decision_index"])
    seat_decisions = np.asarray(records["seat_decisions"])
    if game_id.ndim != 1 or len(game_id) == 0:
        raise ValueError("game_id 必须是一维非空数组")
    if decision_index.shape != game_id.shape or seat_decisions.shape != game_id.shape:
        raise ValueError("诊断记录字段长度不一致")
    if len(game_id) == 1:
        starts = np.asarray([True])
    else:
        starts = np.r_[
            True,
            (game_id[1:] != game_id[:-1]) | (decision_index[1:] == 0),
        ]
    groups = np.cumsum(starts, dtype=np.int64) - 1
    counts = np.bincount(groups)
    first_index = np.flatnonzero(starts)
    recorded_counts = seat_decisions[first_index]
    if not np.array_equal(counts, recorded_counts):
        raise ValueError("无法按 player-game 边界恢复完整轨迹：决策数与 seat_decisions 不一致")
    expected_index = np.arange(len(game_id)) - np.repeat(first_index, counts)
    if not np.array_equal(decision_index, expected_index):
        raise ValueError("player-game 内 decision_index 不是从零连续递增")
    group_game = game_id[first_index]
    if not np.array_equal(game_id, np.repeat(group_game, counts)):
        raise ValueError("player-game 边界跨越了 game_id")
    return groups


def _validate_group_constants(records: Mapping[str, np.ndarray], groups: np.ndarray) -> None:
    group_count = int(groups.max()) + 1
    for field in ("players", "return", "normalized_return"):
        values = np.asarray(records[field], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{field} 含非有限值")
        lows = np.full(group_count, np.inf)
        highs = np.full(group_count, -np.inf)
        np.minimum.at(lows, groups, values)
        np.maximum.at(highs, groups, values)
        if not np.allclose(lows, highs, rtol=1e-12, atol=1e-12):
            raise ValueError(f"{field} 在同一 player-game 内不恒定")


def variance_decomposition(values: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """Decomposes population variance into player-game constant/within parts."""

    array = np.asarray(values, dtype=np.float64)
    group_ids = np.asarray(groups)
    if array.ndim != 1 or group_ids.shape != array.shape or len(array) == 0:
        raise ValueError("values 与 groups 必须是同长度的一维非空数组")
    if not np.isfinite(array).all():
        raise ValueError("values 含非有限值")
    _, inverse = np.unique(group_ids, return_inverse=True)
    counts = np.bincount(inverse)
    means = np.bincount(inverse, weights=array) / counts
    overall_mean = float(array.mean())
    total = float(np.mean((array - overall_mean) ** 2))
    between = float(
        np.sum(counts * (means - overall_mean) ** 2) / len(array)
    )
    within = max(0.0, total - between)
    if total == 0.0:
        constant_share = within_share = 0.0
    else:
        constant_share = between / total
        within_share = within / total
    return {
        "decisions": int(len(array)),
        "player_games": int(len(counts)),
        "total_variance": total,
        "constant_within_player_game_variance": between,
        "varies_within_player_game_variance": within,
        "constant_within_player_game_share": constant_share,
        "varies_within_player_game_share": within_share,
    }


def _squared_share(values: np.ndarray, mask: np.ndarray) -> float:
    all_energy = float(np.sum(np.asarray(values, dtype=np.float64) ** 2))
    if all_energy == 0.0:
        return 0.0
    return float(np.sum(np.asarray(values[mask], dtype=np.float64) ** 2)) / all_energy


def analyze_signal_records(records: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Returns descriptive shares for an existing SignalDiagnosticPool dump."""

    missing = [field for field in REQUIRED_FIELDS if field not in records]
    if missing:
        raise ValueError(f"诊断记录缺少字段：{', '.join(missing)}")
    arrays = {field: np.asarray(records[field]) for field in REQUIRED_FIELDS}
    groups = player_game_groups(arrays)
    _validate_group_constants(arrays, groups)
    players = arrays["players"].astype(np.int64)
    controllers = arrays["controller"].astype(str)
    raw_advantage = arrays["advantage"].astype(np.float64)
    normalized_advantage = arrays["normalized_advantage"].astype(np.float64)
    for name, values in (
        ("advantage", raw_advantage),
        ("normalized_advantage", normalized_advantage),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} 含非有限值")

    controller_names = sorted(np.unique(controllers).tolist())
    controller_payload: dict[str, Any] = {}
    for name in controller_names:
        mask = controllers == name
        selected_groups = groups[mask]
        controller_payload[str(name)] = {
            "games": int(len(np.unique(arrays["game_id"][mask]))),
            "decisions": int(mask.sum()),
            "decision_share": float(mask.mean()),
            "raw_advantage_squared_share": _squared_share(raw_advantage, mask),
            "normalized_advantage_squared_share": _squared_share(
                normalized_advantage, mask
            ),
            "raw_advantage_decomposition": variance_decomposition(
                raw_advantage[mask], selected_groups
            ),
            "normalized_advantage_decomposition": variance_decomposition(
                normalized_advantage[mask], selected_groups
            ),
        }

    by_players: dict[str, Any] = {}
    for count in sorted(int(value) for value in np.unique(players)):
        mask = players == count
        by_players[str(count)] = {
            "decisions": int(mask.sum()),
            "decision_share": float(mask.mean()),
            "raw_advantage_squared_share": _squared_share(raw_advantage, mask),
            "normalized_advantage_squared_share": _squared_share(
                normalized_advantage, mask
            ),
            "raw_advantage_decomposition": variance_decomposition(
                raw_advantage[mask], groups[mask]
            ),
            "normalized_advantage_decomposition": variance_decomposition(
                normalized_advantage[mask], groups[mask]
            ),
        }

    return {
        "audit": "read-only stored-records variance decomposition",
        "interpretation": (
            "constant share is variance of player-game mean advantages divided by "
            "total advantage variance; only the within-player-game share can rank "
            "actions taken in the same player-game. This is descriptive, not an "
            "estimate of counterfactual action values."
        ),
        "records": int(len(arrays["game_id"])),
        "games": int(len(np.unique(arrays["game_id"]))),
        "player_games": int(groups.max()) + 1,
        "raw_advantage_decomposition": variance_decomposition(raw_advantage, groups),
        "normalized_advantage_decomposition": variance_decomposition(
            normalized_advantage, groups
        ),
        "by_controller": controller_payload,
        "by_player_count": by_players,
    }
