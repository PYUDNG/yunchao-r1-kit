"""Read-only GAE replay over an existing per-decision learning-signal dump."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .coevo_signal_audit import player_game_groups, variance_decomposition
from .credit_assignment import trajectory_targets, validate_gae_options


DEFAULT_LAMBDAS = (1.0, 0.95, 0.9, 0.8, 0.5, 0.0)


def _array_digest(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    contiguous = np.ascontiguousarray(values)
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def replay_gae_records(
    records: Mapping[str, np.ndarray],
    *,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Recomputes GAE on recorded trajectories without changing any model.

    The dump was collected under the legacy terminal return, so its ``value``
    column is the frozen old baseline required by GAE.  Replayed values are
    descriptive only; no model quality score is produced or inferred.
    """

    required = ("game_id", "decision_index", "seat_decisions", "value", "return")
    missing = [field for field in required if field not in records]
    if missing:
        raise ValueError(f"诊断记录缺少字段：{', '.join(missing)}")
    arrays = {field: np.asarray(records[field]) for field in required}
    groups = player_game_groups(arrays)
    unique_groups, first_indices, counts = np.unique(
        groups, return_index=True, return_counts=True
    )
    if not np.array_equal(unique_groups, np.arange(len(counts))):
        raise ValueError("玩家—对局组必须从零连续编号")
    values64 = arrays["value"].astype(np.float64)
    returns64 = arrays["return"].astype(np.float64)
    if not np.isfinite(values64).all() or not np.isfinite(returns64).all():
        raise ValueError("记录的 value 或 return 含非有限值")
    terminal_rewards = returns64[first_indices]
    for group_index, start, count in zip(unique_groups, first_indices, counts):
        if not np.allclose(
            returns64[start : start + count],
            terminal_rewards[group_index],
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError("同一玩家—对局内的终局 return 不恒定")

    legacy_advantage = returns64 - values64
    recorded_advantage = (
        np.asarray(records["advantage"]).astype(np.float64)
        if "advantage" in records
        else None
    )
    if recorded_advantage is not None and not np.allclose(
        recorded_advantage, legacy_advantage, rtol=1e-12, atol=1e-12
    ):
        raise ValueError("记录中的旧 advantage 不等于 return - value")

    lambda_payload: dict[str, Any] = {}
    for raw_lambda in lambdas:
        gae_lambda = float(raw_lambda)
        validate_gae_options(gae_lambda=gae_lambda, gamma=gamma)
        targets = np.empty(len(values64), dtype=np.float64)
        advantages = np.empty(len(values64), dtype=np.float64)
        for group_index, start, count in zip(unique_groups, first_indices, counts):
            group_targets, group_advantages = trajectory_targets(
                values64[start : start + count],
                terminal_rewards[group_index],
                gae_lambda=gae_lambda,
                gamma=gamma,
                dtype=np.float64,
            )
            targets[start : start + count] = group_targets
            advantages[start : start + count] = group_advantages
        standardized = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        legacy_error = None
        if gae_lambda == 1.0 and gamma == 1.0:
            legacy_error = {
                "max_abs_target_error_vs_recorded_return": float(
                    np.max(np.abs(targets - returns64))
                ),
                "max_abs_advantage_error_vs_recorded_legacy": float(
                    np.max(np.abs(advantages - legacy_advantage))
                ),
            }
            if recorded_advantage is not None:
                legacy_error["max_abs_advantage_error_vs_recorded_column"] = float(
                    np.max(np.abs(advantages - recorded_advantage))
                )
        lambda_payload[f"{gae_lambda:.2f}"] = {
            "lambda": gae_lambda,
            "gamma": gamma,
            "return_target": {
                "mean": float(targets.mean()),
                "std": float(targets.std()),
                "min": float(targets.min()),
                "max": float(targets.max()),
            },
            "raw_advantage": {
                "mean": float(advantages.mean()),
                "std": float(advantages.std()),
                "mean_abs": float(np.mean(np.abs(advantages))),
                "max_abs": float(np.max(np.abs(advantages))),
            },
            "raw_advantage_decomposition": variance_decomposition(advantages, groups),
            "globally_standardized_advantage_decomposition": variance_decomposition(
                standardized, groups
            ),
            "legacy_identity_check": legacy_error,
            "advantages_sha256_float64": _array_digest(advantages),
            "targets_sha256_float64": _array_digest(targets),
        }

    return {
        "diagnostic": "coevolution-gae-replay-v1",
        "scope": (
            "read-only recomputation on an existing legacy-return rollout dump; "
            "not a training run, quality measurement, confirmation, or lambda selection"
        ),
        "records": int(len(values64)),
        "games": int(len(np.unique(arrays["game_id"]))),
        "player_games": int(len(unique_groups)),
        "gamma": float(gamma),
        "exploratory_lambda_grid": [float(item) for item in lambdas],
        "by_lambda": lambda_payload,
        "notes": [
            "All GAE decisions use the same player's next decision in that game as bootstrap.",
            "The final decision of each player-game is anchored to its actual terminal reward.",
            "The preregistered pilot uses lambda=0.95 and gamma=1; the wider grid is descriptive only.",
            "Value targets in actual PPO training are computed per rollout batch with the frozen sampling values.",
        ],
    }


def load_replay_records(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}
