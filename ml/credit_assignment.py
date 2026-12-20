"""Per-player return targets for PPO without changing the game reward.

The game supplies one terminal rank reward to each player.  The legacy path
assigns that reward to every decision.  The optional GAE path instead uses the
value estimates already computed during sampling to interpolate between
one-step prediction changes and the actual terminal reward.

All sequences passed here are one player's decisions in one game, in sampling
order.  Callers must never concatenate different players or games before
computing GAE targets.
"""

from __future__ import annotations

import math

import numpy as np


def validate_gae_options(*, gae_lambda: float, gamma: float) -> None:
    """Rejects options outside the discounted-GAE definitions."""

    if not math.isfinite(float(gamma)) or not 0.0 <= float(gamma) <= 1.0:
        raise ValueError("gae_gamma 必须是 [0, 1] 内的有限数")
    if not math.isfinite(float(gae_lambda)) or not 0.0 <= float(gae_lambda) <= 1.0:
        raise ValueError("gae_lambda 必须是 [0, 1] 内的有限数")


def trajectory_targets(
    old_values: np.ndarray,
    terminal_reward: float,
    *,
    gae_lambda: float | None = None,
    gamma: float = 1.0,
    dtype: np.dtype | type = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns ``(return_targets, advantages)`` for one player-game trajectory.

    ``gae_lambda=None`` is the legacy terminal-return path.  With GAE enabled,
    intermediate game rewards are zero and the final transition is anchored to
    ``terminal_reward``.  Bootstraps use the value estimates frozen at sampling
    time; they are never recomputed from the updated network within an epoch.

    For ``gamma == 1`` and ``gae_lambda == 1`` the GAE target equals the legacy
    terminal reward for every decision.  The direct branch makes that identity
    exact rather than dependent on floating-point summation.
    """

    values = np.asarray(old_values)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("old_values 必须是一维非空数组")
    values64 = values.astype(np.float64)
    reward = float(terminal_reward)
    if not np.isfinite(values64).all() or not math.isfinite(reward):
        raise ValueError("价值或终局奖励含非有限值")

    if gae_lambda is None:
        targets = np.full(len(values), reward, dtype=np.float32)
        advantages = targets - values.astype(np.float32)
        return targets, advantages

    gae_lambda = float(gae_lambda)
    gamma = float(gamma)
    validate_gae_options(gae_lambda=gae_lambda, gamma=gamma)
    if gamma == 1.0 and gae_lambda == 1.0:
        targets = np.full(len(values), reward, dtype=dtype)
        advantages = targets - values.astype(dtype)
        return targets, advantages

    # The game has no intermediate reward.  A non-terminal transition compares
    # the old prediction at this decision with the old prediction at the same
    # player's next decision.  The last transition ends at the true rank reward.
    delta = np.empty(len(values), dtype=np.float64)
    if len(values) > 1:
        delta[:-1] = gamma * values64[1:] - values64[:-1]
    delta[-1] = reward - values64[-1]
    advantages64 = np.empty(len(values), dtype=np.float64)
    running = delta[-1]
    advantages64[-1] = running
    for index in range(len(values) - 2, -1, -1):
        running = delta[index] + gamma * gae_lambda * running
        advantages64[index] = running
    targets64 = advantages64 + values64
    if not np.isfinite(advantages64).all() or not np.isfinite(targets64).all():
        raise ValueError("GAE 计算产生了非有限值")
    return targets64.astype(dtype), advantages64.astype(dtype)


def advantage_summary(
    returns: np.ndarray, advantages: np.ndarray, lengths: np.ndarray | None = None
) -> dict[str, float | int]:
    """Returns scale-free raw diagnostics for training logs and audit."""

    target_array = np.asarray(returns, dtype=np.float64)
    advantage_array = np.asarray(advantages, dtype=np.float64)
    if (
        target_array.ndim != 1
        or target_array.shape != advantage_array.shape
        or len(target_array) == 0
        or not np.isfinite(target_array).all()
        or not np.isfinite(advantage_array).all()
    ):
        raise ValueError("returns 与 advantages 必须同长、非空且有限")
    result: dict[str, float | int] = {
        "decisions": int(len(advantage_array)),
        "raw_advantage_mean": float(advantage_array.mean()),
        "raw_advantage_std": float(advantage_array.std()),
        "return_target_mean": float(target_array.mean()),
    }
    if lengths is not None:
        trajectory_lengths = np.asarray(lengths, dtype=np.int64)
        if (
            trajectory_lengths.ndim != 1
            or len(trajectory_lengths) == 0
            or (trajectory_lengths < 1).any()
            or int(trajectory_lengths.sum()) != len(advantage_array)
        ):
            raise ValueError("trajectory_lengths 与决策数组不一致")
        group_index = np.repeat(np.arange(len(trajectory_lengths)), trajectory_lengths)
        sums = np.bincount(group_index, weights=advantage_array)
        counts = np.bincount(group_index)
        means = sums / counts
        expanded_means = np.repeat(means, trajectory_lengths)
        total_sq = float(np.sum(advantage_array**2))
        within_sq = float(np.sum((advantage_array - expanded_means) ** 2))
        result["player_games"] = int(len(trajectory_lengths))
        result["raw_advantage_squared_within_player_game_share"] = (
            within_sq / total_sq if total_sq > 0.0 else 0.0
        )
    return result
