"""Read-only calibration diagnostics for the R1 policy generator.

The functions in this module only consume recorded decisions, old value
predictions and terminal outcomes.  They never run an optimizer or write a
model.  The GAE columns are recomputed descriptive targets, not a new training
run or a quality score.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .coevo_signal_audit import player_game_groups
from .credit_assignment import trajectory_targets, validate_gae_options


def _finite_array(values: Any, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{label} 必须是一维数组")
    if len(array) == 0:
        raise ValueError(f"{label} 不能为空")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} 含非有限值")
    return array


def calibration_metrics(actual: Any, prediction: Any) -> dict[str, Any]:
    """Squared-error, bias and linear calibration metrics.

    ``calibration_slope`` is the OLS slope of actual on prediction.  A slope
    near one with correlation near one means the prediction is calibrated up to
    an intercept; a slope far from one means the prediction is compressed or
    overconfident.  ``explained_variance`` can be negative for a worse-than-mean
    prediction.
    """

    y = _finite_array(actual, "actual")
    p = _finite_array(prediction, "prediction")
    if y.shape != p.shape:
        raise ValueError("actual 与 prediction 长度不一致")
    residual = p - y
    y_variance = float(np.var(y))
    p_variance = float(np.var(p))
    y_std = float(np.std(y))
    p_std = float(np.std(p))
    slope: float | None = None
    intercept: float | None = None
    if p_variance > 1e-15:
        slope = float(np.mean((p - p.mean()) * (y - y.mean())) / p_variance)
        intercept = float(y.mean() - slope * p.mean())
    correlation: float | None = None
    if y_std > 1e-15 and p_std > 1e-15:
        correlation = float(np.corrcoef(p, y)[0, 1])
    explained_variance = (
        float(1.0 - np.mean(residual * residual) / y_variance)
        if y_variance > 1e-15
        else None
    )
    return {
        "decisions": int(len(y)),
        "mean_actual": float(y.mean()),
        "mean_prediction": float(p.mean()),
        "bias_prediction_minus_actual": float(residual.mean()),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "actual_std": y_std,
        "prediction_std": p_std,
        "correlation": correlation,
        "calibration_slope_actual_on_prediction": slope,
        "calibration_intercept": intercept,
        "explained_variance": explained_variance,
    }


def gae_targets(
    records: Mapping[str, np.ndarray],
    *,
    gae_lambda: float = 0.95,
    gamma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Recomputes terminal-reward GAE targets/advantages by player-game."""

    validate_gae_options(gae_lambda=gae_lambda, gamma=gamma)
    for field in ("game_id", "decision_index", "seat_decisions", "value", "return"):
        if field not in records:
            raise ValueError(f"诊断记录缺少字段：{field}")
    groups = player_game_groups(records)
    values = _finite_array(records["value"], "value")
    returns = _finite_array(records["return"], "return")
    if len(groups) != len(values) or len(groups) != len(returns):
        raise ValueError("诊断记录字段长度不一致")
    unique, first, counts = np.unique(groups, return_index=True, return_counts=True)
    if not np.array_equal(unique, np.arange(len(counts))):
        raise ValueError("玩家—对局组不是从零连续编号")
    targets = np.empty(len(values), dtype=np.float64)
    advantages = np.empty(len(values), dtype=np.float64)
    for group, start, count in zip(unique, first, counts):
        terminal = returns[start]
        group_returns = returns[start : start + count]
        if not np.allclose(group_returns, terminal, rtol=1e-12, atol=1e-12):
            raise ValueError("同一玩家—对局内的终局 return 不恒定")
        group_targets, group_advantages = trajectory_targets(
            values[start : start + count],
            float(terminal),
            gae_lambda=gae_lambda,
            gamma=gamma,
            dtype=np.float64,
        )
        targets[start : start + count] = group_targets
        advantages[start : start + count] = group_advantages
        if not np.isfinite(targets[start : start + count]).all():
            raise ValueError(f"玩家—对局组 {int(group)} 的 GAE 目标含非有限值")
    return targets, advantages


def _round_bucket(rounds: np.ndarray) -> np.ndarray:
    edges = np.asarray([0, 3, 6, 10, 20, 10**9], dtype=np.int64)
    labels = np.asarray(["1-3", "4-6", "7-10", "11-20", "21+"], dtype=object)
    which = np.searchsorted(edges, rounds, side="right") - 1
    # Round 0 is recorded for the initial phase; keep it visible as its own
    # bucket rather than folding it into rounds 1-3.
    result = np.empty(len(rounds), dtype=object)
    result[:] = labels[np.clip(which, 0, len(labels) - 1)]
    result[rounds <= 0] = "0/initial"
    return result


def _relative_position_bucket(records: Mapping[str, np.ndarray]) -> np.ndarray:
    index = np.asarray(records["decision_index"], dtype=np.float64)
    total = np.asarray(records["seat_decisions"], dtype=np.float64)
    if index.shape != total.shape:
        raise ValueError("decision_index 与 seat_decisions 长度不一致")
    if (total < 1).any() or (index < 0).any() or (index >= total).any():
        raise ValueError("decision_index 超出玩家—对局长度")
    denominator = np.maximum(total - 1.0, 1.0)
    fraction = np.where(total > 1.0, index / denominator, 1.0)
    edges = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])
    labels = ("0-20%", "20-40%", "40-60%", "60-80%", "80-100%")
    return np.asarray([labels[min(int(np.searchsorted(edges, value, side="right")) - 1, 4)] for value in fraction], dtype=object)


def critic_slice_masks(records: Mapping[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Returns boolean masks for descriptive critic-calibration slices."""

    required = ("players", "phase", "round", "decision_index", "seat_decisions", "value", "return")
    for field in required:
        if field not in records:
            raise ValueError(f"诊断记录缺少字段：{field}")
    length = len(np.asarray(records["value"]))
    for field in required:
        if len(np.asarray(records[field])) != length:
            raise ValueError(f"诊断记录字段 {field} 长度不一致")
    slices: dict[str, dict[str, np.ndarray]] = {}
    players = np.asarray(records["players"]).astype(np.int64)
    slices["player_count"] = {
        str(int(value)): players == value for value in np.unique(players)
    }
    phases = np.asarray(records["phase"]).astype(str)
    slices["phase"] = {str(value): phases == value for value in np.unique(phases)}
    rounds = np.asarray(records["round"]).astype(np.int64)
    round_labels = _round_bucket(rounds)
    slices["round_bucket"] = {
        str(value): round_labels == value for value in np.unique(round_labels)
    }
    position_labels = _relative_position_bucket(records)
    slices["relative_decision_position"] = {
        str(value): position_labels == value for value in np.unique(position_labels)
    }
    if "controller" in records:
        controllers = np.asarray(records["controller"]).astype(str)
        slices["controller"] = {
            str(value): controllers == value for value in np.unique(controllers)
        }
    return slices


def critic_calibration_report(
    records: Mapping[str, np.ndarray],
    *,
    gae_lambda: float = 0.95,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Compares old-value and GAE-target calibration against terminal returns."""

    masks = critic_slice_masks(records)
    actual = _finite_array(records["return"], "return")
    value = _finite_array(records["value"], "value")
    target, _ = gae_targets(records, gae_lambda=gae_lambda, gamma=gamma)
    if len(actual) != len(value):
        raise ValueError("return 与 value 长度不一致")
    predictors = {"old_value": value, "gae_target": target}
    result: dict[str, Any] = {
        "decisions": int(len(actual)),
        "player_games": int(player_game_groups(records).max()) + 1,
        "gae_lambda": float(gae_lambda),
        "gamma": float(gamma),
        "predictors": {},
    }
    if gae_lambda == 1.0 and gamma == 1.0:
        result["gae_target_equals_terminal_return_max_abs_error"] = float(
            np.max(np.abs(target - actual))
        )
    for predictor_name, prediction in predictors.items():
        entry: dict[str, Any] = {
            "overall": calibration_metrics(actual, prediction),
            "slices": {},
        }
        for slice_name, values in masks.items():
            entry["slices"][slice_name] = {
                label: calibration_metrics(actual[mask], prediction[mask])
                for label, mask in values.items()
            }
        result["predictors"][predictor_name] = entry
    return result
