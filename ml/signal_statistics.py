"""Pure statistics for read-only PPO learning-signal diagnostics."""

from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np

BOOTSTRAP_SEED = 20261225
BOOTSTRAP_SAMPLES = 1000
RETURN_SCALES = ("legacy", "per-player")


def flatten_records(
    records: list[dict[str, Any]],
    *,
    training_return_scale: str = "legacy",
) -> dict[str, np.ndarray]:
    """Converts per-decision dictionaries into compact analysis arrays.

    ``legacy`` means the model predicts raw ``rank_score / 100`` and the
    normalized view is that prediction divided by ``players - 1``.
    ``per-player`` means the model natively predicts the normalized target;
    its raw-scale equivalent is the native output multiplied by ``players - 1``.
    """
    if not records:
        raise ValueError("没有诊断决策记录")
    if training_return_scale not in RETURN_SCALES:
        raise ValueError(f"未知训练回报尺度：{training_return_scale!r}")

    def values(key: str) -> np.ndarray:
        return np.asarray([record[key] for record in records])

    players = values("players").astype(np.int16)
    returns = values("return").astype(np.float64)
    total_values = values("value").astype(np.float64)
    scale = (players - 1).astype(np.float64)
    raw_prediction = (
        total_values * scale
        if training_return_scale == "per-player"
        else total_values.copy()
    )
    normalized_value = (
        total_values.copy()
        if training_return_scale == "per-player"
        else total_values / scale
    )
    normalized_return = returns / scale
    advantage = returns - raw_prediction
    normalized_advantage = normalized_return - normalized_value
    arrays = {
        "game_id": values("game_id").astype(np.int32),
        "batch": values("batch").astype(np.int16),
        "task_index": values("task_index").astype(np.int16),
        "players": players,
        "event": values("event").astype(f"<U{max(1, max(len(v) for v in values('event')))}"),
        "controller": values("controller").astype(
            f"<U{max(1, max(len(v) for v in values('controller')))}"
        ),
        "phase": values("phase").astype(
            f"<U{max(1, max(len(v) for v in values('phase')))}"
        ),
        "round": values("round").astype(np.int16),
        "alive": values("alive").astype(np.int8),
        "decision_index": values("decision_index").astype(np.int16),
        "seat_decisions": values("seat_decisions").astype(np.int16),
        "opponent_index": values("opponent_index").astype(np.int8),
        "steps": values("steps").astype(np.int16),
        "value": total_values,
        "raw_prediction": raw_prediction,
        "return": returns,
    }
    arrays["normalized_value"] = normalized_value
    arrays["normalized_return"] = normalized_return
    arrays["advantage"] = advantage
    arrays["normalized_advantage"] = normalized_advantage
    arrays["ppo_advantage"] = (
        normalized_advantage
        if training_return_scale == "per-player"
        else advantage
    )
    return arrays


def _derived_seed(base: int, label: str) -> int:
    return (int(base) ^ (zlib.crc32(label.encode("utf-8")) & 0x7FFFFFFF)) & 0xFFFFFFFF


def _ev_point(y: np.ndarray, p: np.ndarray) -> float | None:
    centered = y - y.mean()
    denominator = float(np.dot(centered, centered))
    if denominator <= 1e-15:
        return None
    sse = float(np.dot(y - p, y - p))
    return 1.0 - sse / denominator


def _bootstrap_ev(
    game_ids: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    *,
    seed: int,
    samples: int = BOOTSTRAP_SAMPLES,
) -> tuple[float | None, list[float | None]]:
    _, inverse = np.unique(game_ids, return_inverse=True)
    groups = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=groups).astype(np.float64)
    sum_y = np.bincount(inverse, weights=y, minlength=groups)
    sum_y2 = np.bincount(inverse, weights=y * y, minlength=groups)
    sum_sse = np.bincount(inverse, weights=(y - p) ** 2, minlength=groups)
    point = _ev_point(y, p)
    if point is None:
        return None, [None, None]
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, groups, size=(samples, groups))
    boot_n = counts[indices].sum(axis=1)
    boot_sum = sum_y[indices].sum(axis=1)
    boot_sum2 = sum_y2[indices].sum(axis=1)
    boot_sse = sum_sse[indices].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = boot_sum2 - boot_sum * boot_sum / boot_n
        values = np.where(variance > 1e-15, 1.0 - boot_sse / variance, np.nan)
    if np.all(np.isnan(values)):
        return point, [None, None]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return point, [float(low), float(high)]


def _target_metrics(
    game_ids: np.ndarray,
    y: np.ndarray,
    prediction: np.ndarray,
    *,
    label: str,
    bootstrap: bool,
    seed: int,
) -> dict[str, Any]:
    residual = y - prediction
    y_std = float(y.std())
    prediction_std = float(prediction.std())
    denominator = float(np.dot(prediction - prediction.mean(), prediction - prediction.mean()))
    slope = (
        float(np.dot(prediction - prediction.mean(), y - y.mean()) / denominator)
        if denominator > 1e-15
        else None
    )
    intercept = float(y.mean() - slope * prediction.mean()) if slope is not None else None
    explained_variance = _ev_point(y, prediction)
    metrics: dict[str, Any] = {
        "mean_actual": float(y.mean()),
        "mean_predicted": float(prediction.mean()),
        "mean_error_actual_minus_predicted": float(residual.mean()),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "actual_std": y_std,
        "predicted_std": prediction_std,
        "advantage_std": float(residual.std()),
        "centered_advantage_variance_ratio": (
            float(residual.var() / y.var()) if y.var() > 1e-15 else None
        ),
        "correlation": (
            float(np.corrcoef(prediction, y)[0, 1])
            if prediction_std > 1e-15 and y_std > 1e-15
            else None
        ),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "explained_variance": explained_variance,
    }
    if bootstrap:
        _, interval = _bootstrap_ev(game_ids, y, prediction, seed=seed)
        metrics["explained_variance_ci95_low"] = interval[0]
        metrics["explained_variance_ci95_high"] = interval[1]
    return {f"{label}_{key}": value for key, value in metrics.items()}


def _bootstrap_advantage_mean(
    game_ids: np.ndarray,
    advantage: np.ndarray,
    *,
    seed: int,
    samples: int = BOOTSTRAP_SAMPLES,
) -> list[float]:
    _, inverse = np.unique(game_ids, return_inverse=True)
    groups = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=groups).astype(np.float64)
    sums = np.bincount(inverse, weights=advantage, minlength=groups)
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, groups, size=(samples, groups))
    means = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def describe_group(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray | None = None,
    *,
    label: str,
    bootstrap: bool = True,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarizes raw and player-count-normalized value predictions."""
    if indices is None:
        game_ids = arrays["game_id"]
        y_raw = arrays["return"]
        p_raw = arrays.get("raw_prediction", arrays["value"])
        y_norm = arrays["normalized_return"]
        p_norm = arrays["normalized_value"]
        advantage = arrays["advantage"]
        normalized_advantage = arrays["normalized_advantage"]
    else:
        game_ids = arrays["game_id"][indices]
        y_raw = arrays["return"][indices]
        p_raw = arrays.get("raw_prediction", arrays["value"])[indices]
        y_norm = arrays["normalized_return"][indices]
        p_norm = arrays["normalized_value"][indices]
        advantage = arrays["advantage"][indices]
        normalized_advantage = arrays["normalized_advantage"][indices]
    if len(y_raw) == 0:
        raise ValueError(f"分组 {label} 没有决策")
    seed_raw = _derived_seed(bootstrap_seed, label + ":raw")
    seed_norm = _derived_seed(bootstrap_seed, label + ":normalized")
    result: dict[str, Any] = {
        "label": label,
        "games": int(len(np.unique(game_ids))),
        "decisions": int(len(y_raw)),
        "raw_return_mean": float(y_raw.mean()),
        "raw_return_std": float(y_raw.std()),
        "advantage_mean": float(advantage.mean()),
        "advantage_std": float(advantage.std()),
        "normalized_advantage_mean": float(normalized_advantage.mean()),
        "normalized_advantage_std": float(normalized_advantage.std()),
        "training_advantage_mean": float(
            arrays.get("ppo_advantage", advantage)[indices].mean()
            if indices is not None
            else arrays.get("ppo_advantage", advantage).mean()
        ),
        "training_advantage_std": float(
            arrays.get("ppo_advantage", advantage)[indices].std()
            if indices is not None
            else arrays.get("ppo_advantage", advantage).std()
        ),
    }
    if bootstrap:
        result["advantage_mean_ci95_low"], result["advantage_mean_ci95_high"] = (
            _bootstrap_advantage_mean(game_ids, advantage, seed=seed_raw)
        )
    result.update(
        _target_metrics(
            game_ids,
            y_raw,
            p_raw,
            label="raw",
            bootstrap=bootstrap,
            seed=seed_raw,
        )
    )
    result.update(
        _target_metrics(
            game_ids,
            y_norm,
            p_norm,
            label="normalized",
            bootstrap=bootstrap,
            seed=seed_norm,
        )
    )
    return result


def calibration_deciles(
    y: np.ndarray, prediction: np.ndarray
) -> list[dict[str, Any]]:
    """Equal-count calibration bins from lowest to highest predicted value."""
    order = np.argsort(prediction, kind="mergesort")
    bins: list[dict[str, Any]] = []
    for index, members in enumerate(np.array_split(order, 10), start=1):
        if len(members) == 0:
            continue
        actual = y[members]
        predicted = prediction[members]
        bins.append(
            {
                "bin": index,
                "count": int(len(members)),
                "mean_predicted": float(predicted.mean()),
                "mean_actual": float(actual.mean()),
                "rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
            }
        )
    return bins


def composition(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Reports game-weighted and decision-weighted controller composition."""
    groups: dict[str, Any] = {}
    for controller in sorted(set(arrays["controller"].tolist())):
        mask = arrays["controller"] == controller
        groups[str(controller)] = {
            "games": int(len(np.unique(arrays["game_id"][mask]))),
            "decisions": int(mask.sum()),
        }
    player_groups: dict[str, Any] = {}
    for players in sorted(set(arrays["players"].tolist())):
        mask = arrays["players"] == players
        player_groups[str(int(players))] = {
            "games": int(len(np.unique(arrays["game_id"][mask]))),
            "decisions": int(mask.sum()),
        }
    event_groups: dict[str, Any] = {}
    for event in sorted(set(arrays["event"].tolist())):
        mask = arrays["event"] == event
        event_groups[str(event)] = {
            "games": int(len(np.unique(arrays["game_id"][mask]))),
            "decisions": int(mask.sum()),
        }
    total_games = len(np.unique(arrays["game_id"]))
    total_decisions = len(arrays["game_id"])
    return {
        "total_games": int(total_games),
        "total_decisions": int(total_decisions),
        "expected_nominal_game_shares": {
            "selfplay": 0.40,
            "greedy": 0.30,
            "checkpoint": 0.30,
        },
        "by_controller": groups,
        "by_players": player_groups,
        "by_event": event_groups,
    }


def standardized_advantage_shares(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Approximates PPO's per-batch global advantage normalization."""
    raw = arrays.get("ppo_advantage", arrays["advantage"]).astype(np.float64)
    normalized = arrays["normalized_advantage"].astype(np.float64)
    standardized = np.empty(len(raw), dtype=np.float64)
    per_batch: list[dict[str, float | int]] = []
    for batch in sorted(set(arrays["batch"].tolist())):
        mask = arrays["batch"] == batch
        values = raw[mask]
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        standardized[mask] = (values - mean) / (std + 1e-8)
        per_batch.append(
            {
                "batch": int(batch),
                "decisions": int(mask.sum()),
                "mean_advantage": mean,
                "std_advantage": std,
            }
        )
    total_raw_sq = float(np.dot(raw, raw))
    total_normalized_sq = float(np.dot(normalized, normalized))
    total_standardized_sq = float(np.dot(standardized, standardized))
    output: dict[str, Any] = {"per_batch": per_batch, "groups": {}}
    for field in ("players", "phase", "controller"):
        sections: dict[str, Any] = {}
        for value in sorted(set(arrays[field].tolist())):
            mask = arrays[field] == value
            sections[str(value)] = {
                "decisions": int(mask.sum()),
                "decision_share": float(mask.sum() / len(raw)),
                "raw_advantage_square_share": (
                    float(np.dot(raw[mask], raw[mask]) / total_raw_sq)
                    if total_raw_sq > 0
                    else None
                ),
                "training_advantage_square_share": (
                    float(np.dot(raw[mask], raw[mask]) / total_raw_sq)
                    if total_raw_sq > 0
                    else None
                ),
                "normalized_advantage_square_share": (
                    float(np.dot(normalized[mask], normalized[mask]) / total_normalized_sq)
                    if total_normalized_sq > 0
                    else None
                ),
                "standardized_advantage_square_share": (
                    float(
                        np.dot(standardized[mask], standardized[mask])
                        / total_standardized_sq
                    )
                    if total_standardized_sq > 0
                    else None
                ),
                "standardized_advantage_mean": float(standardized[mask].mean()),
                "standardized_advantage_std": float(standardized[mask].std()),
            }
        output["groups"][field] = sections
    return output


def per_batch_explained_variance(
    arrays: dict[str, np.ndarray],
    *,
    target_field: str = "return",
    prediction_field: str = "raw_prediction",
) -> dict[str, Any]:
    values: list[float] = []
    for batch in sorted(set(arrays["batch"].tolist())):
        mask = arrays["batch"] == batch
        prediction = arrays.get(prediction_field, arrays["value"])
        value = _ev_point(arrays[target_field][mask], prediction[mask])
        if value is not None:
            values.append(value)
    if not values:
        return {"batches": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
    return {
        "batches": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def summarize(
    arrays: dict[str, np.ndarray],
    *,
    target_scale: str = "legacy",
) -> dict[str, Any]:
    """Produces the complete preregistered statistical readout."""
    if target_scale not in RETURN_SCALES:
        raise ValueError(f"未知训练回报尺度：{target_scale!r}")
    groups: dict[str, Any] = {}
    for field in ("players", "event", "phase", "controller"):
        section: dict[str, Any] = {}
        for value in sorted(set(arrays[field].tolist())):
            label = f"{field}={value}"
            section[str(value)] = describe_group(
                arrays,
                np.flatnonzero(arrays[field] == value),
                label=label,
            )
        groups[field] = section
    return {
        "overall": describe_group(arrays, label="overall"),
        "groups": groups,
        "raw_calibration_deciles": calibration_deciles(
            arrays["return"], arrays.get("raw_prediction", arrays["value"])
        ),
        "normalized_calibration_deciles": calibration_deciles(
            arrays["normalized_return"], arrays["normalized_value"]
        ),
        "composition": composition(arrays),
        "ppo_standardized_advantages": standardized_advantage_shares(arrays),
        "raw_explained_variance_by_batch": per_batch_explained_variance(arrays),
        "normalized_explained_variance_by_batch": per_batch_explained_variance(
            arrays,
            target_field="normalized_return",
            prediction_field="normalized_value",
        ),
        "target_scale": target_scale,
    }


def json_safe(value: Any) -> Any:
    """Recursively converts numpy scalars and non-finite floats for strict JSON."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
