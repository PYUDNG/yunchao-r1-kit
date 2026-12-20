"""Prediction-calibration collection and statistics for M3.

The target is the final rank score (wins are positive, last place is
negative).  Metrics are reported for both raw and zero-sum-normalized value
outputs so the effect of ADR-023's structural calibration can be audited.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .search_eval import play_game_with_controllers


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def calibration_metrics(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    """Returns error, bias, slope/intercept, and equal-count reliability bins."""
    if not pairs:
        return {"n": 0}
    predicted = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
    actual = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    errors = predicted - actual
    if len(predicted) >= 2 and float(np.var(predicted)) > 0.0:
        slope, intercept = np.polyfit(predicted, actual, 1)
        slope_value = float(slope)
        intercept_value = float(intercept)
    else:
        slope_value = None
        intercept_value = None
    bin_count = min(5, len(predicted))
    order = np.argsort(predicted, kind="mergesort")
    sorted_predicted = predicted[order]
    sorted_actual = actual[order]
    bins = []
    for index in range(bin_count):
        start = int(round(index * len(predicted) / bin_count))
        end = int(round((index + 1) * len(predicted) / bin_count))
        if end <= start:
            continue
        part_predicted = sorted_predicted[start:end]
        part_actual = sorted_actual[start:end]
        bins.append(
            {
                "count": int(end - start),
                "predicted_min": float(part_predicted.min()),
                "predicted_max": float(part_predicted.max()),
                "predicted_mean": float(part_predicted.mean()),
                "actual_mean": float(part_actual.mean()),
                "mean_bias": float(np.mean(part_predicted - part_actual)),
            }
        )
    calibrated_error = (
        float(
            sum(
                item["count"] * abs(item["predicted_mean"] - item["actual_mean"])
                for item in bins
            )
            / len(predicted)
        )
        if bins
        else None
    )
    return {
        "n": int(len(predicted)),
        "predicted_mean": float(predicted.mean()),
        "actual_mean": float(actual.mean()),
        "mean_bias": float(errors.mean()),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "slope": slope_value,
        "intercept": intercept_value,
        "correlation": _pearson(predicted, actual),
        "binned_calibration_error": calibrated_error,
        "reliability_bins": bins,
    }


def collect_calibration(
    client: Any,
    analyzer: Any,
    *,
    players_list: tuple[int, ...],
    events: tuple[str, ...],
    games: int,
    seed_base: str = "m3-calib",
) -> dict[str, Any]:
    """Plays all-model direct games and collects value predictions by seat."""
    if games < 1:
        raise ValueError("games 必须为正数")
    groups: list[dict[str, Any]] = []
    overall_all_normalized: list[tuple[float, float]] = []
    overall_all_raw: list[tuple[float, float]] = []
    overall_last_normalized: list[tuple[float, float]] = []
    overall_last_raw: list[tuple[float, float]] = []
    for players in players_list:
        for event in events:
            all_normalized: list[tuple[float, float]] = []
            all_raw: list[tuple[float, float]] = []
            last_normalized: list[tuple[float, float]] = []
            last_raw: list[tuple[float, float]] = []
            for game_index in range(games):
                seed = f"{seed_base}-{players}-{event}-{game_index}"
                result = play_game_with_controllers(
                    client,
                    analyzer,
                    ["model"] * players,
                    seed=seed,
                    event=event,
                    record_values=True,
                )
                for player_data in result["calibration"].values():
                    actual = float(player_data["actual"])
                    predictions = player_data["predictions"]
                    for prediction in predictions:
                        all_normalized.append((float(prediction["value"]), actual))
                        all_raw.append((float(prediction["raw"]), actual))
                    if predictions:
                        last_normalized.append(
                            (float(predictions[-1]["value"]), actual)
                        )
                        last_raw.append((float(predictions[-1]["raw"]), actual))
            group = {
                "players": players,
                "event": event,
                "games": games,
                "all_decisions": {
                    "normalized": calibration_metrics(all_normalized),
                    "raw": calibration_metrics(all_raw),
                },
                "last_decisions": {
                    "normalized": calibration_metrics(last_normalized),
                    "raw": calibration_metrics(last_raw),
                },
            }
            groups.append(group)
            overall_all_normalized.extend(all_normalized)
            overall_all_raw.extend(all_raw)
            overall_last_normalized.extend(last_normalized)
            overall_last_raw.extend(last_raw)
    return {
        "protocol": {
            "players": list(players_list),
            "events": list(events),
            "games_per_group": games,
            "seed_base": seed_base,
            "controllers": "all direct model (argmax policy)",
            "target": "final rank score",
        },
        "groups": groups,
        "overall": {
            "all_decisions": {
                "normalized": calibration_metrics(overall_all_normalized),
                "raw": calibration_metrics(overall_all_raw),
            },
            "last_decisions": {
                "normalized": calibration_metrics(overall_last_normalized),
                "raw": calibration_metrics(overall_last_raw),
            },
        },
    }
