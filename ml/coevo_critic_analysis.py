"""Descriptive aggregation for the read-only R1 critic calibration diagnostic.

The inputs are already-computed per-target calibration reports.  Nothing in
this module fits a model, changes a checkpoint or turns a descriptive contrast
into a promotion decision.  Role summaries average the per-target metrics with
equal weight per target; they never pool predictions from different models
into a single calibration regression.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .generator_calibration import (
    critic_slice_masks,
    gae_targets,
)

PREDICTORS = ("old_value", "gae_target")
ROLE_ORDER = ("parent", "mc", "gae")
SLICE_LABELS: dict[str, tuple[str, ...]] = {
    "player_count": ("2", "3", "4", "5", "6", "7", "8"),
    "phase": ("initial", "normal", "selection"),
    "round_bucket": ("1-3", "4-6", "7-10", "11-20", "21+"),
    "relative_decision_position": (
        "0-20%",
        "20-40%",
        "40-60%",
        "60-80%",
        "80-100%",
    ),
    "controller": ("selfplay", "mixed_population"),
}
REPORT_METRICS = (
    "mean_actual",
    "mean_prediction",
    "bias_prediction_minus_actual",
    "rmse",
    "mae",
    "actual_std",
    "prediction_std",
    "correlation",
    "calibration_slope_actual_on_prediction",
    "calibration_intercept",
    "explained_variance",
)
DIFFERENCE_METRICS = REPORT_METRICS + ("abs_bias", "abs_slope_error")
BOOTSTRAP_METRICS = (
    "explained_variance",
    "bias_prediction_minus_actual",
    "rmse",
    "calibration_slope_actual_on_prediction",
    "abs_bias",
    "abs_slope_error",
)


def target_role(target: Mapping[str, Any]) -> str:
    """Maps a diagnostic target to one of parent / mc / gae."""

    if target.get("role") == "parent":
        return "parent"
    arm = target.get("arm")
    if target.get("role") == "child" and arm in {"mc", "gae"}:
        return str(arm)
    raise ValueError(f"无法识别诊断目标角色：{target.get('id')!r}")


def _metric_stats(values: Sequence[float | None]) -> dict[str, Any] | None:
    present = np.asarray([float(value) for value in values if value is not None])
    if len(present) == 0:
        return None
    return {
        "mean": float(present.mean()),
        "min": float(present.min()),
        "max": float(present.max()),
    }


def _metrics_from_calibration(
    calibration: Mapping[str, Any],
    predictor: str,
    slice_name: str | None,
    label: str | None = None,
) -> Mapping[str, Any]:
    entry = calibration["predictors"][predictor]
    if slice_name is None:
        return entry["overall"]
    return entry["slices"][slice_name][label]


def _group_summary(
    target_ids: Sequence[str],
    calibrations: Mapping[str, Mapping[str, Any]],
    predictor: str,
    slice_name: str | None,
    label: str | None = None,
) -> dict[str, Any]:
    metrics = [
        _metrics_from_calibration(calibrations[target_id], predictor, slice_name, label)
        for target_id in target_ids
    ]
    decisions = [int(metric["decisions"]) for metric in metrics]
    return {
        "targets": len(target_ids),
        "decisions": {
            "total": sum(decisions),
            "min": min(decisions),
            "max": max(decisions),
        },
        "metrics": {
            name: _metric_stats(
                [
                    None if metric.get(name) is None else float(metric[name])
                    for metric in metrics
                ]
            )
            for name in REPORT_METRICS
        },
    }


def summarize_by_role(
    targets: Sequence[Mapping[str, Any]],
    calibrations: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Equal-weight mean/min/max of each per-target metric, by target role."""

    result: dict[str, Any] = {}
    for role in ROLE_ORDER:
        ids = [str(target["id"]) for target in targets if target_role(target) == role]
        role_entry: dict[str, Any] = {"targets": ids, "predictors": {}}
        for predictor in PREDICTORS:
            entry: dict[str, Any] = {
                "overall": _group_summary(ids, calibrations, predictor, None),
                "slices": {},
            }
            for slice_name, labels in SLICE_LABELS.items():
                entry["slices"][slice_name] = {
                    label: _group_summary(
                        ids, calibrations, predictor, slice_name, label
                    )
                    for label in labels
                }
            role_entry["predictors"][predictor] = entry
        result[role] = role_entry
    return result


def _numeric_difference(
    gae: Mapping[str, Any], mc: Mapping[str, Any]
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for name in REPORT_METRICS:
        a = gae.get(name)
        b = mc.get(name)
        result[name] = None if a is None or b is None else float(a) - float(b)
    gae_bias = gae.get("bias_prediction_minus_actual")
    mc_bias = mc.get("bias_prediction_minus_actual")
    result["abs_bias"] = (
        None
        if gae_bias is None or mc_bias is None
        else abs(float(gae_bias)) - abs(float(mc_bias))
    )
    gae_slope = gae.get("calibration_slope_actual_on_prediction")
    mc_slope = mc.get("calibration_slope_actual_on_prediction")
    result["abs_slope_error"] = (
        None
        if gae_slope is None or mc_slope is None
        else abs(float(gae_slope) - 1.0) - abs(float(mc_slope) - 1.0)
    )
    return result


def paired_block_differences(
    targets: Sequence[Mapping[str, Any]],
    calibrations: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Per-block gae-minus-mc differences, preserving protocol block order."""

    blocks: dict[str, dict[str, str]] = {}
    for target in targets:
        if target.get("role") != "child":
            continue
        block = str(target["block"])
        arm = str(target["arm"])
        if arm in blocks.setdefault(block, {}):
            raise ValueError(f"块 {block} 的臂 {arm} 重复")
        blocks[block][arm] = str(target["id"])

    result: list[dict[str, Any]] = []
    for block, arms in blocks.items():
        if set(arms) != {"mc", "gae"}:
            raise ValueError(f"块 {block} 必须恰有 mc 与 gae：{sorted(arms)}")
        entry: dict[str, Any] = {
            "block": block,
            "targets": {"mc": arms["mc"], "gae": arms["gae"]},
            "predictors": {},
        }
        for predictor in PREDICTORS:
            predictor_entry: dict[str, Any] = {"overall": {}, "slices": {}}
            groups: list[tuple[str | None, str | None, str]] = [(None, None, "overall")]
            for slice_name, labels in SLICE_LABELS.items():
                groups.extend(
                    (slice_name, label, f"{slice_name}/{label}") for label in labels
                )
            for slice_name, label, _ in groups:
                mc = _metrics_from_calibration(
                    calibrations[arms["mc"]], predictor, slice_name, label
                )
                gae = _metrics_from_calibration(
                    calibrations[arms["gae"]], predictor, slice_name, label
                )
                comparison = {
                    "mc": dict(mc),
                    "gae": dict(gae),
                    "difference_gae_minus_mc": _numeric_difference(gae, mc),
                }
                if slice_name is None:
                    predictor_entry["overall"] = comparison
                else:
                    predictor_entry["slices"].setdefault(slice_name, {})[label] = comparison
            entry["predictors"][predictor] = predictor_entry
        result.append(entry)
    return result


def summarize_block_differences(
    block_differences: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Mean and sign counts of the four same-block gae-minus-mc contrasts."""

    result: dict[str, Any] = {}
    for predictor in PREDICTORS:
        predictor_entry: dict[str, Any] = {"overall": {}, "slices": {}}
        groups: list[tuple[str | None, str | None]] = [(None, None)]
        for slice_name, labels in SLICE_LABELS.items():
            groups.extend((slice_name, label) for label in labels)
        for slice_name, label in groups:
            if slice_name is None:
                comparisons = [
                    block["predictors"][predictor]["overall"]
                    for block in block_differences
                ]
            else:
                comparisons = [
                    block["predictors"][predictor]["slices"][slice_name][label]
                    for block in block_differences
                ]
            diffs = [comparison["difference_gae_minus_mc"] for comparison in comparisons]
            summary = {}
            for name in DIFFERENCE_METRICS:
                values = [value[name] for value in diffs if value.get(name) is not None]
                summary[name] = {
                    "mean": float(np.mean(values)) if values else None,
                    "min": float(min(values)) if values else None,
                    "max": float(max(values)) if values else None,
                    "positive_blocks": sum(value > 0 for value in values),
                    "negative_blocks": sum(value < 0 for value in values),
                    "zero_blocks": sum(value == 0 for value in values),
                }
            if slice_name is None:
                predictor_entry["overall"] = summary
            else:
                predictor_entry["slices"].setdefault(slice_name, {})[label] = summary
        result[predictor] = predictor_entry
    return result


def metrics_from_game_sums(game_sums: np.ndarray) -> np.ndarray:
    """Vectorised calibration metrics from per-game sufficient statistics.

    The last axis contains, in order: decisions, sums of actual, prediction,
    actual squared, prediction squared, prediction*actual, and squared error.
    The return columns are EV, bias (prediction - actual), RMSE, actual-on-
    prediction slope, absolute bias and absolute slope error.
    """

    sums = np.asarray(game_sums, dtype=np.float64)
    if sums.shape[-1] != 7:
        raise ValueError("game_sums 最后一维必须是 7")
    n, sy, sp, sy2, sp2, spy, sse = [sums[..., index] for index in range(7)]
    with np.errstate(divide="ignore", invalid="ignore"):
        explained_variance = 1.0 - sse / (sy2 - sy * sy / n)
        bias = (sp - sy) / n
        rmse = np.sqrt(sse / n)
        slope = (spy - sp * sy / n) / (sp2 - sp * sp / n)
    return np.stack(
        [
            explained_variance,
            bias,
            rmse,
            slope,
            np.abs(bias),
            np.abs(slope - 1.0),
        ],
        axis=-1,
    )


def _game_sums(
    records: Mapping[str, np.ndarray],
    prediction: np.ndarray,
    mask: np.ndarray,
    games: int,
) -> np.ndarray:
    game_id = np.asarray(records["game_id"], dtype=np.int64)
    actual = np.asarray(records["return"], dtype=np.float64)
    weight = np.asarray(mask, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    columns = (
        weight,
        actual * weight,
        prediction * weight,
        actual * actual * weight,
        prediction * prediction * weight,
        prediction * actual * weight,
        (prediction - actual) ** 2 * weight,
    )
    return np.stack(
        [
            np.bincount(game_id, weights=column, minlength=games)
            for column in columns
        ],
        axis=1,
    )


def bootstrap_paired_block_differences(
    targets: Sequence[Mapping[str, Any]],
    records_by_target: Mapping[str, Mapping[str, np.ndarray]],
    *,
    replicates: int = 1000,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Game-cluster bootstrap CIs for the four-block mean paired contrast.

    Within each block, games are resampled with replacement and the same game
    indices are used for both arms.  The four block mean differences are then
    averaged with equal weight.  This is a descriptive sampling-uncertainty
    band for the fixed four blocks, not a new preregistered decision threshold.
    """

    if replicates < 1:
        raise ValueError("replicates 必须为正")
    blocks: dict[str, dict[str, str]] = {}
    for target in targets:
        if target.get("role") != "child":
            continue
        block = str(target["block"])
        arm = str(target["arm"])
        blocks.setdefault(block, {})[arm] = str(target["id"])
    if not blocks:
        raise ValueError("没有可比较的子代块")
    for block, arms in blocks.items():
        if set(arms) != {"mc", "gae"}:
            raise ValueError(f"块 {block} 必须恰有 mc 与 gae：{sorted(arms)}")

    first_records = records_by_target[next(iter(records_by_target))]
    game_id = np.asarray(first_records["game_id"], dtype=np.int64)
    games = int(game_id.max()) + 1
    if not np.array_equal(np.unique(game_id), np.arange(games)):
        raise ValueError("game_id 必须从零连续编号")
    if any(
        int(np.asarray(record["game_id"]).max()) + 1 != games
        for record in records_by_target.values()
    ):
        raise ValueError("所有 target 的 game_id 数量必须一致")

    predictions: dict[str, dict[str, np.ndarray]] = {}
    masks_by_target: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for target_id, records in records_by_target.items():
        gae, _ = gae_targets(records, gae_lambda=0.95, gamma=1.0)
        predictions[target_id] = {
            "old_value": np.asarray(records["value"], dtype=np.float64),
            "gae_target": gae,
        }
        masks_by_target[target_id] = critic_slice_masks(records)

    stats: dict[tuple[str, str, str, str], np.ndarray] = {}
    for target_id, records in records_by_target.items():
        masks = masks_by_target[target_id]
        for predictor in PREDICTORS:
            stats[(target_id, predictor, "overall", "")] = _game_sums(
                records,
                predictions[target_id][predictor],
                np.ones(len(records["value"]), dtype=bool),
                games,
            )
            for slice_name, labels in SLICE_LABELS.items():
                for label in labels:
                    if label not in masks[slice_name]:
                        raise ValueError(
                            f"{target_id} 缺少预设切片 {slice_name}/{label}"
                        )
                    stats[(target_id, predictor, slice_name, label)] = _game_sums(
                        records,
                        predictions[target_id][predictor],
                        masks[slice_name][label],
                        games,
                    )

    rng = np.random.default_rng(int(seed))
    weights: dict[str, np.ndarray] = {}
    rows = np.arange(replicates, dtype=np.int64)[:, None]
    for block in blocks:
        indices = rng.integers(0, games, size=(replicates, games))
        weights[block] = np.bincount(
            (indices + rows * games).ravel(), minlength=replicates * games
        ).reshape(replicates, games).astype(np.float64)

    def summarise(slice_name: str | None, label: str) -> dict[str, Any]:
        group_replicates = []
        for block in blocks:
            per_arm: dict[str, np.ndarray] = {}
            for arm in ("mc", "gae"):
                target_id = blocks[block][arm]
                game_stats = stats[
                    (target_id, predictor, slice_name or "overall", label)
                ]
                per_arm[arm] = metrics_from_game_sums(weights[block] @ game_stats)
            with np.errstate(invalid="ignore"):
                group_replicates.append(per_arm["gae"] - per_arm["mc"])
        distribution = np.mean(np.stack(group_replicates, axis=0), axis=0)
        summary: dict[str, Any] = {}
        for index, name in enumerate(BOOTSTRAP_METRICS):
            finite = distribution[:, index][np.isfinite(distribution[:, index])]
            summary[name] = {
                "ci95_low": (
                    float(np.percentile(finite, 2.5)) if len(finite) else None
                ),
                "ci95_high": (
                    float(np.percentile(finite, 97.5)) if len(finite) else None
                ),
                "finite_replicates": int(len(finite)),
            }
        return summary

    result: dict[str, Any] = {
        "replicates": int(replicates),
        "seed": int(seed),
        "resampling_unit": "game_id cluster; same sampled game indices for mc and gae within each block",
        "aggregation": "equal-weight mean of the four block gae-minus-mc differences",
        "note": "descriptive uncertainty only; not a preregistered decision gate",
        "predictors": {},
    }
    for predictor in PREDICTORS:
        entry: dict[str, Any] = {"overall": summarise(None, ""), "slices": {}}
        for slice_name, labels in SLICE_LABELS.items():
            entry["slices"][slice_name] = {
                label: summarise(slice_name, label) for label in labels
            }
        result["predictors"][predictor] = entry
    return result


__all__ = [
    "BOOTSTRAP_METRICS",
    "DIFFERENCE_METRICS",
    "PREDICTORS",
    "REPORT_METRICS",
    "ROLE_ORDER",
    "SLICE_LABELS",
    "bootstrap_paired_block_differences",
    "metrics_from_game_sums",
    "paired_block_differences",
    "summarize_block_differences",
    "summarize_by_role",
    "target_role",
]
