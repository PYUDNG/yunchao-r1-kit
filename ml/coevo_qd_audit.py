"""Read-only quality/diversity diagnostics for the P2-A snapshots.

This module deliberately contains no trainer, optimizer or evaluator side
effects.  It consumes already frozen confirmation rows and an already computed
policy-distance matrix.  Functional profiles are descriptive: the six external
opponents are probes, not a sample of the human player population.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean
from typing import Any, Sequence


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("summary of empty values")
    ordered = sorted(vals)
    n = len(ordered)
    median = (
        ordered[n // 2]
        if n % 2
        else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    )
    return {
        "count": n,
        "mean": mean(vals),
        "min": min(vals),
        "max": max(vals),
        "median": median,
    }


def two_way_profiles(
    rows_by_target: dict[str, dict[str, list[float]]],
    targets: Sequence[str],
    strata: Sequence[str],
) -> dict[str, Any]:
    """Compute target x stratum means, centered profiles and noise summaries.

    ``centered`` removes each target's mean across strata, so a uniformly strong
    target does not look differentiated merely because all its scores are high.
    Expected noise is the variance of a centered cell mean under independent
    sampling within cells, using the observed within-cell standard errors.
    It is a descriptive yardstick, not a formal significance test.
    """

    matrix: dict[str, list[float]] = {}
    ses: dict[str, list[float]] = {}
    counts: dict[str, list[int]] = {}
    for target in targets:
        values: list[float] = []
        standard_errors: list[float] = []
        ns: list[int] = []
        for stratum in strata:
            cell = [float(x) for x in rows_by_target[target][stratum]]
            if len(cell) < 2:
                raise ValueError(f"too few rows for {target}/{stratum}")
            avg = mean(cell)
            variance = sum((x - avg) ** 2 for x in cell) / (len(cell) - 1)
            values.append(avg)
            standard_errors.append(math.sqrt(variance / len(cell)))
            ns.append(len(cell))
        matrix[target] = values
        ses[target] = standard_errors
        counts[target] = ns

    k = len(strata)
    if k < 2:
        raise ValueError("need at least two strata")
    centered: dict[str, list[float]] = {}
    interaction: dict[str, list[float]] = {}
    strata_means = [mean(matrix[target][i] for target in targets) for i in range(k)]
    grand_mean = mean(strata_means)
    per_target: dict[str, dict[str, Any]] = {}
    for target in targets:
        row = matrix[target]
        row_mean = mean(row)
        residuals = [x - row_mean for x in row]
        centered[target] = residuals
        # Double centering removes both this target's general level and the
        # difficulty shared by all targets on a given opponent/table size.
        # Only the target-specific response shape remains.
        residuals2 = [
            matrix[target][i] - row_mean - strata_means[i] + grand_mean
            for i in range(k)
        ]
        interaction[target] = residuals2
        observed_ms = mean(x * x for x in residuals2)
        noise_ms = (
            mean(x * x for x in ses[target])
            * (k - 1)
            / k
            * (len(targets) - 1)
            / len(targets)
        )
        excess_ms = max(0.0, observed_ms - noise_ms)
        best_i = max(range(k), key=lambda i: residuals2[i])
        worst_i = min(range(k), key=lambda i: residuals2[i])
        per_target[target] = {
            "mean_score": row_mean,
            "centered_rms_including_common_difficulty": math.sqrt(
                mean(x * x for x in residuals)
            ),
            "interaction_rms": math.sqrt(observed_ms),
            "expected_interaction_noise_rms": math.sqrt(noise_ms),
            "excess_interaction_rms": math.sqrt(excess_ms),
            "range": max(row) - min(row),
            "best_stratum": strata[best_i],
            "best_interaction": residuals2[best_i],
            "worst_stratum": strata[worst_i],
            "worst_interaction": residuals2[worst_i],
            "cell_se": dict(zip(strata, ses[target])),
        }

    pairs: list[dict[str, Any]] = []
    strong_reversals: list[dict[str, Any]] = []
    for ai in range(len(targets)):
        for bi in range(ai + 1, len(targets)):
            a, b = targets[ai], targets[bi]
            xa, xb = interaction[a], interaction[b]
            dot = sum(x * y for x, y in zip(xa, xb))
            da = math.sqrt(sum(x * x for x in xa))
            db = math.sqrt(sum(x * x for x in xb))
            corr = dot / (da * db) if da > 0 and db > 0 else 0.0
            distance = math.sqrt(sum((x - y) ** 2 for x, y in zip(xa, xb)))
            pairs.append({"a": a, "b": b, "correlation": corr, "centered_distance": distance})
            diffs = [matrix[a][i] - matrix[b][i] for i in range(k)]
            strong_pos = []
            strong_neg = []
            for i, d in enumerate(diffs):
                se = math.sqrt(ses[a][i] ** 2 + ses[b][i] ** 2)
                if d > 2.0 * se:
                    strong_pos.append(strata[i])
                if d < -2.0 * se:
                    strong_neg.append(strata[i])
            if strong_pos and strong_neg:
                strong_reversals.append(
                    {"a": a, "b": b, "a_better": strong_pos, "b_better": strong_neg}
                )

    best_by_stratum: dict[str, dict[str, Any]] = {}
    for i, stratum in enumerate(strata):
        ranked = sorted(targets, key=lambda t: matrix[t][i], reverse=True)
        best = ranked[0]
        best_by_stratum[stratum] = {
            "target": best,
            "score": matrix[best][i],
            "second": ranked[1],
            "second_score": matrix[ranked[1]][i],
            "gap": matrix[best][i] - matrix[ranked[1]][i],
        }

    return {
        "strata": list(strata),
        "matrix": matrix,
        "standard_errors": ses,
        "counts": counts,
        "centered": centered,
        "interaction": interaction,
        "per_target": per_target,
        "pairs": pairs,
        "pair_correlation": _summary([p["correlation"] for p in pairs]),
        "pair_centered_distance": _summary([p["centered_distance"] for p in pairs]),
        "strong_reversals": strong_reversals,
        "best_by_stratum": best_by_stratum,
    }


def group_profile_summary(
    profile: dict[str, Any], group: Sequence[str]
) -> dict[str, Any]:
    """Summarize one predeclared group without choosing its best member."""

    g = list(group)
    pair_index = {
        frozenset((p["a"], p["b"])): p for p in profile["pairs"]
    }
    correlations: list[float] = []
    distances: list[float] = []
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            pair = pair_index.get(frozenset((g[i], g[j])))
            if pair is not None:
                correlations.append(pair["correlation"])
                distances.append(pair["centered_distance"])
    return {
        "members": g,
        "mean_score": mean(profile["per_target"][t]["mean_score"] for t in g),
        "mean_interaction_rms": mean(profile["per_target"][t]["interaction_rms"] for t in g),
        "mean_pair_correlation": mean(correlations),
        "mean_pair_centered_distance": mean(distances),
        "min_pair_centered_distance": min(distances),
        "max_pair_centered_distance": max(distances),
    }


def behavior_diversity(behavior: dict[str, Any]) -> dict[str, Any]:
    """Summarize P2-A within-group and movement distances from a TV matrix."""

    names = list(behavior["names"])
    index = {name: i for i, name in enumerate(names)}
    matrix = behavior["matrix_tv"]

    def tv(a: str, b: str) -> float:
        return float(matrix[index[a]][index[b]])

    def group_stats(group: Sequence[str]) -> dict[str, Any]:
        values = []
        pairs = []
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                value = tv(group[i], group[j])
                values.append(value)
                pairs.append({"a": group[i], "b": group[j], "tv": value})
        return {"summary": _summary(values), "pairs": pairs}

    groups: dict[str, Any] = {}
    g0 = [f"G0-L{i}" for i in range(4)]
    groups["G0"] = group_stats(g0)
    for r in (0, 1):
        for kind, full in (
            ("G1", f"G1-r{r}"),
            ("G2T", f"G2T-r{r}"),
            ("G2S", f"G2S-r{r}"),
            ("G3T", f"G3T-r{r}"),
            ("G3S", f"G3S-r{r}"),
        ):
            group = [f"{full}-L{l}" for l in range(4)]
            groups[key_for_group(kind, r)] = group_stats(group)
    all_t = [f"G3T-r{r}-L{l}" for r in (0, 1) for l in range(4)]
    all_s = [f"G3S-r{r}-L{l}" for r in (0, 1) for l in range(4)]
    groups["all_T-G3"] = group_stats(all_t)
    groups["all_S-G3"] = group_stats(all_s)
    groups["all_16-G3"] = group_stats(all_t + all_s)

    movements: dict[str, Any] = {}
    for r in (0, 1):
        for l in range(4):
            g1 = f"G1-r{r}-L{l}"
            for arm in ("T", "S"):
                g2 = f"G2{arm}-r{r}-L{l}"
                g3 = f"G3{arm}-r{r}-L{l}"
                movements[f"{arm}-r{r}-L{l}"] = {
                    "G1_to_G2": tv(g1, g2),
                    "G2_to_G3": tv(g2, g3),
                    "G1_to_G3": tv(g1, g3),
                }
    movement_comparisons: dict[str, Any] = {}
    for span in ("G1_to_G2", "G2_to_G3", "G1_to_G3"):
        diffs = [
            movements[f"T-r{r}-L{l}"][span] - movements[f"S-r{r}-L{l}"][span]
            for r in (0, 1)
            for l in range(4)
        ]
        movement_comparisons[span] = {
            "T_minus_S": _summary(diffs),
            "positive_blocks": sum(d > 0 for d in diffs),
            "negative_blocks": sum(d < 0 for d in diffs),
        }

    nearest: dict[str, dict[str, Any]] = {}
    for name in all_t + all_s:
        others = [(tv(name, other), other) for other in all_t + all_s if other != name]
        nearest[name] = {
            "nearest_tv": min(others)[0],
            "nearest": min(others)[1],
        }
    all_values = [tv(a, b) for i, a in enumerate(all_t + all_s) for b in (all_t + all_s)[i + 1 :]]
    return {
        "groups": groups,
        "movements": movements,
        "movement_comparisons": movement_comparisons,
        "nearest_g3": nearest,
        "all_g3_pair_tv": _summary(all_values),
        "all_g3_pair_tv_min": min(all_values),
        "all_g3_pair_tv_max": max(all_values),
    }


def key_for_group(kind: str, replicate: int) -> str:
    return f"{kind}-r{replicate}"


def quality_table(
    rows: dict[str, list[dict[str, Any]]],
    default_id: str,
    targets: Sequence[str],
    mode: str,
) -> dict[str, Any]:
    """Compute overall and relative-to-default scores from raw confirmation rows."""

    def stratum_of(row: dict[str, Any]) -> str:
        if mode == "duel":
            return row["seat_model_ids"][1 - int(row["target_seat"])]
        return str(row["players"])

    # Duel seed strings do not include the opponent id, so the opponent (or
    # player count for mixed tables) is part of the pairing key.
    baseline = {(stratum_of(row), row["seed"]): row for row in rows[default_id]}
    by_target: dict[str, Any] = {}
    for target in targets:
        target_rows = rows[target]
        missing = [
            (stratum_of(row), row["seed"])
            for row in target_rows
            if (stratum_of(row), row["seed"]) not in baseline
        ]
        if missing:
            raise ValueError(f"unpaired confirmation seeds for {target}: {missing[:2]}")
        gains = [
            row["target_normalized_score"]
            - baseline[(stratum_of(row), row["seed"])]["target_normalized_score"]
            for row in target_rows
        ]
        by_target[target] = {
            "mean_score": mean(row["target_normalized_score"] for row in target_rows),
            "mean_paired_gain_vs_default": mean(gains),
            "first_rate": mean(bool(row["target_is_first"]) for row in target_rows),
        }
        strata_values: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for row in target_rows:
            stratum = stratum_of(row)
            strata_values[stratum].append(
                (
                    float(row["target_normalized_score"]),
                    float(
                        row["target_normalized_score"]
                        - baseline[(stratum, row["seed"])]["target_normalized_score"]
                    ),
                )
            )
        by_target[target]["by_stratum"] = {
            key: {
                "games": len(vals),
                "mean_score": mean(v[0] for v in vals),
                "mean_paired_gain_vs_default": mean(v[1] for v in vals),
            }
            for key, vals in sorted(strata_values.items())
        }
    return by_target


def flatten_final_pair_summary(analysis: dict[str, Any]) -> dict[str, Any]:
    """Small helper for reports/tests: group summaries plus T-S comparisons."""

    out: dict[str, Any] = {}
    for kind in ("G2", "G3"):
        for r in (0, 1):
            t = analysis["groups"][key_for_group(kind + "T", r)]["summary"]
            s = analysis["groups"][key_for_group(kind + "S", r)]["summary"]
            out[f"{kind}-r{r}"] = {
                "T_mean_tv": t["mean"],
                "S_mean_tv": s["mean"],
                "difference": t["mean"] - s["mean"],
                "T_min_tv": t["min"],
                "S_min_tv": s["min"],
            }
    return out
