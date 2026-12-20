"""Pre-registered causal contrast analysis for the P2-A confirmation run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .coevo_p2a import load_protocol, paired_blocks
from .coevo_stress import load_protocol as load_confirmation_protocol
from .coevo_stress import summarize_protocol

# Two-sided 95% Student-t critical value for df=7, fixed before any result.
T_CRITICAL_95_DF7 = 2.3646242510102993


def _mean_effect(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) != 8:
        raise ValueError("P2-A因果分析应恰有8个配对块")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    se = sd / np.sqrt(len(array))
    half = T_CRITICAL_95_DF7 * se
    return {
        "n_blocks": len(array),
        "mean": mean,
        "sd_across_blocks": sd,
        "se": float(se),
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "blocks_positive": int(np.sum(array > 0)),
        "values": [float(value) for value in array],
    }


def _comparison_rows(candidate: dict[str, Any], mode: str) -> dict[str, float]:
    block = candidate[mode]
    if mode == "duel":
        return {
            str(row["opponent_id"]): float(row["candidate_mean_normalized_score"])
            for row in block["by_opponent"]
        }
    return {
        str(row["players"]): float(row["candidate_mean_normalized_score"])
        for row in block["by_players"]
    }


def analyze_confirmation(
    protocol: dict[str, Any], summary: dict[str, Any]
) -> dict[str, Any]:
    """Computes the pre-registered T_G3 minus S_G3 method contrasts."""
    if "comparisons" not in summary:
        raise ValueError("需要先完成确认评测的汇总")
    comparisons = summary["comparisons"]
    blocks = paired_blocks(protocol)
    block_rows: list[dict[str, Any]] = []
    for block in blocks:
        treatment = comparisons[f"T-{block['id']}"]
        static = comparisons[f"S-{block['id']}"]
        row: dict[str, Any] = {
            "block_id": block["id"],
            "replicate": int(block["replicate"]),
            "lineage": int(block["lineage"]),
            "treatment": f"T-{block['id']}",
            "static": f"S-{block['id']}",
        }
        for mode in ("duel", "mixed"):
            t_score = float(treatment[mode]["overall"]["candidate_mean_normalized_score"])
            s_score = float(static[mode]["overall"]["candidate_mean_normalized_score"])
            row[f"{mode}_treatment_mean_score"] = t_score
            row[f"{mode}_static_mean_score"] = s_score
            row[f"{mode}_difference"] = t_score - s_score
        block_rows.append(row)

    result: dict[str, Any] = {
        "protocol": protocol["protocol"],
        "confirmation_id": protocol["confirmation"]["id"],
        "analysis_unit": "8 paired (replicate, lineage) blocks; treatment G3 minus same-lineage static-control G3",
        "effect_definition": "difference of mean normalized rank score on identical environment seeds, opponents and player-count strata",
        "t_critical_95_df7": T_CRITICAL_95_DF7,
        "blocks": block_rows,
    }
    domain_details: dict[str, Any] = {}
    for mode in ("duel", "mixed"):
        deltas = [row[f"{mode}_difference"] for row in block_rows]
        effect = _mean_effect(deltas)
        replicate_means = {
            str(replicate): float(
                np.mean(
                    [
                        row[f"{mode}_difference"]
                        for row in block_rows
                        if row["replicate"] == replicate
                    ]
                )
            )
            for replicate in (0, 1)
        }
        key_field = "opponent_id" if mode == "duel" else "players"
        labels = (
            [row["opponent_id"] for row in comparisons["T-r0-L0"][mode]["by_opponent"]]
            if mode == "duel"
            else [row["players"] for row in comparisons["T-r0-L0"][mode]["by_players"]]
        )
        stratified: list[dict[str, Any]] = []
        for label in labels:
            values = []
            for block in blocks:
                treatment = comparisons[f"T-{block['id']}"]
                static = comparisons[f"S-{block['id']}"]
                trow = _comparison_rows(treatment, mode)
                srow = _comparison_rows(static, mode)
                values.append(trow[str(label)] - srow[str(label)])
            stratified.append(
                {
                    key_field: label,
                    "mean_treatment_minus_static": float(np.mean(values)),
                    "blocks_positive": int(np.sum(np.asarray(values) > 0)),
                    "values": values,
                }
            )
        domain_details[mode] = {
            "effect": effect,
            "replicate_means": replicate_means,
            "positive_strata": int(sum(row["mean_treatment_minus_static"] > 0 for row in stratified)),
            "strata_count": len(stratified),
            "by_stratum": stratified,
        }
        result[mode] = domain_details[mode]

    duel = result["duel"]
    mixed = result["mixed"]
    both_ci_positive = bool(
        duel["effect"]["ci95_low"] > 0 and mixed["effect"]["ci95_low"] > 0
    )
    both_replicates_positive = bool(all(
        duel["replicate_means"][replicate] > 0
        and mixed["replicate_means"][replicate] > 0
        for replicate in ("0", "1")
    ))
    majority_opponents = duel["positive_strata"] >= 4
    majority_players = mixed["positive_strata"] >= 4
    if (
        duel["effect"]["mean"] > 0
        and mixed["effect"]["mean"] > 0
        and both_ci_positive
        and both_replicates_positive
        and majority_opponents
        and majority_players
    ):
        classification = "causal_broad_positive"
    elif (
        duel["effect"]["ci95_low"] > 0
        or mixed["effect"]["ci95_low"] > 0
        or (duel["effect"]["mean"] > 0 and mixed["effect"]["mean"] > 0)
    ):
        classification = "causal_partial_positive"
    else:
        classification = "no_positive_signal"
    result["criteria"] = {
        "both_domains_ci95_low_gt_zero": both_ci_positive,
        "both_domains_positive_in_both_replicates": both_replicates_positive,
        "at_least_4_of_6_opponents_positive": majority_opponents,
        "at_least_4_of_6_player_counts_positive": majority_players,
    }
    result["classification"] = classification
    result["scope"] = (
        "预登记的探索性因果筛选；仅这一个处理-对照对比，未挑模型或种子。"
        "统计区间只针对本次8个配对块为描述性摘要；不是晋级、默认切换或人类泛化证明。"
    )
    return result


def analyze_from_results(
    protocol_path: str | Any,
    confirmation_manifest_path: str | Any,
    results_dir: str | Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recomputes the ordinary stress summary, then the causal contrast."""
    protocol = load_protocol(protocol_path)
    confirmation = load_confirmation_protocol(confirmation_manifest_path)
    summary = summarize_protocol(confirmation, Path(results_dir))
    return summary, analyze_confirmation(protocol, summary)
