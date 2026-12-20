"""Read-only analysis of the preregistered R1 generation-trajectory diagnostic.

Every quality difference here is the old through-common-default paired
contrast: each snapshot and its original parent play the shared default on the
same seeds/opponents, and the two paired gains are subtracted.  Nothing in
this module trains, promotes, or edits an archive.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .coevo_qd_archive_v2 import _target_paired_rows

TRACE_PROTOCOL = "r1-coevolution-generation-trace-v1"
DOMAINS = ("duel", "mixed", "pooled")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def describe(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2:
        raise ValueError("至少需要两个样本才能计算区间")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    standard_error = float(sd / math.sqrt(len(array)))
    return {
        "n": int(len(array)),
        "mean": mean,
        "sd": sd,
        "standard_error": standard_error,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
    }


def _delta_rows(
    protocol: dict[str, Any], out_dir: Path, candidate: str, parent: str
) -> dict[str, list[float]]:
    candidate_duel, candidate_mixed = _target_paired_rows(protocol, out_dir, candidate)
    parent_duel, parent_mixed = _target_paired_rows(protocol, out_dir, parent)
    if len(candidate_duel) != len(parent_duel) or len(candidate_mixed) != len(parent_mixed):
        raise ValueError(f"父子配对记录数量不一致：{candidate} vs {parent}")
    for left, right in zip(candidate_duel, parent_duel):
        for field in ("seed", "event", "players", "target_seat", "repeat_index"):
            if left[field] != right[field]:
                raise ValueError(f"两人局父子未按相同环境配对：{candidate} {field}")
    for left, right in zip(candidate_mixed, parent_mixed):
        for field in ("seed", "event", "players", "target_seat", "repeat_index"):
            if left[field] != right[field]:
                raise ValueError(f"混合桌父子未按相同环境配对：{candidate} {field}")
    duel = [
        float(first["paired_gain"] - second["paired_gain"])
        for first, second in zip(candidate_duel, parent_duel)
    ]
    mixed = [
        float(first["paired_gain"] - second["paired_gain"])
        for first, second in zip(candidate_mixed, parent_mixed)
    ]
    return {"duel": duel, "mixed": mixed, "pooled": [*duel, *mixed]}


def _mean_across_arrays(arrays: list[list[float]]) -> list[float]:
    lengths = {len(values) for values in arrays}
    if len(lengths) != 1:
        raise ValueError("待平均的配对差数组长度不一致")
    return [
        float(sum(values[index] for values in arrays) / len(arrays))
        for index in range(len(arrays[0]))
    ]


def _subtract(left: list[float], right: list[float]) -> list[float]:
    if len(left) != len(right):
        raise ValueError("待相减的配对差数组长度不一致")
    return [float(a - b) for a, b in zip(left, right)]


def _metric_summary(
    values: list[float], positive: int, negative: int
) -> dict[str, Any]:
    summary = describe(values)
    if summary["mean"] > 0 and summary["ci95_low"] > 0 and positive >= 3:
        label = "positive"
    elif summary["mean"] < 0 and summary["ci95_high"] < 0 and negative >= 3:
        label = "negative"
    else:
        label = "unstable_or_flat"
    return {
        **summary,
        "positive_runs": positive,
        "negative_runs": negative,
        "four_run_label": label,
    }


def analyze_protocol(protocol: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    if protocol.get("protocol") != TRACE_PROTOCOL:
        raise ValueError("不是预登记的生成轨迹诊断协议")
    trace = protocol["trace"]
    times = [int(value) for value in trace["timepoints"]]
    cutoff = int(trace["cutoff"])
    early = [int(value) for value in trace["early_times"]]
    late = [int(value) for value in trace["late_times"]]
    if cutoff not in times or any(value not in times for value in [*early, *late]):
        raise ValueError("轨迹时间点配置不完整")
    output: dict[str, Any] = {
        "protocol": TRACE_PROTOCOL,
        "status": "development_trajectory_diagnostic_only",
        "contrast": "snapshot gain vs common default minus original-parent gain vs common default",
        "interval": "two-sided nominal 95% normal interval over paired evaluation rows",
        "timepoints": times,
        "early_times": early,
        "cutoff": cutoff,
        "late_times": late,
        "runs": {},
        "across_runs": {},
        "promotion_or_default_change": False,
    }
    all_arrays: dict[str, dict[str, list[list[float]]]] = {
        "early_gain_to_cutoff": {domain: [] for domain in DOMAINS},
        "post_cutoff_change": {domain: [] for domain in DOMAINS},
        "end_vs_parent": {domain: [] for domain in DOMAINS},
        "cutoff_vs_parent": {domain: [] for domain in DOMAINS},
    }
    run_metric_means: dict[str, dict[str, dict[str, float]]] = {
        domain: {metric: {} for metric in all_arrays} for domain in DOMAINS
    }
    for run in trace["runs"]:
        run_id = str(run["id"])
        parent = str(run["parent"])
        snapshots = {int(row["iteration"]): str(row["candidate"]) for row in run["snapshots"]}
        if sorted(snapshots) != sorted(times):
            raise ValueError(f"轨迹快照时间点不完整：{run_id}")
        by_time: dict[int, dict[str, list[float]]] = {}
        for iteration in times:
            by_time[iteration] = _delta_rows(protocol, out_dir, snapshots[iteration], parent)
        run_result: dict[str, Any] = {
            "parent": parent,
            "parent_group": str(run["parent_group"]),
            "training_seed": int(run["seed"]),
            "snapshots": {str(iteration): snapshots[iteration] for iteration in times},
            "by_time": {},
            "contrasts": {},
        }
        for domain in DOMAINS:
            run_result["by_time"][domain] = {
                str(iteration): describe(by_time[iteration][domain]) for iteration in times
            }
        cutoff_values = by_time[cutoff]
        end_values = by_time[times[-1]]
        for domain in DOMAINS:
            early_domain = _mean_across_arrays([by_time[iteration][domain] for iteration in early])
            late_domain = _mean_across_arrays([by_time[iteration][domain] for iteration in late])
            # For each paired evaluation row:
            # early_gain_to_cutoff = Delta_24 - mean(Delta_8, Delta_16).
            # post_cutoff_change = mean(Delta_32, Delta_40, Delta_48) - Delta_24.
            metrics = {
                "early_gain_to_cutoff": _subtract(cutoff_values[domain], early_domain),
                "post_cutoff_change": _subtract(late_domain, cutoff_values[domain]),
                "end_vs_parent": list(end_values[domain]),
                "cutoff_vs_parent": list(cutoff_values[domain]),
            }
            run_result["contrasts"][domain] = {
                name: describe(values) for name, values in metrics.items()
            }
            run_result["contrasts"][domain]["snapshot_curve"] = {
                str(iteration): float(
                    np.mean(by_time[iteration][domain])
                )
                for iteration in times
            }
            for name, values in metrics.items():
                all_arrays[name][domain].append(values)
                run_metric_means[domain][name][run_id] = float(np.mean(values))
        output["runs"][run_id] = run_result
    for domain in DOMAINS:
        result_domain: dict[str, Any] = {}
        for name, per_run in all_arrays.items():
            arrays = per_run[domain]
            values = [value for array in arrays for value in array]
            means = [run_metric_means[domain][name][str(run["id"])] for run in trace["runs"]]
            result_domain[name] = _metric_summary(
                values,
                positive=sum(value > 0 for value in means),
                negative=sum(value < 0 for value in means),
            )
            result_domain[name]["run_means"] = {
                str(run["id"]): run_metric_means[domain][name][str(run["id"])]
                for run in trace["runs"]
            }
        result_domain["mean_curve"] = {
            str(iteration): float(
                np.mean(
                    [
                        output["runs"][str(run["id"])]["by_time"][domain][str(iteration)]["mean"]
                        for run in trace["runs"]
                    ]
                )
            )
            for iteration in times
        }
        # Equal-weight average of the four run-level curves is descriptive.
        output["across_runs"][domain] = result_domain
    pooled = output["across_runs"]["pooled"]
    output["preregistered_read"] = {
        "post_cutoff": pooled["post_cutoff_change"]["four_run_label"],
        "early_to_cutoff": pooled["early_gain_to_cutoff"]["four_run_label"],
        "end_vs_parent": pooled["end_vs_parent"]["four_run_label"],
        "cutoff_vs_parent": pooled["cutoff_vs_parent"]["four_run_label"],
        "rules": (
            "positive: equal-weight mean across four runs has nominal 95% CI fully above zero and >=3 runs positive; "
            "negative: CI fully below zero and >=3 runs negative; else unstable_or_flat. "
            "Conditional on these four trained trajectories over evaluation rows, not a population-of-seeds test."
        ),
    }
    return output


def summarize_training_logs(
    log_dir: Path, run_specs: list[dict[str, Any]], iterations: int = 48
) -> dict[str, Any]:
    blocks = [(1, 8), (9, 16), (17, 24), (25, 32), (33, 40), (41, 48)]
    result: dict[str, Any] = {"iterations": iterations, "runs": {}}
    for run in run_specs:
        name = str(run.get("name", run.get("id")))
        rows = [
            json.loads(line)
            for line in (log_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != iterations:
            raise ValueError(f"训练日志轮数不完整：{name}")
        if [int(row["local_iteration"]) for row in rows] != list(range(1, iterations + 1)):
            raise ValueError(f"训练日志轮次不连续：{name}")
        if any(int(row["rollout"]["games"]) != 48 for row in rows):
            raise ValueError(f"训练日志每轮对局数不恒定：{name}")
        phases: dict[str, Any] = {}
        for start, end in blocks:
            block_rows = rows[start - 1 : end]
            phases[f"{start}-{end}"] = {
                "approx_kl_mean": float(np.mean([row["update"]["approx_kl"] for row in block_rows])),
                "clip_fraction_mean": float(np.mean([row["update"]["clip_fraction"] for row in block_rows])),
                "entropy_mean": float(np.mean([row["update"]["entropy"] for row in block_rows])),
                "mean_return_mean": float(np.mean([row["rollout"]["mean_return"] for row in block_rows])),
            }
        entropy = [float(row["update"]["entropy"]) for row in rows]
        result["runs"][name] = {
            "games": int(sum(int(row["rollout"]["games"]) for row in rows)),
            "samples": int(sum(int(row["rollout"]["samples"]) for row in rows)),
            "rows": len(rows),
            "entropy_first": entropy[0],
            "entropy_at_24": entropy[23],
            "entropy_last": entropy[-1],
            "elapsed_seconds_sum": float(sum(float(row["elapsed_seconds"]) for row in rows)),
            "phases": phases,
            "note": "训练回报随每轮对手/人数/事件变化且只来自训练混合；它不是相对父代的质量差。",
        }
    return result
