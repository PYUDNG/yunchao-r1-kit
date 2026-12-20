"""Preregistration, matched evaluation and analysis for the action-scoring pilot."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .coevo_generation_trace import _delta_rows

ROOT = Path(__file__).resolve().parents[1]
ACTION_PROTOCOL = "r1-action-scoring-pilot-v1"
BLOCK_IDS = ("s0-a", "s0-b", "s1-a", "s1-b")
ARMS = ("mlp", "capacity")
DOMAINS = ("pooled", "duel", "mixed")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_SEEDS = (20264001, 20264002, 20264003, 20264004)
EXPECTED_PARENTS = ("G3S-r0-L0", "G3S-r0-L0", "G3T-r1-L1", "G3T-r1-L1")
EXPECTED_OPPONENTS = (
    ("G3T-r0-L1", "G3T-r1-L2", "G3T-r0-L2"),
    ("G3T-r0-L1", "G3T-r1-L2", "G3T-r0-L2"),
    ("G3T-r0-L2", "G3T-r1-L2", "G3T-r1-L3"),
    ("G3T-r0-L2", "G3T-r1-L2", "G3T-r1-L3"),
)
EXPECTED_VARIANTS = {
    "mlp": {
        "action_scoring": "interaction_mlp",
        "interaction_hidden": 128,
        "capacity_rank": 26,
        "added_parameter_tensors": 4,
        "added_parameters": 8449,
        "total_parameters": 690754,
    },
    "capacity": {
        "action_scoring": "rank_control",
        "interaction_hidden": 128,
        "capacity_rank": 26,
        "added_parameter_tensors": 5,
        "added_parameters": 8424,
        "total_parameters": 690729,
    },
}


def load_preregistration(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_preregistration(payload)
    return payload


def validate_preregistration(protocol: Mapping[str, Any]) -> None:
    """Rejects drift from the frozen action-scoring mechanism pilot."""

    if protocol.get("protocol") != ACTION_PROTOCOL:
        raise ValueError("不是冻结的动作打分试点协议")
    training = protocol.get("training", {})
    expected_training = {
        "feature_version": 5,
        "input_dim": 2365,
        "hidden_dim": 256,
        "separate_value_encoder": False,
        "restore_parent_adam": True,
        "learning_rate": 0.0001,
        "epochs": 3,
        "minibatch": 256,
        "temperature": 1.0,
        "selfplay_fraction": 0.4,
        "clip_ratio": 0.2,
        "value_coef": 0.5,
        "entropy_coef": 0.01,
        "max_grad_norm": 0.5,
        "iterations": 96,
        "games_per_iteration": 48,
        "games_per_run": 4608,
        "arms": list(ARMS),
    }
    for field, expected in expected_training.items():
        if training.get(field) != expected:
            raise ValueError(f"训练配方漂移：{field}")
    if list(training.get("players", [])) != list(range(2, 9)):
        raise ValueError("玩家人数必须为2至8")
    if len(training.get("events", [])) != 9:
        raise ValueError("必须覆盖九类事件")

    variants = protocol.get("variants", {})
    if set(variants) != set(ARMS):
        raise ValueError("动作打分试点必须恰有两个预登记变体")
    for arm, expected in EXPECTED_VARIANTS.items():
        for field, value in expected.items():
            if variants[arm].get(field) != value:
                raise ValueError(f"变体 {arm} 的字段漂移：{field}")
    if (
        variants["mlp"]["added_parameters"] - variants["capacity"]["added_parameters"]
        != 25
    ):
        raise ValueError("两变体参数量应只差25（<0.004%）")

    blocks = protocol.get("blocks", [])
    if [row.get("id") for row in blocks] != list(BLOCK_IDS):
        raise ValueError("固定四个父代×训练种子块且顺序不可改")
    for index, block in enumerate(blocks):
        if int(block["seed"]) != EXPECTED_SEEDS[index]:
            raise ValueError("训练种子漂移")
        if str(block["parent"]) != EXPECTED_PARENTS[index]:
            raise ValueError("父代配对漂移")
        if tuple(block["opponents"]) != EXPECTED_OPPONENTS[index]:
            raise ValueError("冻结对手配对漂移")

    runs = protocol.get("runs", [])
    if len(runs) != 8 or len({row["id"] for row in runs}) != 8:
        raise ValueError("固定八个训练 run")
    by_run = {row["id"]: row for row in runs}
    seen: dict[str, set[str]] = {block_id: set() for block_id in BLOCK_IDS}
    for run in runs:
        if run["block"] not in seen or run["arm"] not in ARMS:
            raise ValueError("训练 run 指向未知块或臂")
        if (
            int(run["iterations"]),
            int(run["games_per_iteration"]),
            int(run["games_per_run"]),
        ) != (96, 48, 4608):
            raise ValueError(f"训练 run 剂量漂移：{run['id']}")
        if run["id"] != f"ascore-{run['block']}-{run['arm']}":
            raise ValueError(f"训练 run 命名漂移：{run['id']}")
        seen[run["block"]].add(run["arm"])
    if any(arms != set(ARMS) for arms in seen.values()):
        raise ValueError("每块必须有同父同种子的MLP与容量对照两个run")

    candidates = protocol.get("candidates", [])
    if len(candidates) != 8 or len({row["id"] for row in candidates}) != 8:
        raise ValueError("固定八个最终候选权重")
    seen_candidates: dict[str, set[str]] = {block_id: set() for block_id in BLOCK_IDS}
    for candidate in candidates:
        block_id = candidate["block"]
        arm = candidate["arm"]
        run = by_run.get(candidate["run"])
        if run is None or run["block"] != block_id or run["arm"] != arm:
            raise ValueError("候选与训练 run 不一致")
        if candidate["parent"] != EXPECTED_PARENTS[BLOCK_IDS.index(block_id)]:
            raise ValueError("候选父代与配对块不一致")
        if candidate["checkpoint"] != "latest.pt" or int(candidate["cumulative_games"]) != 4608:
            raise ValueError("候选只接受固定预算的最终权重")
        seen_candidates[block_id].add(arm)
    if any(arms != set(ARMS) for arms in seen_candidates.values()):
        raise ValueError("每块必须恰有两个最终候选")

    totals = protocol.get("training_totals", {})
    if (
        totals.get("runs") != 8
        or totals.get("blocks") != 4
        or totals.get("candidates") != 8
        or totals.get("total_training_games") != 36864
        or totals.get("capacity_games") != 18432
        or totals.get("mlp_games") != 18432
        or totals.get("arm_runs") != {"mlp": 4, "capacity": 4}
    ):
        raise ValueError("训练总量预登记不一致")

    evaluation = protocol.get("evaluation", {})
    if (
        evaluation.get("protocol_kind") != ACTION_PROTOCOL
        or evaluation.get("baseline_model") != "r1-v5-balanced120"
        or evaluation.get("reference_models") != ["G3S-r0-L0", "G3T-r1-L1"]
        or len(evaluation.get("opponent_models", [])) != 6
        or evaluation.get("targets") != 11
        or evaluation.get("tasks") != 132
        or evaluation.get("games_per_target") != 4320
        or evaluation.get("total_games") != 47520
    ):
        raise ValueError("开发评估面板预登记不一致")

    weights = protocol.get("weights", {})
    required_weights = {
        "r1-v5-balanced120",
        "G3S-r0-L0",
        "G3T-r1-L1",
        *evaluation.get("opponent_models", []),
    }
    for name in required_weights:
        entry = weights.get(name)
        if not entry or not entry.get("local_path"):
            raise ValueError(f"缺少冻结权重：{name}")
        if not SHA256_PATTERN.fullmatch(str(entry.get("sha256", ""))):
            raise ValueError(f"权重 SHA-256 格式错误：{name}")

    plan = protocol.get("analysis_plan", {})
    if (
        plan.get("primary_contrast") != "mlp_minus_capacity"
        or plan.get("blocks") != list(BLOCK_IDS)
        or plan.get("domains") != ["pooled", "duel", "mixed"]
        or "replicated_positive_signal" not in str(plan.get("promising_read", ""))
        or "47,520" not in str(plan.get("stop_rule", ""))
    ):
        raise ValueError("主对比/判读/停止规则预登记不一致")


def _weight_entry(
    protocol: Mapping[str, Any], name: str, root: Path
) -> dict[str, str]:
    row = protocol["weights"][name]
    return {
        "path": str((root / row["local_path"]).resolve()),
        "sha256": str(row["sha256"]),
    }


def build_evaluation_protocol(
    preregistration: Mapping[str, Any],
    trained_models: Mapping[str, Mapping[str, str]],
    *,
    root: Path | str = ROOT,
) -> dict[str, Any]:
    """Builds the generic paired evaluator input after training is complete."""

    validate_preregistration(preregistration)
    root_path = Path(root).resolve()
    planned_ids = {str(row["id"]) for row in preregistration["candidates"]}
    if set(trained_models) != planned_ids:
        raise ValueError("训练后权重清单必须恰覆盖八个预登记候选")
    evaluation = preregistration["evaluation"]
    baseline_name = str(evaluation["baseline_model"])
    baseline = {
        "id": "default",
        "name": baseline_name,
        **_weight_entry(preregistration, baseline_name, root_path),
    }
    references = []
    reference_ids: dict[str, str] = {}
    for name in evaluation["reference_models"]:
        candidate_id = f"ref-{name}"
        reference_ids[str(name)] = candidate_id
        references.append(
            {
                "id": candidate_id,
                "name": str(name),
                **_weight_entry(preregistration, str(name), root_path),
                "action_scoring_pilot": {"role": "parent_reference"},
            }
        )
    candidates = []
    candidate_map = []
    for planned in preregistration["candidates"]:
        candidate_id = str(planned["id"])
        resolved = trained_models[candidate_id]
        sha256 = str(resolved.get("sha256", ""))
        if not SHA256_PATTERN.fullmatch(sha256):
            raise ValueError(f"训练后权重 SHA-256 格式错误：{candidate_id}")
        path = resolved.get("path", resolved.get("local_path"))
        if not path:
            raise ValueError(f"训练后权重缺少路径：{candidate_id}")
        absolute = (root_path / str(path)).resolve()
        parent_ref = reference_ids[str(planned["parent"])]
        candidate_entry = {
            "id": candidate_id,
            "name": candidate_id,
            "path": str(absolute),
            "sha256": sha256,
            "action_scoring_pilot": {
                "role": "action_scoring_candidate",
                "block": str(planned["block"]),
                "arm": str(planned["arm"]),
                "parent_ref": parent_ref,
                "run": str(planned["run"]),
            },
        }
        candidates.append(candidate_entry)
        candidate_map.append(
            {
                "id": candidate_id,
                "block": str(planned["block"]),
                "arm": str(planned["arm"]),
                "parent_ref": parent_ref,
            }
        )
    opponents = [
        {
            "id": str(name),
            "name": str(name),
            **_weight_entry(preregistration, str(name), root_path),
        }
        for name in evaluation["opponent_models"]
    ]
    events = list(evaluation["events"])
    return {
        "protocol": ACTION_PROTOCOL,
        "recorded_date": preregistration["recorded_date"],
        "description": (
            "Action-scoring mechanism pilot: read-only development panel "
            "after preregistered training."
        ),
        "baseline": baseline,
        "candidates": [*references, *candidates],
        "opponents": opponents,
        "duel": {
            "players": int(evaluation["duel"]["players"]),
            "events": events,
            "games_per_event": int(evaluation["duel"]["games_per_event"]),
            "seed_prefix": evaluation["duel"]["seed_prefix"],
        },
        "mixed": {
            "players": list(evaluation["mixed"]["players"]),
            "events": events,
            "games_per_cell": int(evaluation["mixed"]["games_per_cell"]),
            "seed_prefix": evaluation["mixed"]["seed_prefix"],
        },
        "analysis_plan": preregistration["analysis_plan"],
        "action_scoring_pilot": {
            "blocks": preregistration["blocks"],
            "runs": preregistration["runs"],
            "candidates": candidate_map,
            "variants": preregistration["variants"],
        },
    }


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("统计量需要至少两条有限记录")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    standard_error = sd / math.sqrt(len(array))
    return {
        "n": int(len(array)),
        "mean": mean,
        "sd": sd,
        "standard_error": standard_error,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
    }


def analyze_action_scoring_protocol(
    protocol: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    """Reads paired evaluation rows and computes the preregistered contrast."""

    if protocol.get("protocol") != ACTION_PROTOCOL:
        raise ValueError("不是动作打分试点的冻结评估协议")
    metadata = protocol["action_scoring_pilot"]["candidates"]
    by_block_arm: dict[tuple[str, str], dict[str, Any]] = {}
    for row in metadata:
        key = (str(row["block"]), str(row["arm"]))
        if key in by_block_arm:
            raise ValueError(f"块/臂重复：{key}")
        by_block_arm[key] = row
    if set(by_block_arm) != {(block, arm) for block in BLOCK_IDS for arm in ARMS}:
        raise ValueError("块/臂与预登记不一致")

    relative_to_parent: dict[str, dict[str, dict[str, list[float]]]] = {}
    block_rows: dict[str, dict[str, Any]] = {block: {} for block in BLOCK_IDS}
    for block in BLOCK_IDS:
        for arm in ARMS:
            row = by_block_arm[(block, arm)]
            rows = _delta_rows(protocol, out_dir, str(row["id"]), str(row["parent_ref"]))
            lengths = {domain: len(rows[domain]) for domain in DOMAINS}
            if lengths["duel"] + lengths["mixed"] != lengths["pooled"]:
                raise ValueError("配对行域长度不相加")
            relative_to_parent.setdefault(block, {})[arm] = rows
            block_rows[block][arm] = {
                "candidate": str(row["id"]),
                "parent_ref": str(row["parent_ref"]),
                "vs_parent": {domain: _stats(rows[domain]) for domain in DOMAINS},
            }

    block_stat: dict[str, Any] = {}
    domain_values: dict[str, list[float]] = {domain: [] for domain in DOMAINS}
    for block in BLOCK_IDS:
        values = {
            domain: [
                float(a - b)
                for a, b in zip(
                    relative_to_parent[block]["mlp"][domain],
                    relative_to_parent[block]["capacity"][domain],
                )
            ]
            for domain in DOMAINS
        }
        block_stat[block] = {domain: _stats(values[domain]) for domain in DOMAINS}
        for domain in DOMAINS:
            domain_values[domain].extend(values[domain])
    domain_stats = {domain: _stats(domain_values[domain]) for domain in DOMAINS}
    positive_blocks = sum(block_stat[block]["pooled"]["mean"] > 0.0 for block in BLOCK_IDS)
    promising = bool(
        domain_stats["pooled"]["mean"] > 0.0
        and domain_stats["duel"]["mean"] > 0.0
        and domain_stats["mixed"]["mean"] > 0.0
        and domain_stats["pooled"]["ci95_low"] > 0.0
        and positive_blocks >= 3
    )
    contrast = {
        "left_arm": "mlp",
        "right_arm": "capacity",
        "direction": "left minus right",
        "domains": domain_stats,
        "positive_blocks": int(positive_blocks),
        "blocks": block_stat,
        "classification": "replicated_positive_signal" if promising else "not_confirmed",
    }
    arms_vs_parent = {}
    for arm in ARMS:
        arms_vs_parent[arm] = {}
        for domain in DOMAINS:
            pooled = [
                value
                for block in BLOCK_IDS
                for value in relative_to_parent[block][arm][domain]
            ]
            arms_vs_parent[arm][domain] = _stats(pooled)
        arms_vs_parent[arm]["positive_blocks"] = sum(
            block_rows[block][arm]["vs_parent"]["pooled"]["mean"] > 0.0
            for block in BLOCK_IDS
        )
    return {
        "protocol": ACTION_PROTOCOL,
        "analysis": "old through-common-default paired ruler; development only",
        "blocks": list(BLOCK_IDS),
        "per_block": block_rows,
        "contrasts": {"mlp_minus_capacity": contrast},
        "arms_vs_parent_pooled": arms_vs_parent,
        "promotion_or_default_change": False,
        "generator_restored": False,
        "note": (
            "Nominally 95% row-level intervals are preregistered development "
            "descriptors, not independent confirmation. A positive structural "
            "signal requires a separately preregistered confirmation of the mlp "
            "candidate itself against its strong parent before any generator "
            "restoration claim or promotion."
        ),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.protocol.read_text(encoding="utf-8"))
    result = analyze_action_scoring_protocol(payload, args.out_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.out)
    row = result["contrasts"]["mlp_minus_capacity"]
    print(json.dumps({
        "classification": row["classification"],
        "domains": {name: row["domains"][name]["mean"] for name in DOMAINS},
        "positive_blocks": row["positive_blocks"],
    }, ensure_ascii=False))
