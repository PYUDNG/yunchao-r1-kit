"""Validation and evaluation-protocol resolution for the GAE mechanism pilot.

The preregistration is frozen before training.  This module never trains or
promotes a model; it only rejects protocol drift and resolves completed weight
hashes into the existing old paired evaluator format.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
GAE_PROTOCOL = "r1-coevolution-gae-pilot-v1"
BLOCK_IDS = ("s0-a", "s0-b", "s1-a", "s1-b")
ARMS = ("mc", "gae")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_SEEDS = (20263001, 20263002, 20263003, 20263004)
EXPECTED_PARENTS = ("G3S-r0-L0", "G3S-r0-L0", "G3T-r1-L1", "G3T-r1-L1")
EXPECTED_OPPONENTS = (
    ("G3T-r0-L1", "G3T-r1-L2", "G3T-r0-L2"),
    ("G3T-r0-L1", "G3T-r1-L2", "G3T-r0-L2"),
    ("G3T-r0-L2", "G3T-r1-L2", "G3T-r1-L3"),
    ("G3T-r0-L2", "G3T-r1-L2", "G3T-r1-L3"),
)


def load_preregistration(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_preregistration(payload)
    return payload


def validate_preregistration(protocol: Mapping[str, Any]) -> None:
    """Fails closed if the frozen mechanism, pairing, budget or evaluator drifts."""

    if protocol.get("protocol") != GAE_PROTOCOL:
        raise ValueError("不是已冻结的 GAE 机制试点协议")
    gae = protocol.get("gae", {})
    expected_gae = {
        "kind": "terminal_reward_gae",
        "gamma": 1.0,
        "lambda": 0.95,
        "nonterminal_reward": 0.0,
    }
    for field, expected in expected_gae.items():
        if gae.get(field) != expected:
            raise ValueError(f"GAE 设置漂移：{field}")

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
        "arms": ["mc", "gae"],
    }
    for field, expected in expected_training.items():
        if training.get(field) != expected:
            raise ValueError(f"训练配方漂移：{field}")

    blocks = protocol.get("blocks", [])
    if [row.get("id") for row in blocks] != list(BLOCK_IDS):
        raise ValueError("固定四个父代×训练种子块且顺序不可改")
    if len({int(row["seed"]) for row in blocks}) != len(blocks):
        raise ValueError("四个块的训练种子必须互异")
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
        if run["id"] != f"gae-{run['block']}-{run['arm']}":
            raise ValueError(f"训练 run 命名/归属漂移：{run['id']}")
        seen[run["block"]].add(run["arm"])
    if any(arms != set(ARMS) for arms in seen.values()):
        raise ValueError("每块必须有同父同种子的旧法与 GAE 两个 run")

    candidates = protocol.get("candidates", [])
    if len(candidates) != 8 or len({row["id"] for row in candidates}) != 8:
        raise ValueError("固定八个最终候选权重")
    seen_candidates: dict[str, set[str]] = {
        block_id: set() for block_id in BLOCK_IDS
    }
    for candidate in candidates:
        block_id = candidate["block"]
        arm = candidate["arm"]
        if block_id not in seen_candidates or arm not in ARMS:
            raise ValueError("候选指向未知块或臂")
        run = by_run.get(candidate["run"])
        if run is None or run["block"] != block_id or run["arm"] != arm:
            raise ValueError("候选与训练 run 不一致")
        expected_block = blocks[BLOCK_IDS.index(block_id)]
        if candidate["parent"] != expected_block["parent"]:
            raise ValueError("候选父代与配对块不一致")
        if candidate["checkpoint"] != "latest.pt" or int(
            candidate["cumulative_games"]
        ) != 4608:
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
        or totals.get("control_games") != 18432
        or totals.get("gae_games") != 18432
        or totals.get("arm_runs") != {"mc": 4, "gae": 4}
    ):
        raise ValueError("训练总量预登记不一致")

    evaluation = protocol.get("evaluation", {})
    if (
        evaluation.get("baseline_model") != "r1-v5-balanced120"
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
        plan.get("primary_contrast") != "gae_minus_mc"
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
    """Builds the existing paired evaluator input after training has completed."""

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
                "gae_pilot": {"role": "parent_reference"},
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
        candidates.append(
            {
                "id": candidate_id,
                "name": candidate_id,
                "path": str(absolute),
                "sha256": sha256,
                "gae_pilot": {
                    "role": "gae_mechanism_candidate",
                    "block": str(planned["block"]),
                    "arm": str(planned["arm"]),
                    "parent_ref": parent_ref,
                    "run": str(planned["run"]),
                },
            }
        )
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
        "protocol": GAE_PROTOCOL,
        "recorded_date": preregistration["recorded_date"],
        "description": (
            "GAE credit-assignment pilot: read-only development panel after "
            "preregistered training."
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
        "gae_pilot": {
            "blocks": preregistration["blocks"],
            "runs": preregistration["runs"],
            "candidates": candidate_map,
            "gae": preregistration["gae"],
        },
    }
