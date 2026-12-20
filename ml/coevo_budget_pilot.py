"""Protocol validation and resolution for the generator-budget pilot.

The preregistration is frozen before training.  Evaluation model hashes are
resolved only after the planned runs finish; this module does not train or
promote a model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
BUDGET_PROTOCOL = "r1-coevolution-budget-pilot-v1"
BLOCK_IDS = ("s0-a", "s0-b", "s1-a", "s1-b")
ARMS = ("baseline24", "wide24", "long96")
EXPECTED_CUMULATIVE_GAMES = {"baseline24": 1152, "wide24": 4608, "long96": 4608}
EXPECTED_STEP_GRID = {
    "baseline24": (24, 48),
    "wide24": (24, 192),
    "long96": (96, 48),
}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def load_preregistration(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_preregistration(payload)
    return payload


def validate_preregistration(protocol: Mapping[str, Any]) -> None:
    """Fails closed if counts, pairings, doses or stop boundaries drift."""

    if protocol.get("protocol") != BUDGET_PROTOCOL:
        raise ValueError("不是已预登记的生成器预算对照协议")
    blocks = protocol.get("blocks", [])
    runs = protocol.get("runs", [])
    candidates = protocol.get("candidates", [])
    if [row.get("id") for row in blocks] != list(BLOCK_IDS):
        raise ValueError("固定四个父代×训练种子块且顺序不可改")
    if len({int(row["seed"]) for row in blocks}) != len(blocks):
        raise ValueError("四个块的训练种子必须互异")
    by_block = {row["id"]: row for row in blocks}
    for block in blocks:
        parent = str(block["parent"])
        opponents = list(block["opponents"])
        if len(opponents) != 3 or len(set(opponents)) != 3:
            raise ValueError("每块必须固定三只不同的冻结对手")
        if parent in opponents:
            raise ValueError("父代不能混入冻结对手")
        if int(block["slot"]) not in (0, 1) or block["replicate"] not in ("a", "b"):
            raise ValueError("父代槽位或训练重复标记错误")
    if len(runs) != 8 or len({row["id"] for row in runs}) != 8:
        raise ValueError("固定八个训练 run")
    by_run = {row["id"]: row for row in runs}
    run_kinds: dict[str, set[str]] = {block_id: set() for block_id in BLOCK_IDS}
    for run in runs:
        block_id = str(run["block"])
        if block_id not in by_block:
            raise ValueError(f"训练 run 指向未知块：{block_id}")
        if run["kind"] not in ("long", "wide"):
            raise ValueError(f"未知训练臂：{run['kind']}")
        run_kinds[block_id].add(str(run["kind"]))
        expected = (96, 48, 4608, [24, 96]) if run["kind"] == "long" else (24, 192, 4608, [])
        actual = (
            int(run["iterations"]),
            int(run["games_per_iteration"]),
            int(run["games_per_run"]),
            list(run["save_snapshots"]),
        )
        if actual != expected:
            raise ValueError(f"训练剂量/快照漂移：{run['id']} {actual} != {expected}")
        if int(run["iterations"]) * int(run["games_per_iteration"]) != int(run["games_per_run"]):
            raise ValueError(f"训练局数乘积不一致：{run['id']}")
    for block_id, kinds in run_kinds.items():
        if kinds != {"long", "wide"}:
            raise ValueError(f"块 {block_id} 必须同时含 long 与 wide 两个 run")

    if len(candidates) != 12 or len({row["id"] for row in candidates}) != 12:
        raise ValueError("固定十二个候选快照")
    seen_arms: dict[str, set[str]] = {block_id: set() for block_id in BLOCK_IDS}
    for candidate in candidates:
        block_id = str(candidate["block"])
        arm = str(candidate["arm"])
        if block_id not in by_block or arm not in ARMS:
            raise ValueError(f"候选块或臂错误：{candidate['id']}")
        seen_arms[block_id].add(arm)
        run = by_run.get(str(candidate["run"]))
        if run is None or run["block"] != block_id:
            raise ValueError(f"候选指向错误训练 run：{candidate['id']}")
        if candidate["parent"] != by_block[block_id]["parent"]:
            raise ValueError(f"候选父代与块不一致：{candidate['id']}")
        if int(candidate["cumulative_games"]) != EXPECTED_CUMULATIVE_GAMES[arm]:
            raise ValueError(f"候选累计训练局数错误：{candidate['id']}")
        if (
            int(candidate["iterations"]),
            int(candidate["games_per_iteration"]),
        ) != EXPECTED_STEP_GRID[arm]:
            raise ValueError(f"候选更新剂量错误：{candidate['id']}")
        expected_run_kind = "wide" if arm == "wide24" else "long"
        if run["kind"] != expected_run_kind:
            raise ValueError(f"候选与训练 run 类型不一致：{candidate['id']}")
        expected_checkpoint = (
            "snapshots/iteration-000024.pt"
            if arm == "baseline24"
            else "latest.pt"
        )
        if candidate["checkpoint"] != expected_checkpoint:
            raise ValueError(f"候选检查点规则错误：{candidate['id']}")
    for block_id, arms in seen_arms.items():
        if arms != set(ARMS):
            raise ValueError(f"块 {block_id} 必须恰有三个固定臂")

    training = protocol.get("training", {})
    expected_training = {
        "feature_version": 5,
        "input_dim": 2365,
        "hidden_dim": 256,
        "restore_parent_adam": True,
        "learning_rate": 0.0001,
        "epochs": 3,
        "minibatch": 256,
        "temperature": 1.0,
        "selfplay_fraction": 0.4,
    }
    for field, expected in expected_training.items():
        if training.get(field) != expected:
            raise ValueError(f"固定训练配方漂移：{field}")
    totals = protocol.get("training_totals", {})
    if (
        int(totals.get("runs", -1)) != 8
        or int(totals.get("candidates", -1)) != 12
        or int(totals.get("total_training_games", -1)) != 36864
    ):
        raise ValueError("训练总量预登记不一致")
    weights = protocol.get("weights", {})
    baseline_name = protocol.get("evaluation", {}).get("baseline_model")
    references = protocol.get("evaluation", {}).get("reference_models", [])
    opponents = protocol.get("evaluation", {}).get("opponent_models", [])
    if not baseline_name or len(references) != 2 or len(opponents) != 6:
        raise ValueError("评估参照/对手数量预登记错误")
    for name in [baseline_name, *references, *opponents]:
        entry = weights.get(name)
        if not entry or len(entry.get("local_path", "")) == 0:
            raise ValueError(f"缺少冻结权重：{name}")
        if not SHA256_PATTERN.fullmatch(str(entry.get("sha256", ""))):
            raise ValueError(f"权重 SHA-256 格式错误：{name}")
    evaluation = protocol["evaluation"]
    if (
        int(evaluation["targets"]) != 15
        or int(evaluation["tasks"]) != 180
        or int(evaluation["total_games"]) != 64800
        or int(evaluation["games_per_target"]) != 4320
    ):
        raise ValueError("评估总量预登记不一致")
    analysis = protocol.get("analysis_plan", {})
    expected_contrasts = {
        "wide24_minus_base24",
        "long96_minus_base24",
        "wide24_minus_long96",
    }
    if set(analysis.get("contrasts", {})) != expected_contrasts:
        raise ValueError("主对比冻结不全")


def _weight_entry(
    protocol: Mapping[str, Any], model_name: str, root: Path
) -> dict[str, str]:
    row = protocol["weights"][model_name]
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
    """Resolves post-training hashes into the evaluator's frozen protocol."""

    validate_preregistration(preregistration)
    root_path = Path(root).resolve()
    planned_ids = {str(row["id"]) for row in preregistration["candidates"]}
    if set(trained_models) != planned_ids:
        raise ValueError("训练后权重清单必须恰覆盖十二个预登记候选")
    baseline_name = str(preregistration["evaluation"]["baseline_model"])
    baseline_weight = _weight_entry(preregistration, baseline_name, root_path)
    baseline = {
        "id": "default",
        "name": baseline_name,
        **baseline_weight,
    }

    reference_entries: list[dict[str, Any]] = []
    reference_ids: dict[str, str] = {}
    for model_name in preregistration["evaluation"]["reference_models"]:
        candidate_id = f"ref-{model_name}"
        reference_ids[str(model_name)] = candidate_id
        reference_entries.append(
            {
                "id": candidate_id,
                "name": str(model_name),
                **_weight_entry(preregistration, str(model_name), root_path),
                "budget_pilot": {"role": "parent_reference"},
            }
        )

    candidate_entries: list[dict[str, Any]] = []
    candidate_map: list[dict[str, Any]] = []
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
        candidate_entries.append(
            {
                "id": candidate_id,
                "name": candidate_id,
                "path": str(absolute),
                "sha256": sha256,
                "budget_pilot": {
                    "role": "budget_candidate",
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

    opponents = []
    for model_name in preregistration["evaluation"]["opponent_models"]:
        opponents.append(
            {
                "id": str(model_name),
                "name": str(model_name),
                **_weight_entry(preregistration, str(model_name), root_path),
            }
        )
    events = list(preregistration["evaluation"]["events"])
    return {
        "protocol": BUDGET_PROTOCOL,
        "recorded_date": preregistration["recorded_date"],
        "description": "Generator-budget pilot: read-only development panel after preregistered training.",
        "baseline": baseline,
        "candidates": [*reference_entries, *candidate_entries],
        "opponents": opponents,
        "duel": {
            "players": int(preregistration["evaluation"]["duel"]["players"]),
            "events": events,
            "games_per_event": int(preregistration["evaluation"]["duel"]["games_per_event"]),
            "seed_prefix": preregistration["evaluation"]["duel"]["seed_prefix"],
        },
        "mixed": {
            "players": list(preregistration["evaluation"]["mixed"]["players"]),
            "events": events,
            "games_per_cell": int(preregistration["evaluation"]["mixed"]["games_per_cell"]),
            "seed_prefix": preregistration["evaluation"]["mixed"]["seed_prefix"],
        },
        "analysis_plan": preregistration["analysis_plan"],
        "budget_pilot": {
            "blocks": preregistration["blocks"],
            "runs": preregistration["runs"],
            "candidates": candidate_map,
        },
    }
