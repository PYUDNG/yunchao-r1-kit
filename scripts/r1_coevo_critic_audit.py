#!/usr/bin/env python3
"""Local audit and aggregation for the ADR-101 critic calibration data.

This script is read-only with respect to the recorded evidence and checkpoints.
It verifies the downloaded targets, summary/calibration hashes, sampling
composition, zero-sum self-play returns and the same-schedule pairing of each
mc/gae block, then writes two derived JSON files next to the diagnostic data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_critic_analysis import (  # noqa: E402
    bootstrap_paired_block_differences,
    paired_block_differences,
    summarize_block_differences,
    summarize_by_role,
)
from ml.coevo_signal_audit import player_game_groups  # noqa: E402
from ml.generator_calibration import critic_calibration_report  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402


EXPECTED_ARRAY_FIELDS = frozenset(
    {
        "game_id",
        "batch",
        "task_index",
        "players",
        "event",
        "controller",
        "phase",
        "round",
        "alive",
        "decision_index",
        "seat_decisions",
        "opponent_index",
        "steps",
        "value",
        "raw_prediction",
        "return",
        "normalized_value",
        "normalized_return",
        "advantage",
        "normalized_advantage",
        "ppo_advantage",
    }
)
FLOAT_FIELDS = (
    "value",
    "raw_prediction",
    "return",
    "normalized_value",
    "normalized_return",
    "advantage",
    "normalized_advantage",
    "ppo_advantage",
)
SCHEDULE_FIELDS = ("batch", "task_index", "players", "event", "controller")


class AuditError(ValueError):
    """Raised when one of the frozen-record invariants does not hold."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _max_numeric_difference(left: Any, right: Any, path: str = "") -> float:
    if isinstance(left, dict) and isinstance(right, dict):
        _check(
            set(left) == set(right),
            f"{path or '/'} 的字段集合不一致：{sorted(set(left) ^ set(right))}",
        )
        return max(
            [0.0]
            + [
                _max_numeric_difference(left[key], right[key], f"{path}/{key}")
                for key in left
            ]
        )
    if isinstance(left, list) and isinstance(right, list):
        _check(len(left) == len(right), f"{path or '/'} 的数组长度不一致")
        return max(
            [0.0]
            + [
                _max_numeric_difference(a, b, f"{path}/{index}")
                for index, (a, b) in enumerate(zip(left, right))
            ]
        )
    if (
        isinstance(left, (int, float))
        and isinstance(right, (int, float))
        and not isinstance(left, bool)
        and not isinstance(right, bool)
    ):
        if isinstance(left, int) and isinstance(right, int):
            _check(left == right, f"{path} 的整数不一致")
            return 0.0
        return abs(float(left) - float(right))
    _check(left == right, f"{path} 不一致：{left!r} != {right!r}")
    return 0.0


def _json_counter(counter: Mapping[Any, Any]) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter, key=str)}


def _schedule_sha256(game_table: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in ("game_id",) + SCHEDULE_FIELDS:
        array = np.ascontiguousarray(game_table[name])
        digest.update(name.encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _load_records(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    _check(
        set(arrays) == set(EXPECTED_ARRAY_FIELDS),
        f"{path.name} 字段集合不符：缺 {sorted(set(EXPECTED_ARRAY_FIELDS) - set(arrays))}，"
        f"多 {sorted(set(arrays) - set(EXPECTED_ARRAY_FIELDS))}",
    )
    length = len(arrays["value"])
    _check(length > 0, f"{path} 没有决策")
    for name, array in arrays.items():
        _check(array.ndim == 1, f"{path} 字段 {name} 不是一维")
        _check(len(array) == length, f"{path} 字段 {name} 长度不一致")
    for name in FLOAT_FIELDS:
        _check(
            bool(np.isfinite(arrays[name]).all()),
            f"{path} 字段 {name} 含非有限值",
        )
    return arrays


def _audit_records(
    arrays: Mapping[str, np.ndarray],
    summary: Mapping[str, Any],
    calibration: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = spec["critic_calibration"]
    n_decisions = len(arrays["value"])
    game_id = np.asarray(arrays["game_id"], dtype=np.int64)
    _check(
        bool(np.array_equal(game_id, np.sort(game_id))),
        "game_id 应按采集顺序非递减",
    )
    unique_games, first = np.unique(game_id, return_index=True)
    _check(
        bool(np.array_equal(unique_games, np.arange(int(plan["games_per_target"])))),
        "game_id 应为 0..games_per_target-1",
    )
    games = len(unique_games)
    _check(games == int(summary["games"]), "summary.games 与唯一 game_id 数不一致")
    _check(
        n_decisions == int(summary["decisions"]),
        "summary.decisions 与 records 行数不一致",
    )
    _check(
        n_decisions == int(calibration["decisions"]),
        "calibration.decisions 与 records 行数不一致",
    )

    counts = np.bincount(game_id, minlength=games)
    game_table: dict[str, np.ndarray] = {"game_id": unique_games}
    for name in SCHEDULE_FIELDS:
        values = arrays[name]
        _check(
            bool(np.array_equal(values, np.repeat(values[first], counts))),
            f"{name} 在同一 game_id 内不恒定",
        )
        game_table[name] = values[first]
    expected_batch = unique_games // int(plan["games_per_iteration"])
    expected_task = unique_games % int(plan["games_per_iteration"])
    _check(
        bool(np.array_equal(game_table["batch"], expected_batch)),
        "batch 与 game_id // games_per_iteration 不一致",
    )
    _check(
        bool(np.array_equal(game_table["task_index"], expected_task)),
        "task_index 与 game_id % games_per_iteration 不一致",
    )
    per_batch_games = {
        str(batch): int(np.sum(game_table["batch"] == batch))
        for batch in range(int(plan["iterations"]))
    }
    _check(
        all(count == int(plan["games_per_iteration"]) for count in per_batch_games.values())
        and set(np.unique(game_table["batch"]).tolist())
        == set(range(int(plan["iterations"]))),
        f"每批应恰有 {plan['games_per_iteration']} 局",
    )
    selfplay_per_batch = int(round(int(plan["games_per_iteration"]) * float(plan["selfplay_fraction"])))
    for batch in range(int(plan["iterations"])):
        mask = game_table["batch"] == batch
        controllers = game_table["controller"][mask]
        _check(
            int(np.sum(controllers == "selfplay")) == selfplay_per_batch
            and int(np.sum(controllers == "mixed_population"))
            == int(plan["games_per_iteration"]) - selfplay_per_batch,
            f"第 {batch} 批的自博弈/混合种群局数不符合 40%/60%",
        )
    _check(
        set(np.unique(game_table["controller"]).tolist())
        == {"selfplay", "mixed_population"},
        "controller 取值异常",
    )
    _check(
        set(np.unique(game_table["players"]).tolist())
        == {int(value) for value in plan["players"]},
        "players 取值没有覆盖 2..8",
    )
    _check(
        set(np.unique(game_table["event"]).tolist()) == set(plan["events"]),
        "event 取值没有覆盖预登记的九类事件",
    )
    _check(
        set(np.unique(arrays["phase"]).tolist()) == {"initial", "normal", "selection"},
        "phase 取值异常",
    )
    _check(
        bool(np.array_equal(arrays["raw_prediction"], arrays["value"])),
        "raw_prediction 应与诊断 value 相同（legacy 尺度）",
    )

    groups = player_game_groups(arrays)
    group_count = int(groups.max()) + 1
    _check(
        group_count == int(calibration["player_games"]),
        "player_game_groups 数与 calibration.player_games 不一致",
    )
    group_start = np.r_[True, np.diff(groups) != 0]
    group_game = game_id[group_start]
    group_controller = arrays["controller"][group_start]
    groups_per_game = np.bincount(group_game, minlength=games)
    expected_groups = np.where(
        game_table["controller"] == "selfplay", game_table["players"], 1
    )
    _check(
        bool(np.array_equal(groups_per_game, expected_groups)),
        "自博弈应按每个座位一条玩家—对局，混合种群应每条只有焦点玩家",
    )
    group_returns = np.asarray(arrays["return"], dtype=np.float64)[group_start]
    selfplay_group = group_controller == "selfplay"
    selfplay_sums = np.bincount(
        group_game[selfplay_group],
        weights=group_returns[selfplay_group],
        minlength=games,
    )
    _check(
        float(np.max(np.abs(selfplay_sums))) < 1e-9,
        "自博弈每局全部座位的终局 return 之和应为零",
    )
    low = np.full(group_count, np.inf)
    high = np.full(group_count, -np.inf)
    np.minimum.at(low, groups, arrays["return"])
    np.maximum.at(high, groups, arrays["return"])
    _check(
        bool(np.allclose(low, high, rtol=0.0, atol=1e-12)),
        "同一玩家—对局内的终局 return 应恒定",
    )

    composition = {
        "games": games,
        "decisions": n_decisions,
        "player_games": group_count,
        "by_controller": {
            str(controller): {
                "games": int(np.sum(game_table["controller"] == controller)),
                "decisions": int(np.sum(arrays["controller"] == controller)),
            }
            for controller in ("selfplay", "mixed_population")
        },
        "games_by_players": _json_counter(
            dict(zip(*np.unique(game_table["players"], return_counts=True)))
        ),
        "games_by_event": _json_counter(
            dict(zip(*np.unique(game_table["event"], return_counts=True)))
        ),
        "decisions_by_phase": _json_counter(
            dict(zip(*np.unique(arrays["phase"], return_counts=True)))
        ),
        "decisions_by_controller": _json_counter(
            dict(zip(*np.unique(arrays["controller"], return_counts=True)))
        ),
    }
    record_info = {
        "decisions": n_decisions,
        "games": games,
        "player_games": group_count,
        "batch_games": per_batch_games,
        "schedule_sha256": _schedule_sha256(game_table),
        "composition": composition,
        "selfplay_return_sum_max_abs_error": float(np.max(np.abs(selfplay_sums))),
    }
    return record_info, game_table


def _audit_weight(
    ref: str,
    summary_item: Mapping[str, Any],
    spec: Mapping[str, Any],
    manifest: Mapping[str, Any] | None,
    deployed: Mapping[str, Any] | None,
) -> dict[str, Any]:
    expected = spec["weights"][ref]
    actual_sha = str(summary_item["sha256"])
    result: dict[str, Any] = {
        "ref": ref,
        "diagnostic_weight_sha256": actual_sha,
        "spec_original_sha256": expected["sha256"],
        "summary_path": str(summary_item["path"]),
    }
    if deployed is not None:
        deployed_weights = deployed["weights"]
        _check(ref in deployed_weights, f"部署协议缺少权重 {ref}")
        result["deployed_model_only_sha256"] = deployed_weights[ref]["sha256"]
        _check(
            actual_sha == deployed_weights[ref]["sha256"],
            f"{ref} summary SHA 与部署 model-only 协议哈希不一致",
        )
    if manifest is not None:
        _check(ref in manifest, f"部署 manifest 缺少权重 {ref}")
        item = manifest[ref]
        _check(
            actual_sha == item["model_only_sha256"],
            f"{ref} summary SHA 与 model-only manifest 不一致",
        )
        result["manifest_original_sha256"] = item["original_sha256"]
        _check(
            item["original_sha256"] == expected["sha256"],
            f"{ref} manifest 原始哈希与冻结协议不一致",
        )
        original = ROOT / item["original_path"]
        model_only = ROOT / item["model_only_path"]
        result["local_original_sha256_verified"] = bool(
            original.is_file() and _sha256(original) == expected["sha256"]
        )
        result["local_model_only_sha256_verified"] = bool(
            model_only.is_file() and _sha256(model_only) == item["model_only_sha256"]
        )
        _check(result["local_original_sha256_verified"], f"{ref} 本地原始权重哈希不符或缺失")
        _check(result["local_model_only_sha256_verified"], f"{ref} 本地 model-only 权重哈希不符或缺失")
    return result


def audit_dataset(
    spec: Mapping[str, Any],
    output_dir: Path,
    *,
    manifest: Mapping[str, Any] | None = None,
    deployed: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Mapping[str, np.ndarray]]]:
    """Audits the completed data and returns audit, aggregation inputs and arrays."""

    plan = spec["critic_calibration"]
    expected_targets = list(plan["targets"])
    expected_ids = [str(target["id"]) for target in expected_targets]
    index_path = output_dir / "index.json"
    index = _read_json(index_path)
    _check(index["protocol"] == spec["protocol"], "index.protocol 不一致")
    _check(index["status"] == "complete", f"index.status 不是 complete：{index['status']}")
    _check(index.get("diagnostic_code_dirty") is False, "index 标记诊断代码 dirty")
    _check(
        list(index["targets"]) == expected_ids,
        "index.targets 不是预登记的 10 个目标（或顺序不一致）",
    )
    diagnostic_commit = str(index["diagnostic_code_commit"])
    _check(
        len(diagnostic_commit) == 40
        and all(char in "0123456789abcdef" for char in diagnostic_commit),
        "诊断代码 commit 格式异常",
    )

    driver_path = output_dir / "driver.log"
    driver_lines = [
        line.strip()
        for line in driver_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    driver_text = "\n".join(driver_lines)
    _check("Traceback (most recent call last)" not in driver_text, "driver.log 出现 Traceback")
    _check(
        "status=complete" in driver_lines[-1] and "index.json" in driver_lines[-1],
        "driver.log 最后一行不是 status=complete",
    )
    _check(
        sum("saved " in line and "status=complete" in line for line in driver_lines) == 1,
        "driver.log 应有且仅有一次最终 complete 记录",
    )

    calibrations: dict[str, Mapping[str, Any]] = {}
    records_by_target: dict[str, Mapping[str, np.ndarray]] = {}
    target_audits: dict[str, Any] = {}
    game_tables: dict[str, dict[str, np.ndarray]] = {}
    total_games = 0
    total_decisions = 0
    total_player_games = 0
    max_diff = 0.0
    for target in expected_targets:
        target_id = str(target["id"])
        target_dir = output_dir / target_id
        records_path = target_dir / "records.npz"
        calibration_path = target_dir / "calibration.json"
        summary_path = target_dir / "summary.json"
        _check(records_path.is_file(), f"缺少 {records_path}")
        _check(calibration_path.is_file(), f"缺少 {calibration_path}")
        _check(summary_path.is_file(), f"缺少 {summary_path}")
        summary = _read_json(summary_path)
        calibration = _read_json(calibration_path)
        calibrations[target_id] = calibration
        _check(summary == index["targets"][target_id], f"{target_id} summary 与 index 不完全一致")

        _check(
            summary["target_id"] == target["id"],
            f"{target_id} summary.target_id 与预登记不一致",
        )
        for name in ("role", "block", "arm", "parent_ref", "seed"):
            _check(
                summary.get(name) == target.get(name),
                f"{target_id} summary.{name}={summary.get(name)!r} 与预登记 {target.get(name)!r} 不一致",
            )
        expected_sampling = {
            "iterations": int(plan["iterations"]),
            "games_per_iteration": int(plan["games_per_iteration"]),
            "games": int(plan["games_per_target"]),
            "selfplay_fraction": float(plan["selfplay_fraction"]),
            "temperature": float(plan["temperature"]),
            "players": list(plan["players"]),
            "events": list(plan["events"]),
        }
        _check(summary["sampling"] == expected_sampling, f"{target_id} sampling 与协议不一致")
        _check(summary["protocol"] == spec["protocol"], f"{target_id} protocol 不一致")
        _check(
            summary["diagnostic_code_commit"] == diagnostic_commit
            and summary.get("diagnostic_code_dirty") is False,
            f"{target_id} 诊断代码指纹与 index 不一致",
        )
        check = summary["read_only_check"]
        _check(check["parameters_unchanged"] is True, f"{target_id} 参数发生变化")
        _check(
            check["initial_parameter_digest_sha256"]
            == check["final_parameter_digest_sha256"],
            f"{target_id} 参数摘要前后不相等",
        )
        _check(check["checkpoint_written"] is False, f"{target_id} 声称写了 checkpoint")
        calibration_sha = _sha256(calibration_path)
        _check(
            summary["calibration_sha256"] == calibration_sha,
            f"{target_id} summary.calibration_sha256 不匹配",
        )
        _check(
            summary["model"]["ref"] == target["model_ref"],
            f"{target_id} model.ref 不一致",
        )
        weight = _audit_weight(
            str(target["model_ref"]), summary["model"], spec, manifest, deployed
        )
        _check(
            len(summary["opponents"]) == len(target["opponent_refs"]),
            f"{target_id} 对手数不一致",
        )
        opponent_weights = []
        for opponent, expected_ref in zip(summary["opponents"], target["opponent_refs"]):
            _check(opponent["ref"] == expected_ref, f"{target_id} 对手顺序/名称不一致")
            opponent_weights.append(
                _audit_weight(expected_ref, opponent, spec, manifest, deployed)
            )

        arrays = _load_records(records_path)
        records_by_target[target_id] = arrays
        record_info, game_table = _audit_records(arrays, summary, calibration, spec)
        game_tables[target_id] = game_table
        recomputed = critic_calibration_report(
            arrays,
            gae_lambda=float(spec["gae_lambda_for_recompute"]),
            gamma=float(spec["gae_gamma_for_recompute"]),
        )
        this_diff = _max_numeric_difference(calibration, recomputed)
        _check(this_diff < 1e-12, f"{target_id} calibration 无法由 records 复现：{this_diff}")
        max_diff = max(max_diff, this_diff)
        target_audits[target_id] = {
            "role": target["role"],
            "block": target.get("block"),
            "arm": target.get("arm"),
            "parent_ref": target.get("parent_ref"),
            "seed": int(summary["seed"]),
            "model": weight,
            "opponents": opponent_weights,
            "read_only_check": check,
            "diagnostic_code_commit": diagnostic_commit,
            "diagnostic_code_dirty": False,
            "files": {
                "records_sha256": _sha256(records_path),
                "records_bytes": records_path.stat().st_size,
                "calibration_sha256": calibration_sha,
                "summary_sha256": _sha256(summary_path),
                "calibration_recompute_max_abs_diff": this_diff,
            },
            "elapsed_seconds": float(summary["elapsed_seconds"]),
            **record_info,
        }
        total_games += record_info["games"]
        total_decisions += record_info["decisions"]
        total_player_games += record_info["player_games"]

    _check(len(expected_targets) == int(plan["total_targets"]), "协议 total_targets 不一致")
    _check(total_games == int(plan["total_games"]), "总局数与协议不一致")
    blocks: dict[str, dict[str, str]] = {}
    block_audits: list[dict[str, Any]] = []
    for target in expected_targets:
        if target["role"] != "child":
            continue
        block = str(target["block"])
        blocks.setdefault(block, {})[str(target["arm"])] = str(target["id"])
    for block, arms in blocks.items():
        _check(set(arms) == {"mc", "gae"}, f"块 {block} 不完整：{sorted(arms)}")
        mc_id, gae_id = arms["mc"], arms["gae"]
        same = {
            name: bool(np.array_equal(game_tables[mc_id][name], game_tables[gae_id][name]))
            for name in ("game_id",) + SCHEDULE_FIELDS
        }
        _check(all(same.values()), f"块 {block} 两臂的控制组/任务安排不一致：{same}")
        _check(
            target_audits[mc_id]["player_games"]
            == target_audits[gae_id]["player_games"],
            f"块 {block} 两臂玩家—对局数不一致",
        )
        _check(
            target_audits[mc_id]["seed"] == target_audits[gae_id]["seed"],
            f"块 {block} 两臂 seed 不一致",
        )
        _check(
            target_audits[mc_id]["parent_ref"] == target_audits[gae_id]["parent_ref"],
            f"块 {block} 两臂 parent_ref 不一致",
        )
        _check(
            target_audits[mc_id]["opponents"] == target_audits[gae_id]["opponents"],
            f"块 {block} 两臂对手清单不一致",
        )
        block_audits.append(
            {
                "block": block,
                "mc": mc_id,
                "gae": gae_id,
                "seed": target_audits[mc_id]["seed"],
                "parent_ref": target_audits[mc_id]["parent_ref"],
                "schedule_fields_equal": same,
                "schedule_sha256_equal": (
                    target_audits[mc_id]["schedule_sha256"]
                    == target_audits[gae_id]["schedule_sha256"]
                ),
                "player_games": target_audits[mc_id]["player_games"],
                "schedule_sha256": target_audits[mc_id]["schedule_sha256"],
                "identical_opponent_manifests": True,
            }
        )
        _check(
            block_audits[-1]["schedule_sha256_equal"],
            f"块 {block} schedule sha 不一致",
        )
    _check(len(block_audits) == 4, "应有四个 mc/gae 配对块")

    overall_composition = {
        "games": sum(target_audits[target_id]["games"] for target_id in expected_ids),
        "decisions": sum(
            target_audits[target_id]["decisions"] for target_id in expected_ids
        ),
        "player_games": sum(
            target_audits[target_id]["player_games"] for target_id in expected_ids
        ),
    }
    audit = {
        "audit": "r1-coevo-critic-local-audit-v1",
        "protocol": spec["protocol"],
        "scope": (
            "read-only local audit and descriptive aggregation of the frozen "
            "diagnostic records; no training, model update, promotion or independent confirmation"
        ),
        "source_spec_sha256": None,
        "source_code_commit": code_commit(),
        "source_code_dirty": code_dirty(),
        "summary": {
            "passed": True,
            "targets": len(target_audits),
            "games": total_games,
            "decisions": total_decisions,
            "player_games": total_player_games,
            "index_status": index["status"],
            "diagnostic_code_commit": diagnostic_commit,
            "diagnostic_code_dirty": False,
            "all_parameters_unchanged": True,
            "all_calibrations_recomputed": True,
            "max_calibration_abs_diff": max_diff,
            "elapsed_seconds_sum": float(
                sum(target_audits[target_id]["elapsed_seconds"] for target_id in expected_ids)
            ),
            "driver_log_sha256": _sha256(driver_path),
            "driver_log_complete_marker": True,
            "overall_composition": overall_composition,
        },
        "block_controls": block_audits,
        "targets": target_audits,
    }
    return audit, calibrations, records_by_target


def main() -> int:
    parser = argparse.ArgumentParser(description="R1 critic 校准本地审计与聚合")
    parser.add_argument(
        "--spec",
        type=Path,
        default=ROOT / "experiments/r1-generator-diagnostics-v1.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "checkpoints/r1/diagnostics/generator-readonly-v1/coevo-critic",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "build/gen-diag-model-only-manifest.json",
    )
    parser.add_argument(
        "--deployed-protocol",
        type=Path,
        default=ROOT / "build/gen-diag-diagnostics-deployed-protocol.json",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261220)
    args = parser.parse_args()

    spec = _read_json(args.spec)
    manifest = _read_json(args.manifest) if args.manifest.is_file() else None
    deployed = _read_json(args.deployed_protocol) if args.deployed_protocol.is_file() else None
    out = args.output_dir
    audit, calibrations, records = audit_dataset(
        spec, out, manifest=manifest, deployed=deployed
    )
    audit["source_spec_sha256"] = _sha256(args.spec)
    if manifest is not None:
        audit["deployment_manifest_sha256"] = _sha256(args.manifest)
    if deployed is not None:
        audit["deployed_protocol_sha256"] = _sha256(args.deployed_protocol)
    _write_json(out / "audit.json", audit)

    targets = spec["critic_calibration"]["targets"]
    role_summary = summarize_by_role(targets, calibrations)
    block_differences = paired_block_differences(targets, calibrations)
    block_summary = summarize_block_differences(block_differences)
    bootstrap = bootstrap_paired_block_differences(
        targets,
        records,
        replicates=args.bootstrap_replicates,
        seed=args.bootstrap_seed,
    )
    analysis = {
        "analysis": "r1-coevo-critic-calibration-analysis-v1",
        "protocol": spec["protocol"],
        "scope": (
            "descriptive calibration only; no policy-quality, training-causality "
            "or promotion claim; final models only, not online old_value"
        ),
        "source_audit_passed": audit["summary"]["passed"],
        "source_spec_sha256": audit["source_spec_sha256"],
        "source_code_commit": audit["source_code_commit"],
        "source_code_dirty": audit["source_code_dirty"],
        "role_summary": role_summary,
        "block_differences": block_differences,
        "block_difference_summary": block_summary,
        "paired_bootstrap": bootstrap,
    }
    _write_json(out / "analysis.json", analysis)
    print(
        "audit passed: "
        f"targets={audit['summary']['targets']} games={audit['summary']['games']} "
        f"decisions={audit['summary']['decisions']} "
        f"player_games={audit['summary']['player_games']} "
        f"max_calibration_diff={audit['summary']['max_calibration_abs_diff']:.3g}"
    )
    print(f"saved {out / 'audit.json'}")
    print(f"saved {out / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
