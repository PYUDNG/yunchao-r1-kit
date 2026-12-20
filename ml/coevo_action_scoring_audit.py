"""Local, read-only audit of action-scoring pilot training artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from .coevo_action_scoring import ACTION_PROTOCOL, load_preregistration


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 不是有限数")
    return number


def _check_structure(
    payload: dict[str, Any], arm: str, variant: dict[str, Any]
) -> None:
    model = payload["model"]
    config = payload["model_config"]
    for field in ("action_scoring", "interaction_hidden", "capacity_rank"):
        if config.get(field) != variant[field]:
            raise ValueError(f"{arm} 的 model_config.{field} 不符")
    expected_parameters = 690_754 if arm == "mlp" else 690_729
    actual_parameters = sum(int(tensor.numel()) for tensor in model.values())
    if actual_parameters != expected_parameters:
        raise ValueError(f"{arm} 参数量 {actual_parameters} != {expected_parameters}")
    if arm == "mlp":
        if "interaction_mlp.0.weight" not in model or any(
            key.startswith("extra_action") for key in model
        ):
            raise ValueError("mlp 缺少交互层或混入低秩对照参数")
        if tuple(model["interaction_mlp.0.weight"].shape) != (128, 64):
            raise ValueError("mlp 第一层形状错误")
        if tuple(model["interaction_mlp.2.weight"].shape) != (1, 128):
            raise ValueError("mlp 输出层形状错误")
    else:
        if any(key.startswith("interaction_mlp") for key in model):
            raise ValueError("capacity 混入交互MLP参数")
        expected_shapes = {
            "extra_action_trunk.0.weight": (26, 39),
            "extra_action_trunk.2.weight": (26, 26),
            "extra_action_weights.weight": (26, 256),
        }
        for key, shape in expected_shapes.items():
            if key not in model or tuple(model[key].shape) != shape:
                raise ValueError(f"capacity 参数 {key} 缺失或形状不符")


def audit_action_scoring_training(
    repo: Path,
    experiment_root: Path,
    protocol: dict[str, Any],
    *,
    expected_commit: str,
) -> dict[str, Any]:
    if protocol.get("protocol") != ACTION_PROTOCOL:
        raise ValueError("不是动作打分试点协议")
    blocks = {row["id"]: row for row in protocol["blocks"]}
    runs = {row["id"]: row for row in protocol["runs"]}
    candidates = {row["id"]: row for row in protocol["candidates"]}
    training = protocol["training"]
    variants = protocol["variants"]
    expected_return = {"kind": "legacy_terminal_return", "gamma": None, "lambda": None}
    run_audit: dict[str, Any] = {}
    for run_id, run in runs.items():
        arm = str(run["arm"])
        variant = variants[arm]
        block = blocks[str(run["block"])]
        log_path = experiment_root / "runs" / f"{run_id}.jsonl"
        rows = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        iterations = int(run["iterations"])
        games_per_iteration = int(run["games_per_iteration"])
        if len(rows) != iterations:
            raise ValueError(f"{run_id} 日志条数错误：{len(rows)}")
        total_games = total_samples = selfplay_games = mixed_games = 0
        raw_std_sum = 0.0
        player_games_sum = 0
        for index, row in enumerate(rows, start=1):
            if int(row["local_iteration"]) != index or int(row["seed"]) != int(block["seed"]):
                raise ValueError(f"{run_id} 轮次或种子错误")
            if int(row["lineage"]) != int(block["slot"]) or int(row["generation"]) != 0:
                raise ValueError(f"{run_id} lineage/generation 错误")
            if row.get("return_estimation") != expected_return:
                raise ValueError(f"{run_id} 每轮 return_estimation 错误")
            rollout = row["rollout"]
            if int(rollout["games"]) != games_per_iteration:
                raise ValueError(f"{run_id} 每轮局数错误")
            samples = int(rollout["samples"])
            total_games += int(rollout["games"])
            total_samples += samples
            selfplay_games += int(rollout["selfplay_games"])
            mixed_games += int(rollout["mixed_population_games"])
            _finite(rollout["mean_return"], f"{run_id}/{index}/mean_return")
            summary = rollout["advantage_summary"]
            if int(summary["decisions"]) != samples:
                raise ValueError(f"{run_id}/{index}/优势摘要决策数错误")
            raw_std_sum += _finite(
                summary["raw_advantage_std"], f"{run_id}/{index}/raw_advantage_std"
            )
            _finite(summary["raw_advantage_mean"], f"{run_id}/{index}/raw_advantage_mean")
            _finite(summary["return_target_mean"], f"{run_id}/{index}/return_target_mean")
            share = _finite(
                summary["raw_advantage_squared_within_player_game_share"],
                f"{run_id}/{index}/within_share",
            )
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"{run_id}/{index}/within_share 越界")
            player_games_sum += int(summary["player_games"])
            for field in ("approx_kl", "clip_fraction", "entropy", "policy_loss", "value_loss"):
                _finite(row["update"][field], f"{run_id}/{index}/{field}")
        if total_games != int(run["games_per_run"]):
            raise ValueError(f"{run_id} 总训练局数错误")
        expected_selfplay = iterations * round(
            float(training["selfplay_fraction"]) * games_per_iteration
        )
        if selfplay_games != expected_selfplay or selfplay_games + mixed_games != total_games:
            raise ValueError(f"{run_id} 自博弈/混合局数不一致")

        output_dir = experiment_root / run["output_rel"]
        training_summary = json.loads((output_dir / "training-summary.json").read_text(encoding="utf-8"))
        latest = output_dir / "latest.pt"
        if not training_summary.get("passed") or training_summary["name"] != run_id:
            raise ValueError(f"{run_id} 训练摘要未通过")
        if _sha256(latest) != training_summary["checkpoint_sha256"]:
            raise ValueError(f"{run_id} latest 哈希与摘要不一致")
        if training_summary.get("snapshots") != []:
            raise ValueError(f"{run_id} 不应保存中间候选快照")
        payload = torch.load(latest, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        _check_structure(payload, arm, variant)
        if metadata.get("action_scoring") != variant["action_scoring"]:
            raise ValueError(f"{run_id} metadata.action_scoring 错误")
        if int(metadata.get("interaction_hidden", -1)) != 128 or int(
            metadata.get("capacity_rank", -1)
        ) != 26:
            raise ValueError(f"{run_id} metadata 扩展尺寸错误")
        if int(metadata.get("added_action_scoring_parameters", -1)) != int(
            variant["added_parameters"]
        ):
            raise ValueError(f"{run_id} metadata 新增参数量错误")
        for field, expected in (
            ("name", run_id),
            ("local_iterations", iterations),
            ("games_per_iteration", games_per_iteration),
            ("git_commit", expected_commit),
        ):
            if metadata.get(field) != expected:
                raise ValueError(f"{run_id} metadata.{field} 错误")
        if metadata.get("git_dirty") is not False:
            raise ValueError(f"{run_id} git_dirty 必须为 false")
        if metadata.get("return_estimation") != expected_return:
            raise ValueError(f"{run_id} 权重 return_estimation 错误")
        for field, expected in (
            ("seed", int(block["seed"])),
            ("feature_version", 5),
            ("feature_dim", 2365),
            ("hidden_dim", 256),
            ("epochs", 3),
            ("minibatch_size", 256),
        ):
            if int(metadata.get(field, -1)) != expected:
                raise ValueError(f"{run_id} metadata.{field} 错误")
        for field in ("separate_value_encoder", "normalize_returns_by_player_count"):
            if metadata.get(field) is not False:
                raise ValueError(f"{run_id} {field} 必须为 false")
        if metadata.get("restored_parent_adam") is not True:
            raise ValueError(f"{run_id} 没有恢复父Adam")
        for field, expected in (
            ("selfplay_fraction", 0.4),
            ("learning_rate", 0.0001),
            ("temperature", 1.0),
        ):
            if float(metadata.get(field, -1.0)) != expected:
                raise ValueError(f"{run_id} metadata.{field} 错误")
        if metadata["parent_checkpoint"]["sha256"] != protocol["weights"][block["parent"]]["sha256"]:
            raise ValueError(f"{run_id} 父代哈希错误")
        opponent_shas = [item["sha256"] for item in metadata["opponents"]]
        if opponent_shas != [protocol["weights"][name]["sha256"] for name in block["opponents"]]:
            raise ValueError(f"{run_id} 对手哈希或顺序错误")
        expected_states = 16 if arm == "mlp" else 18
        if "optimizer" not in payload or len(payload["optimizer"].get("state", {})) != expected_states:
            raise ValueError(f"{run_id} 缺少完整Adam状态（期望 {expected_states} 项）")
        run_audit[run_id] = {
            "arm": arm,
            "action_scoring": variant["action_scoring"],
            "added_parameter_tensors": int(variant["added_parameter_tensors"]),
            "added_parameters": int(variant["added_parameters"]),
            "optimizer_parameter_states": expected_states,
            "rows": len(rows),
            "games": total_games,
            "samples": total_samples,
            "selfplay_games": selfplay_games,
            "mixed_games": mixed_games,
            "player_games": player_games_sum,
            "mean_iteration_raw_advantage_std": raw_std_sum / iterations,
            "latest_sha256": training_summary["checkpoint_sha256"],
            "latest_elapsed_seconds": training_summary["elapsed_seconds"],
        }

    candidate_audit: dict[str, Any] = {}
    hashes = []
    for candidate_id, row in candidates.items():
        run = runs[str(row["run"])]
        arm = str(row["arm"])
        variant = variants[arm]
        path = experiment_root / run["output_rel"] / str(row["checkpoint"])
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        _check_structure(payload, arm, variant)
        if int(metadata.get("local_iterations", -1)) != int(row["cumulative_games"]) // 48:
            raise ValueError(f"候选轮次不符：{candidate_id}")
        if metadata.get("action_scoring") != variant["action_scoring"]:
            raise ValueError(f"候选动作结构不符：{candidate_id}")
        expected_states = 16 if arm == "mlp" else 18
        if "optimizer" not in payload or len(payload["optimizer"].get("state", {})) != expected_states:
            raise ValueError(f"候选缺少完整Adam状态：{candidate_id}")
        sha = _sha256(path)
        hashes.append(sha)
        candidate_audit[candidate_id] = {
            "path": str(path),
            "sha256": sha,
            "bytes": path.stat().st_size,
            "local_iterations": int(metadata["local_iterations"]),
            "arm": arm,
            "action_scoring": variant["action_scoring"],
        }
    if len(set(hashes)) != len(hashes):
        raise ValueError("八个候选权重并非互异")
    parent_hashes = {protocol["weights"][row["parent"]]["sha256"] for row in candidates.values()}
    if set(hashes) & parent_hashes:
        raise ValueError("候选权重与父代哈希相同")
    return {
        "protocol": ACTION_PROTOCOL,
        "passed": True,
        "expected_commit": expected_commit,
        "runs": run_audit,
        "candidates": candidate_audit,
        "total_training_games": sum(row["games"] for row in run_audit.values()),
        "total_samples": sum(row["samples"] for row in run_audit.values()),
        "candidate_count": len(candidate_audit),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_preregistration(args.protocol)
    result = audit_action_scoring_training(
        args.repo,
        args.experiment_root,
        protocol,
        expected_commit=args.expected_commit,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "games": result["total_training_games"], "candidates": result["candidate_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
