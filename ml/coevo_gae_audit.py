"""Local, read-only audit of GAE-pilot training artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from .coevo_gae_pilot import GAE_PROTOCOL, load_preregistration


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


def _expected_return_estimation(arm: str) -> dict[str, Any]:
    if arm == "mc":
        return {"kind": "legacy_terminal_return", "gamma": None, "lambda": None}
    if arm == "gae":
        return {"kind": "terminal_reward_gae", "gamma": 1.0, "lambda": 0.95}
    raise ValueError(f"未知训练臂：{arm}")


def audit_training_artifacts(
    repo: Path,
    experiment_root: Path,
    protocol: dict[str, Any],
    *,
    expected_commit: str,
) -> dict[str, Any]:
    if protocol.get("protocol") != GAE_PROTOCOL:
        raise ValueError("不是 GAE 试点协议")
    blocks = {row["id"]: row for row in protocol["blocks"]}
    runs = {row["id"]: row for row in protocol["runs"]}
    candidates = {row["id"]: row for row in protocol["candidates"]}
    expected_training = protocol["training"]
    run_audit: dict[str, Any] = {}
    for run_id, run in runs.items():
        arm = str(run["arm"])
        return_estimation = _expected_return_estimation(arm)
        block = blocks[str(run["block"])]
        log_path = (
            experiment_root / run["output_rel"].split("/")[0] / f"{run_id}.jsonl"
        )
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
            if int(row["local_iteration"]) != index or int(row["seed"]) != int(
                block["seed"]
            ):
                raise ValueError(f"{run_id} 轮次或种子错误")
            if int(row["lineage"]) != int(block["slot"]) or int(row["generation"]) != 0:
                raise ValueError(f"{run_id} lineage/generation 错误")
            if row.get("return_estimation") != return_estimation:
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
            summary = rollout.get("advantage_summary", {})
            if int(summary.get("decisions", -1)) != samples:
                raise ValueError(f"{run_id}/{index}/优势摘要决策数错误")
            mean_std = _finite(
                summary.get("raw_advantage_std"), f"{run_id}/{index}/raw_advantage_std"
            )
            _finite(
                summary.get("raw_advantage_mean"), f"{run_id}/{index}/raw_advantage_mean"
            )
            _finite(
                summary.get("return_target_mean"),
                f"{run_id}/{index}/return_target_mean",
            )
            if mean_std < 0.0:
                raise ValueError(f"{run_id}/{index}/原始优势标准差为负")
            share = _finite(
                summary.get("raw_advantage_squared_within_player_game_share"),
                f"{run_id}/{index}/within_share",
            )
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"{run_id}/{index}/within_share 越界")
            raw_std_sum += mean_std
            player_games_sum += int(summary["player_games"])
            for field in (
                "approx_kl",
                "clip_fraction",
                "entropy",
                "policy_loss",
                "value_loss",
            ):
                _finite(row["update"][field], f"{run_id}/{index}/{field}")
        if total_games != int(run["games_per_run"]) or total_games != 4608:
            raise ValueError(f"{run_id} 总训练局数错误")
        expected_selfplay = sum(
            round(float(expected_training["selfplay_fraction"]) * games_per_iteration)
            for _ in range(iterations)
        )
        if selfplay_games != expected_selfplay or selfplay_games + mixed_games != total_games:
            raise ValueError(f"{run_id} 自博弈/混合局数不一致")

        output_dir = experiment_root / run["output_rel"]
        summary_path = output_dir / "training-summary.json"
        training_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        latest = output_dir / "latest.pt"
        if not training_summary.get("passed") or training_summary["name"] != run_id:
            raise ValueError(f"{run_id} 训练摘要未通过")
        if _sha256(latest) != training_summary["checkpoint_sha256"]:
            raise ValueError(f"{run_id} latest 哈希与摘要不一致")
        if training_summary.get("snapshots") != []:
            raise ValueError(f"{run_id} 不应保存中间候选快照")
        latest_payload = torch.load(latest, map_location="cpu", weights_only=True)
        metadata = latest_payload["metadata"]
        if metadata.get("name") != run_id:
            raise ValueError(f"{run_id} 权重名称错误")
        if int(metadata.get("local_iterations", -1)) != iterations:
            raise ValueError(f"{run_id} local_iterations 错误")
        if metadata.get("games_per_iteration") != games_per_iteration:
            raise ValueError(f"{run_id} metadata 每轮局数错误")
        if metadata.get("git_commit") != expected_commit or metadata.get("git_dirty") is not False:
            raise ValueError(f"{run_id} 源码提交不匹配")
        if metadata.get("return_estimation") != return_estimation:
            raise ValueError(f"{run_id} 权重 return_estimation 错误")
        if int(metadata.get("seed", -1)) != int(block["seed"]):
            raise ValueError(f"{run_id} metadata 种子错误")
        if int(metadata.get("feature_version", -1)) != 5:
            raise ValueError(f"{run_id} 特征版本错误")
        if int(metadata.get("feature_dim", -1)) != 2365 or int(metadata.get("hidden_dim", -1)) != 256:
            raise ValueError(f"{run_id} 网络配置错误")
        if metadata.get("separate_value_encoder") is not False:
            raise ValueError(f"{run_id} 不应启用独立价值编码器")
        if metadata.get("restored_parent_adam") is not True:
            raise ValueError(f"{run_id} 没有恢复父Adam")
        if metadata.get("normalize_returns_by_player_count") is not False:
            raise ValueError(f"{run_id} 不应启用人数归一化回报")
        if float(metadata.get("selfplay_fraction", -1.0)) != 0.4:
            raise ValueError(f"{run_id} selfplay_fraction 错误")
        if float(metadata.get("learning_rate", -1.0)) != 0.0001:
            raise ValueError(f"{run_id} learning_rate 错误")
        if int(metadata.get("epochs", -1)) != 3 or int(metadata.get("minibatch_size", -1)) != 256:
            raise ValueError(f"{run_id} epochs/minibatch 错误")
        if float(metadata.get("temperature", -1.0)) != 1.0:
            raise ValueError(f"{run_id} temperature 错误")
        parent_sha = metadata["parent_checkpoint"]["sha256"]
        if parent_sha != protocol["weights"][block["parent"]]["sha256"]:
            raise ValueError(f"{run_id} 父代哈希错误")
        opponent_shas = [item["sha256"] for item in metadata["opponents"]]
        expected_opponents = [
            protocol["weights"][name]["sha256"] for name in block["opponents"]
        ]
        if opponent_shas != expected_opponents:
            raise ValueError(f"{run_id} 对手哈希或顺序错误")
        if "optimizer" not in latest_payload or len(latest_payload["optimizer"].get("state", {})) != 12:
            raise ValueError(f"{run_id} 缺少完整Adam状态")
        run_audit[run_id] = {
            "arm": arm,
            "rows": len(rows),
            "games": total_games,
            "samples": total_samples,
            "selfplay_games": selfplay_games,
            "mixed_games": mixed_games,
            "player_games": player_games_sum,
            "mean_iteration_raw_advantage_std": raw_std_sum / iterations,
            "latest_sha256": training_summary["checkpoint_sha256"],
            "latest_elapsed_seconds": training_summary["elapsed_seconds"],
            "optimizer_states": 12,
        }

    candidate_audit: dict[str, Any] = {}
    hashes = []
    for candidate_id, row in candidates.items():
        run = runs[str(row["run"])]
        output_dir = experiment_root / run["output_rel"]
        path = output_dir / str(row["checkpoint"])
        if not path.is_file():
            raise ValueError(f"候选权重不存在：{candidate_id} {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        if int(metadata.get("local_iterations", -1)) != int(row["cumulative_games"]) // 48:
            raise ValueError(f"候选轮次不符：{candidate_id}")
        if metadata.get("return_estimation") != _expected_return_estimation(str(row["arm"])):
            raise ValueError(f"候选 return_estimation 不符：{candidate_id}")
        if "optimizer" not in payload or len(payload["optimizer"].get("state", {})) != 12:
            raise ValueError(f"候选缺少完整Adam状态：{candidate_id}")
        sha = _sha256(path)
        hashes.append(sha)
        candidate_audit[candidate_id] = {
            "path": str(path),
            "sha256": sha,
            "bytes": path.stat().st_size,
            "local_iterations": int(metadata["local_iterations"]),
            "arm": str(row["arm"]),
        }
    if len(set(hashes)) != len(hashes):
        raise ValueError("八个候选权重并非互异")
    parent_hashes = {
        protocol["weights"][row["parent"]]["sha256"] for row in candidates.values()
    }
    if set(hashes) & parent_hashes:
        raise ValueError("候选权重与父代哈希相同")
    return {
        "protocol": GAE_PROTOCOL,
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
    result = audit_training_artifacts(
        args.repo,
        args.experiment_root,
        protocol,
        expected_commit=args.expected_commit,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "runs": len(result["runs"]),
                "candidates": result["candidate_count"],
                "games": result["total_training_games"],
                "samples": result["total_samples"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
