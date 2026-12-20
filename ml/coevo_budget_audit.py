"""Local audit of the preregistered budget-pilot training artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from .coevo_budget_pilot import (
    BUDGET_PROTOCOL,
    EXPECTED_CUMULATIVE_GAMES,
    load_preregistration,
)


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


def audit_training_artifacts(
    repo: Path,
    experiment_root: Path,
    protocol: dict[str, Any],
    *,
    expected_commit: str,
) -> dict[str, Any]:
    if protocol.get("protocol") != BUDGET_PROTOCOL:
        raise ValueError("不是预算试点协议")
    blocks = {row["id"]: row for row in protocol["blocks"]}
    runs = {row["id"]: row for row in protocol["runs"]}
    candidates = {row["id"]: row for row in protocol["candidates"]}
    run_audit: dict[str, Any] = {}
    for run_id, run in runs.items():
        block = blocks[str(run["block"])]
        log_path = experiment_root / run["output_rel"].split("/")[0] / f"{run_id}.jsonl"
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
        for index, row in enumerate(rows, start=1):
            if int(row["local_iteration"]) != index or int(row["seed"]) != int(block["seed"]):
                raise ValueError(f"{run_id} 轮次或种子错误")
            if int(row["lineage"]) != int(block["slot"]) or int(row["generation"]) != 0:
                raise ValueError(f"{run_id} lineage/generation 错误")
            rollout = row["rollout"]
            if int(rollout["games"]) != games_per_iteration:
                raise ValueError(f"{run_id} 每轮局数错误")
            total_games += int(rollout["games"])
            total_samples += int(rollout["samples"])
            selfplay_games += int(rollout["selfplay_games"])
            mixed_games += int(rollout["mixed_population_games"])
            for field in ("mean_return",):
                _finite(rollout[field], f"{run_id}/{field}")
            for field in ("approx_kl", "clip_fraction", "entropy", "policy_loss", "value_loss"):
                _finite(row["update"][field], f"{run_id}/{field}")
        if total_games != EXPECTED_CUMULATIVE_GAMES["wide24" if run["kind"] == "wide" else "long96"]:
            raise ValueError(f"{run_id} 总训练局数错误")
        expected_selfplay = sum(
            round(float(protocol["training"]["selfplay_fraction"]) * games_per_iteration)
            for _ in range(iterations)
        )
        if selfplay_games != expected_selfplay or selfplay_games + mixed_games != total_games:
            raise ValueError(f"{run_id} 自博弈/混合局数不一致")

        output_dir = experiment_root / run["output_rel"]
        summary_path = output_dir / "training-summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        latest = output_dir / "latest.pt"
        if not summary.get("passed") or summary["name"] != run_id:
            raise ValueError(f"{run_id} 训练摘要未通过")
        if _sha256(latest) != summary["checkpoint_sha256"]:
            raise ValueError(f"{run_id} latest 哈希与摘要不一致")
        expected_snapshots = {
            int(item): item for item in run["save_snapshots"]
        }
        snapshots = {
            int(item["local_iteration"]): item for item in summary["snapshots"]
        }
        if set(snapshots) != set(expected_snapshots):
            raise ValueError(f"{run_id} 快照时点错误")
        for iteration, item in snapshots.items():
            path = Path(item["path"])
            if not path.is_absolute():
                path = output_dir / path
            if not path.exists():
                path = output_dir / "snapshots" / f"iteration-{iteration:06d}.pt"
            if _sha256(path) != item["sha256"]:
                raise ValueError(f"{run_id} 快照哈希不一致：{iteration}")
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
            "rows": len(rows),
            "games": total_games,
            "samples": total_samples,
            "selfplay_games": selfplay_games,
            "mixed_games": mixed_games,
            "latest_sha256": summary["checkpoint_sha256"],
            "latest_elapsed_seconds": summary["elapsed_seconds"],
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
        expected_iteration = int(row["iterations"])
        if int(metadata.get("local_iterations", -1)) != expected_iteration:
            raise ValueError(f"候选轮次不符：{candidate_id}")
        if row["arm"] == "baseline24":
            if metadata.get("snapshot") is not True or int(metadata.get("planned_iterations", -1)) != 96:
                raise ValueError(f"基线快照标记错误：{candidate_id}")
        if "optimizer" not in payload or len(payload["optimizer"].get("state", {})) != 12:
            raise ValueError(f"候选缺少完整Adam状态：{candidate_id}")
        sha = _sha256(path)
        hashes.append(sha)
        candidate_audit[candidate_id] = {
            "path": str(path),
            "sha256": sha,
            "bytes": path.stat().st_size,
            "local_iterations": int(metadata["local_iterations"]),
        }
    if len(set(hashes)) != len(hashes):
        raise ValueError("十二个候选权重并非互异")
    parent_hashes = {
        protocol["weights"][row["parent"]]["sha256"] for row in candidates.values()
    }
    if set(hashes) & parent_hashes:
        raise ValueError("候选权重与父代哈希相同")
    return {
        "protocol": BUDGET_PROTOCOL,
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
