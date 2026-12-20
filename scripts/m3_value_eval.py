#!/usr/bin/env python3
"""Evaluates search-branch value predictions for one or two checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model import load_checkpoint, model_from_checkpoint  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.search_train import (  # noqa: E402
    evaluate_value_on_data,
    load_branch_directory,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("请求了 CUDA，但当前环境没有可用的 CUDA GPU")
    return device


def evaluate_checkpoint(
    path: Path,
    data: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    payload = load_checkpoint(path)
    model, config = model_from_checkpoint(payload)
    if data["observations"].shape[1] != config.input_dim:
        raise SystemExit(
            f"{path} 的特征维度 {config.input_dim} 与数据 "
            f"{data['observations'].shape[1]} 不一致"
        )
    model.to(device)
    metrics = evaluate_value_on_data(model, data)
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "name": payload.get("metadata", {}).get("name"),
        "feature_version": int(config.feature_version),
        "metrics": metrics,
    }


def print_metrics(label: str, metrics: dict[str, Any]) -> None:
    normalized = metrics["normalized"]
    raw = metrics["raw"]
    print(
        f"{label}: n={metrics['samples']}, leaves={metrics['leaves']}；"
        f"归一化 MAE {normalized['mae']:.2f}、偏差 {normalized['mean_bias']:+.2f}、"
        f"分桶误差 {normalized['binned_calibration_error']:.2f}；"
        f"原始 MAE {raw['mae']:.2f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="搜索分支价值预测评估")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--out",
        default=str(ROOT / "checkpoints" / "m3" / "search-train" / "pilot" / "value-eval.json"),
    )
    args = parser.parse_args()
    data, files = load_branch_directory(args.data_dir)
    device = resolve_device(args.device)
    result: dict[str, Any] = {
        "protocol": {
            "kind": "m3-search-branch-value-eval",
            "data_files": [
                {"path": str(path), "sha256": file_sha256(path)}
                for path in files
            ],
            "samples": int(len(data["returns"])),
            "leaves": int(len(set(data["leaf_ids"].tolist()))),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": code_commit(),
        "git_dirty": code_dirty(),
        "checkpoints": [],
    }
    checkpoints = [Path(args.checkpoint)]
    if args.baseline is not None:
        checkpoints.append(Path(args.baseline))
    for path in checkpoints:
        if not path.is_file():
            parser.error(f"检查点不存在：{path}")
        evaluation = evaluate_checkpoint(path, data, device)
        result["checkpoints"].append(evaluation)
        print_metrics(
            f"{path.name} ({evaluation['name']})",
            evaluation["metrics"],
        )
        for group in evaluation["metrics"]["groups"]:
            group_metrics = group["normalized"]
            print(
                f"  {group['players']} 人 / {group['event']}: "
                f"n={group_metrics['n']}, MAE {group_metrics['mae']:.2f}, "
                f"偏差 {group_metrics['mean_bias']:+.2f}"
            )
    if len(result["checkpoints"]) == 2:
        before = result["checkpoints"][1]["metrics"]["normalized"]
        after = result["checkpoints"][0]["metrics"]["normalized"]
        if before["mae"] > 0.0:
            result["normalized_mae_relative_change"] = (
                after["mae"] - before["mae"]
            ) / before["mae"]
            print(
                "归一化 MAE 相对变化："
                f"{result['normalized_mae_relative_change'] * 100.0:+.2f}%"
            )
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"结果已写入：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
