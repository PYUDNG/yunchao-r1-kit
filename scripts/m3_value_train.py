#!/usr/bin/env python3
"""Trains the frozen-feature value head on search-branch data."""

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

from ml.model import (  # noqa: E402
    load_checkpoint,
    model_from_checkpoint,
    save_checkpoint,
)
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.search_train import (  # noqa: E402
    load_branch_directory,
    train_value_head,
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


def describe_metrics(report: dict[str, Any]) -> str:
    baseline = report["baseline"]["normalized"]
    final = report["final"]["normalized"]
    return (
        f"验证集归一化 MAE {baseline['mae']:.2f} → {final['mae']:.2f}，"
        f"分桶校准误差 {baseline['binned_calibration_error']:.2f} → "
        f"{final['binned_calibration_error']:.2f}，"
        f"平均偏差 {baseline['mean_bias']:+.2f} → {final['mean_bias']:+.2f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 搜索分支价值头再训练")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="冻结策略-价值检查点（M2 latest）",
    )
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument(
        "--out",
        default=str(
            ROOT / "checkpoints" / "m3" / "search-train" / "pilot" / "value.pt"
        ),
    )
    parser.add_argument(
        "--report",
        default=None,
        help="JSON 报告路径，默认与输出检查点同名",
    )
    parser.add_argument("--name", default="m3-v5-search-value-pilot")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3.0e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--no-group-balanced", action="store_true")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        parser.error(f"检查点不存在：{checkpoint_path}")
    train_dir = Path(args.train_dir)
    validation_dir = Path(args.validation_dir)
    if not train_dir.is_dir():
        parser.error(f"训练数据目录不存在：{train_dir}")
    if not validation_dir.is_dir():
        parser.error(f"验证数据目录不存在：{validation_dir}")
    output_path = Path(args.out)
    report_path = (
        Path(args.report)
        if args.report is not None
        else output_path.with_suffix(".json")
    )
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)

    payload = load_checkpoint(checkpoint_path)
    model, config = model_from_checkpoint(payload)
    parent_metadata = dict(payload.get("metadata", {}))
    train_data, train_files = load_branch_directory(train_dir)
    validation_data, validation_files = load_branch_directory(validation_dir)
    for label, data in (("训练", train_data), ("验证", validation_data)):
        if data["observations"].shape[1] != config.input_dim:
            raise SystemExit(
                f"{label}数据特征维度 {data['observations'].shape[1]} "
                f"与模型 {config.input_dim} 不一致"
            )
    model.to(device)
    report = train_value_head(
        model,
        train_data,
        validation_data,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        group_balanced=not args.no_group_balanced,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
    )
    timestamp = datetime.now(timezone.utc).isoformat()
    metadata = {
        "name": args.name,
        "stage": "M3-search-training-pilot",
        "algorithm": "search-branch value-head supervised",
        "iteration": 1,
        "feature_version": int(config.feature_version),
        "parent_checkpoint": {
            "path": str(checkpoint_path),
            "sha256": file_sha256(checkpoint_path),
            "name": parent_metadata.get("name"),
            "iteration": parent_metadata.get("iteration"),
            "git_commit": parent_metadata.get("git_commit"),
        },
        "training": report["config"],
        "data": {
            "train_files": [
                {"path": str(path), "sha256": file_sha256(path)}
                for path in train_files
            ],
            "validation_files": [
                {"path": str(path), "sha256": file_sha256(path)}
                for path in validation_files
            ],
            "train_samples": report["train_samples"],
            "train_leaves": report["train_leaves"],
            "validation_samples": report["validation_samples"],
            "validation_leaves": report["validation_leaves"],
        },
        "best_epoch": report["best_epoch"],
        "baseline_validation": report["baseline"],
        "final_validation": report["final"],
        "policy_unchanged": report["policy_unchanged"],
        "trained_parameters": report["trained_parameters"],
        "git_commit": code_commit(),
        "git_dirty": code_dirty(),
        "timestamp": timestamp,
        "device": str(device),
    }
    save_checkpoint(output_path, model, metadata=metadata)
    report = {
        **report,
        "checkpoint": {
            "path": str(output_path),
            "sha256": file_sha256(output_path),
        },
        "parent_checkpoint": metadata["parent_checkpoint"],
        "git_commit": metadata["git_commit"],
        "git_dirty": metadata["git_dirty"],
        "timestamp": timestamp,
        "device": str(device),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"父检查点：{checkpoint_path}")
    print(f"训练：{report['train_samples']} 样本 / {report['train_leaves']} 叶子")
    print(
        f"验证：{report['validation_samples']} 样本 / "
        f"{report['validation_leaves']} 叶子"
    )
    print(describe_metrics(report))
    print(f"最佳轮次：{report['best_epoch']}；策略参数未改变：{report['policy_unchanged']}")
    for group in report["final"]["groups"]:
        metrics = group["normalized"]
        print(
            f"  {group['players']} 人 / {group['event']}: "
            f"n={metrics['n']}，MAE {metrics['mae']:.2f}，"
            f"偏差 {metrics['mean_bias']:+.2f}"
        )
    print(f"检查点：{output_path}")
    print(f"报告：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
