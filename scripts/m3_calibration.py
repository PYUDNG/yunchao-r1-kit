#!/usr/bin/env python3
"""Collect M3 prediction-calibration statistics for the current checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.analysis import ModelAnalyzer  # noqa: E402
from ml.calibration import collect_calibration  # noqa: E402
from ml.engine import EngineClient  # noqa: E402
from ml.games import parse_event_choices  # noqa: E402
from ml.paths import default_model_path  # noqa: E402


def parse_players(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value < 2 or value > 8 for value in values):
        raise argparse.ArgumentTypeError("players 必须是 2~8 的逗号分隔列表")
    return values


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 价值预测校准统计")
    parser.add_argument("--checkpoint", default=str(default_model_path()))
    parser.add_argument("--players", type=parse_players, default=(2, 4, 8))
    parser.add_argument("--events", default="none")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed-base", default="m3-calib")
    parser.add_argument(
        "--out",
        default=str(ROOT / "checkpoints" / "m3" / "calibration.json"),
    )
    args = parser.parse_args()

    events = parse_event_choices(args.events)
    if "random" in events:
        parser.error("校准矩阵需要已结算事件，请使用显式事件列表")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"检查点不存在：{checkpoint}")
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with EngineClient() as client:
        analyzer = ModelAnalyzer(checkpoint)
        summary = collect_calibration(
            client,
            analyzer,
            players_list=tuple(args.players),
            events=tuple(events),
            games=args.games,
            seed_base=args.seed_base,
        )
    summary["checkpoint"] = {
        "path": str(checkpoint),
        "sha256": file_sha256(checkpoint),
    }
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for group in summary["groups"]:
        metrics = group["all_decisions"]["normalized"]
        slope = "n/a" if metrics["slope"] is None else f"{metrics['slope']:.2f}"
        print(
            f"{group['players']} 人 / {group['event']}: "
            f"全部决策 n={metrics['n']}, 偏差 {metrics['mean_bias']:+.2f}, "
            f"MAE {metrics['mae']:.2f}, 分桶校准误差 "
            f"{metrics['binned_calibration_error']:.2f}, 斜率 {slope}"
        )
    overall = summary["overall"]["all_decisions"]["normalized"]
    slope = "n/a" if overall["slope"] is None else f"{overall['slope']:.2f}"
    print(
        f"总览（全部决策）：n={overall['n']}, 偏差 {overall['mean_bias']:+.2f}, "
        f"MAE {overall['mae']:.2f}, 分桶校准误差 "
        f"{overall['binned_calibration_error']:.2f}, 斜率 {slope}"
    )
    print("注：全部决策是主校准口径；最后决策来自各座位不同时间点，存在选择偏差，单独报告但不作为主门槛。")
    print(f"结果已写入：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
