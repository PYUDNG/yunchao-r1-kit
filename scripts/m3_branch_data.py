#!/usr/bin/env python3
"""Collects search-branch value-training data for the M3 pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.analysis import ModelAnalyzer  # noqa: E402
from ml.engine import EngineClient  # noqa: E402
from ml.games import parse_event_choices  # noqa: E402
from ml.paths import default_model_path  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.search_train import (  # noqa: E402
    BranchDataConfig,
    collect_branch_group,
    load_branch_dataset,
    save_branch_dataset,
)

CACHE_PROTOCOL_KEYS = (
    "kind",
    "feature_version",
    "players",
    "events",
    "games",
    "roots_per_game",
    "candidates_per_root",
    "seed_base",
    "initial_hp",
    "max_steps",
    "target",
)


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


def cache_view(protocol: dict[str, Any]) -> dict[str, Any]:
    """Compares the data contract, not the checkout that happened to run it."""
    return {
        **{key: protocol.get(key) for key in CACHE_PROTOCOL_KEYS},
        "checkpoint_sha256": dict(protocol.get("checkpoint", {})).get("sha256"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 搜索分支价值训练数据")
    parser.add_argument(
        "--checkpoint",
        default=str(default_model_path()),
        help="冻结的直接模型检查点（默认 M2 latest）",
    )
    parser.add_argument("--players", type=parse_players, default=(2, 4, 8))
    parser.add_argument(
        "--events",
        default="none,valuable_one",
        help="逗号分隔的已结算事件；通常用 none,valuable_one",
    )
    parser.add_argument("--games", type=int, default=16, help="每个单元的对局数")
    parser.add_argument("--roots-per-game", type=int, default=3)
    parser.add_argument("--candidates-per-root", type=int, default=2)
    parser.add_argument("--seed-base", default="m3-branch-train")
    parser.add_argument("--initial-hp", type=int, default=150)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "checkpoints" / "m3" / "search-train" / "data-train"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有且协议不同的单元文件",
    )
    args = parser.parse_args()

    events = parse_event_choices(args.events)
    if "random" in events:
        parser.error("搜索分支数据需要已结算事件，不能使用 random")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"检查点不存在：{checkpoint}")
    checkpoint_sha = file_sha256(checkpoint)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    analyzer = ModelAnalyzer(checkpoint)
    feature_version = int(analyzer.model.config.feature_version)
    common = {
        "kind": "m3-search-branch-value-data",
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": checkpoint_sha,
        },
        "feature_version": feature_version,
        "players": list(args.players),
        "events": list(events),
        "games": int(args.games),
        "roots_per_game": int(args.roots_per_game),
        "candidates_per_root": int(args.candidates_per_root),
        "seed_base": args.seed_base,
        "initial_hp": int(args.initial_hp),
        "max_steps": int(args.max_steps),
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
        "target": "terminal rank_score / 100 for every alive player at a leaf",
    }
    collection: dict[str, Any] = {
        "protocol": common,
        "groups": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    print(
        f"搜索分支数据：{checkpoint} feature_v{feature_version} "
        f"players={args.players} events={events} games/unit={args.games} "
        f"roots/game={args.roots_per_game} candidates/root={args.candidates_per_root}"
    )
    with EngineClient() as client:
        for players in args.players:
            for event in events:
                config = BranchDataConfig(
                    players=players,
                    event=event,
                    games=args.games,
                    roots_per_game=args.roots_per_game,
                    candidates_per_root=args.candidates_per_root,
                    seed_base=args.seed_base,
                    initial_hp=args.initial_hp,
                    max_steps=args.max_steps,
                )
                config.validate()
                stem = f"p{players}-{event}"
                data_path = output_dir / f"{stem}.npz"
                manifest_path = output_dir / f"{stem}.json"
                protocol = {**common, **config.to_dict()}
                if data_path.is_file() and manifest_path.is_file() and not args.overwrite:
                    existing = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    if cache_view(existing.get("protocol", {})) == cache_view(protocol):
                        load_branch_dataset(data_path)
                        print(f"跳过已完成：{stem}")
                        collection["groups"].append(existing)
                        continue
                    parser.error(
                        f"{stem} 已存在且协议不同；请换 --out-dir 或显式加 --overwrite"
                    )
                print(f"生成：{players} 人 / {event}")
                data, stats = collect_branch_group(client, analyzer, config)
                save_branch_dataset(data_path, data)
                manifest = {
                    "protocol": protocol,
                    "stats": stats,
                    "data": {
                        "path": str(data_path),
                        "sha256": file_sha256(data_path),
                        "samples": int(len(data["returns"])),
                        "leaves": int(stats["leaves"]),
                    },
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                manifest_path.write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                collection["groups"].append(manifest)
                print(
                    f"  根 {stats['roots_used']}、分支 {stats['branches']}、"
                    f"叶子 {stats['leaves']}、样本 {stats['samples']}、"
                    f"推演步数 {stats['rollout_steps']}"
                )
    collection_path = output_dir / "collection.json"
    collection_path.write_text(
        json.dumps(collection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"数据目录：{output_dir}")
    print(f"汇总清单：{collection_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
