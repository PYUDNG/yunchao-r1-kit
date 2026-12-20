#!/usr/bin/env python3
"""Runs the M1/M2 self-play PPO training loop.

Use the project virtual environment:

    .venv\\Scripts\\python.exe scripts/m1_train.py --iterations 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.engine import EngineClient  # noqa: E402
from ml.features import FEATURE_VERSION, feature_dim  # noqa: E402
from ml.games import parse_event_choices  # noqa: E402
from ml.imitation import collect_imitation, imitation_update  # noqa: E402
from ml.league import collect_league  # noqa: E402
from ml.model import (  # noqa: E402
    ModelConfig,
    PolicyValueNet,
    load_checkpoint,
    load_model,
    model_from_checkpoint,
    restore_optimizer_state,
    restore_separated_value_encoder_optimizer_state,
    save_checkpoint,
    upgrade_model_to_current,
    upgrade_model_to_separate_value_encoder,
)
from ml.ppo import ppo_update  # noqa: E402
from ml.parallel import PersistentRolloutPool, collect_parallel_iteration  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.rollout import collect_selfplay, merge_batches  # noqa: E402


def parse_players(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value < 2 or value > 8 for value in values):
        raise argparse.ArgumentTypeError("players 必须是 2~8 的逗号分隔列表")
    return values


def parse_opponents(text: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    if not values or any(value not in {"random", "greedy", "timeout"} for value in values):
        raise argparse.ArgumentTypeError("opponents 只能包含 random/greedy/timeout")
    return values


def parse_events(text: str) -> tuple[str, ...]:
    try:
        return parse_event_choices(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("请求了 CUDA，但当前环境没有可用的 CUDA GPU")
    return device


def training_model_config(*, hidden_dim: int, feature_version: int) -> ModelConfig:
    """Builds the model config without silently upgrading an explicit version."""
    return ModelConfig(
        hidden_dim=hidden_dim,
        input_dim=feature_dim(feature_version),
        feature_version=feature_version,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="M1/M2 自博弈 PPO 训练")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--games-per-iteration", type=int, default=64)
    parser.add_argument("--players", type=parse_players, default=(2, 4, 5))
    parser.add_argument(
        "--league-fraction",
        type=float,
        default=0.0,
        help="每轮训练对局中模型对基线的比例（其余为纯自博弈）",
    )
    parser.add_argument("--opponents", type=parse_opponents, default=("greedy", "random", "timeout"))
    parser.add_argument(
        "--events",
        type=parse_events,
        default=("none",),
        help="all、none、random 或逗号分隔的已结算事件列表；random 由引擎随机结算",
    )
    parser.add_argument(
        "--none-event-boost",
        type=int,
        default=0,
        help="在训练事件采样中额外加入多少个无事件样本（用于防止遗忘）",
    )
    parser.add_argument("--model-seats", type=int, default=1)
    parser.add_argument("--warmstart-games", type=int, default=0, help="贪心教师行为克隆对局数")
    parser.add_argument("--warmstart-batch-games", type=int, default=32)
    parser.add_argument("--warmstart-epochs", type=int, default=2)
    parser.add_argument(
        "--warmstart-learning-rate",
        type=float,
        default=None,
        help="行为克隆阶段学习率；缺省时沿用 --learning-rate",
    )
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument(
        "--feature-version",
        type=int,
        choices=(5, 6),
        default=FEATURE_VERSION,
        help=(
            "继续训练使用的特征版本。默认最新 v6；从 v5 检查点续训且要"
            "保持 v5 输入时显式传 5，避免自动补零并重置 Adam。"
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--name", default="m1-first")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "m1")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="并行对局采集进程数；默认 1 保持单进程，>1 仅支持 Linux CPU",
    )
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help="跨轮复用 worker 进程池（仅 Linux CPU 且 --workers > 1）",
    )
    parser.add_argument(
        "--checkpoint-opponents",
        nargs="*",
        type=Path,
        default=[],
        help="冻结的检查点对手；在联赛局中按概率替代贪心",
    )
    parser.add_argument(
        "--checkpoint-opponent-probability",
        type=float,
        default=0.0,
        help="每场联赛局使用检查点对手的概率（0~1，其余仍用基线对手）",
    )
    parser.add_argument(
        "--normalize-returns-by-player-count",
        action="store_true",
        help="把终局训练回报从 rank_score/100 改为 rank_score/(100*(players-1))",
    )
    parser.add_argument(
        "--separate-value-encoder",
        action="store_true",
        help="实验模式：复制共享编码器为独立价值编码器并对其梯度单独裁剪",
    )
    args = parser.parse_args()

    if args.iterations < 0 or args.games_per_iteration < 1:
        raise SystemExit("iterations 不能为负数，games-per-iteration 必须为正数")
    if args.iterations == 0 and args.warmstart_games == 0:
        raise SystemExit("iterations 与 warmstart-games 不能同时为 0")
    if not 0.0 <= args.league_fraction <= 1.0:
        raise SystemExit("league-fraction 必须在 0~1 之间")
    if args.model_seats < 1:
        raise SystemExit("model-seats 必须为正数")
    if args.none_event_boost < 0:
        raise SystemExit("none-event-boost 不能为负数")
    if args.workers < 1:
        raise SystemExit("workers 必须为正数")
    if args.persistent_workers and args.workers <= 1:
        raise SystemExit("持久 worker 池仅支持 --workers 大于 1 的 Linux CPU 并行采集")
    if not 0.0 <= args.checkpoint_opponent_probability <= 1.0:
        raise SystemExit("checkpoint-opponent-probability 必须在 0~1 之间")
    if bool(args.checkpoint_opponents) != (args.checkpoint_opponent_probability > 0):
        raise SystemExit(
            "必须同时提供 checkpoint-opponents 与大于 0 的 checkpoint-opponent-probability"
        )
    if args.checkpoint_opponents and args.workers <= 1:
        raise SystemExit("检查点对手池当前仅支持 --workers 大于 1 的 Linux CPU 并行采集")
    state_dir = args.out
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = state_dir / "train.jsonl"
    checkpoint_path = state_dir / "latest.pt"

    random.seed(args.seed)
    numpy_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if args.workers > 1 and (sys.platform != "linux" or device.type != "cpu"):
        raise SystemExit("并行对局采集仅支持 Linux + CPU；请使用 --workers 1 或调整设备")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    thread_count = torch.get_num_threads()

    stage = "M2" if any(event != "none" for event in args.events) else "M1"
    training_events = args.events + ("none",) * args.none_event_boost
    target_feature_version = int(args.feature_version)
    config = training_model_config(
        hidden_dim=args.hidden,
        feature_version=target_feature_version,
    )
    model = PolicyValueNet(config)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start_iteration = 1
    resume_metadata: dict[str, object] = {}
    resume_iteration = 0
    resume_parent: dict[str, object] | None = None
    restored_optimizer = False
    value_encoder_initialized_from_shared = False
    if args.resume is not None:
        payload = load_checkpoint(args.resume)
        old_metadata = dict(payload.get("metadata", {}))
        model, config = model_from_checkpoint(payload)
        resume_parent = {
            "path": str(args.resume),
            "name": old_metadata.get("name"),
            "iteration": old_metadata.get("iteration"),
            "feature_version": config.feature_version,
            "git_commit": old_metadata.get("git_commit"),
        }
        if config.feature_version != target_feature_version:
            if target_feature_version != FEATURE_VERSION:
                raise SystemExit(
                    f"不能用 --feature-version {target_feature_version} "
                    f"加载特征 v{config.feature_version} 检查点；仅支持升级到"
                    f"当前最新 v{FEATURE_VERSION} 或版本相同的直接续训"
                )
            model, config, _ = upgrade_model_to_current(model, config)
            resume_metadata = old_metadata
            resume_iteration = 0
            print(
                f"upgraded checkpoint from feature v{resume_parent['feature_version']} "
                f"to v{target_feature_version}; optimizer state reset"
            )
        else:
            resume_metadata = old_metadata
            resume_iteration = int(resume_metadata.get("iteration", 0))
            start_iteration = resume_iteration + 1
            restored_optimizer = True
        if args.separate_value_encoder and not config.separate_value_encoder:
            model, config, value_encoder_initialized_from_shared = (
                upgrade_model_to_separate_value_encoder(model, config)
            )
        elif not args.separate_value_encoder and config.separate_value_encoder:
            raise SystemExit(
                "检查点使用独立价值编码器；继续训练时必须传 --separate-value-encoder"
            )
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        if restored_optimizer:
            if value_encoder_initialized_from_shared:
                restore_separated_value_encoder_optimizer_state(
                    optimizer,
                    model,
                    payload,
                    learning_rate=args.learning_rate,
                    device=device,
                )
            else:
                restore_optimizer_state(
                    optimizer, payload, learning_rate=args.learning_rate, device=device
                )
        print(
            f"resumed from {args.resume} at iteration {start_iteration} "
            f"feature_version={config.feature_version}"
        )
    elif args.separate_value_encoder:
        config = ModelConfig(
            hidden_dim=args.hidden,
            separate_value_encoder=True,
        )
        model = PolicyValueNet(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    checkpoint_opponent_models: list[PolicyValueNet] = []
    checkpoint_opponent_metadata: list[dict[str, object]] = []
    for opponent_path in args.checkpoint_opponents:
        opponent_model, opponent_metadata = load_model(opponent_path)
        if opponent_model.config.action_dim != config.action_dim:
            raise SystemExit(f"对手检查点行动空间不匹配：{opponent_path}")
        opponent_model.to(device)
        opponent_model.eval()
        checkpoint_opponent_models.append(opponent_model)
        checkpoint_opponent_metadata.append(
            {
                "path": str(opponent_path),
                "name": opponent_metadata.get("name"),
                "iteration": opponent_metadata.get("iteration"),
                "feature_version": opponent_model.config.feature_version,
                "sha256": hashlib.sha256(opponent_path.read_bytes()).hexdigest(),
            }
        )

    print(
        f"{stage} PPO: name={args.name} players={args.players} events={args.events} "
        f"none_event_boost={args.none_event_boost} "
        f"iterations={args.iterations} games/iter={args.games_per_iteration} "
        f"league_fraction={args.league_fraction} warmstart_games={args.warmstart_games} "
        f"feature_dim={config.input_dim} hidden={config.hidden_dim} "
        f"device={device} threads={thread_count} workers={args.workers} "
        f"persistent_workers={args.persistent_workers} "
        f"normalize_returns_by_player_count={args.normalize_returns_by_player_count} "
        f"separate_value_encoder={config.separate_value_encoder} "
        f"checkpoint_opponents={len(checkpoint_opponent_models)} "
        f"checkpoint_opponent_probability={args.checkpoint_opponent_probability}"
    )
    run_warmstart = args.warmstart_games > 0 and (
        args.resume is None
        or (
            resume_iteration == 0
            and str(resume_metadata.get("algorithm", "")).startswith(
                "greedy behavior-cloning"
            )
        )
    )
    warmstart_completed = (
        int(resume_metadata.get("warmstart_completed_games", 0))
        if run_warmstart and args.resume is not None
        else 0
    )
    if args.warmstart_games > 0 and not run_warmstart:
        print("resume checkpoint is not a warm-start checkpoint; skipping warm start")
    client = EngineClient()
    persistent_pool: PersistentRolloutPool | None = None
    try:
        if run_warmstart and warmstart_completed < args.warmstart_games:
            warmstart_lr = (
                args.warmstart_learning_rate
                if args.warmstart_learning_rate is not None
                else args.learning_rate
            )
            optimizer.param_groups[0]["lr"] = warmstart_lr
            completed_warmstart = warmstart_completed
            while completed_warmstart < args.warmstart_games:
                chunk_games = min(
                    args.warmstart_batch_games, args.warmstart_games - completed_warmstart
                )
                imitation_batch, imitation_stats = collect_imitation(
                    client,
                    numpy_rng,
                    games=chunk_games,
                    player_choices=args.players,
                    event_choices=training_events,
                    feature_version=config.feature_version,
                )
                imitation_metrics = imitation_update(
                    model,
                    optimizer,
                    imitation_batch,
                    epochs=args.warmstart_epochs,
                    minibatch_size=args.minibatch,
                    rng=numpy_rng,
                )
                completed_warmstart += chunk_games
                warmstart_record = {
                    "phase": "warmstart",
                    "completed_games": completed_warmstart,
                    "target_games": args.warmstart_games,
                    "threads": thread_count,
                    "persistent_workers": args.persistent_workers,
                    **imitation_stats,
                    **imitation_metrics,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(warmstart_record, ensure_ascii=False) + "\n")
                print(
                    f"warmstart {completed_warmstart:4d}/{args.warmstart_games} "
                    f"ce {imitation_metrics['cross_entropy']:.4f} "
                    f"acc {imitation_metrics['accuracy']:.3f} "
                    f"value {imitation_metrics['value_loss']:.4f}",
                    flush=True,
                )
                partial_metadata = {
                    "name": args.name,
                    "stage": stage,
                    "algorithm": "greedy behavior-cloning warm start",
                    "feature_version": config.feature_version,
                    "feature_dim": config.input_dim,
                    "action_dim": config.action_dim,
                    "hidden_dim": config.hidden_dim,
                    "iteration": 0,
                    "seed": args.seed,
                    "players": list(args.players),
                    "events": list(args.events),
                    "none_event_boost": args.none_event_boost,
                    "warmstart_games": args.warmstart_games,
                    "warmstart_completed_games": completed_warmstart,
                    "warmstart_epochs": args.warmstart_epochs,
                    "warmstart_learning_rate": warmstart_lr,
                    "threads": thread_count,
                    "persistent_workers": args.persistent_workers,
                    "separate_value_encoder": config.separate_value_encoder,
                    "value_encoder_initialized_from_shared": (
                        value_encoder_initialized_from_shared
                    ),
                    "git_commit": code_commit(),
                    "git_dirty": code_dirty(),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "device": str(device),
                    **(
                        {"parent_checkpoint": resume_parent}
                        if resume_parent is not None
                        else {}
                    ),
                }
                temporary = checkpoint_path.with_suffix(".pt.tmp")
                save_checkpoint(
                    temporary, model, metadata=partial_metadata, optimizer=optimizer
                )
                os.replace(temporary, checkpoint_path)
            warmstart_metadata = {
                "name": args.name,
                "stage": stage,
                "algorithm": "greedy behavior-cloning warm start",
                "feature_version": config.feature_version,
                "feature_dim": config.input_dim,
                "action_dim": config.action_dim,
                "hidden_dim": config.hidden_dim,
                "iteration": 0,
                "seed": args.seed,
                "players": list(args.players),
                "events": list(args.events),
                "none_event_boost": args.none_event_boost,
                "warmstart_games": args.warmstart_games,
                "warmstart_completed_games": completed_warmstart,
                "warmstart_epochs": args.warmstart_epochs,
                "warmstart_learning_rate": warmstart_lr,
                "threads": thread_count,
                "persistent_workers": args.persistent_workers,
                "separate_value_encoder": config.separate_value_encoder,
                "value_encoder_initialized_from_shared": (
                    value_encoder_initialized_from_shared
                ),
                "git_commit": code_commit(),
                "git_dirty": code_dirty(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "device": str(device),
                **(
                    {"parent_checkpoint": resume_parent}
                    if resume_parent is not None
                    else {}
                ),
            }
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            save_checkpoint(temporary, model, metadata=warmstart_metadata, optimizer=optimizer)
            os.replace(temporary, checkpoint_path)
            optimizer.param_groups[0]["lr"] = args.learning_rate
        if args.persistent_workers and args.iterations > 0:
            persistent_pool = PersistentRolloutPool(
                model,
                workers=args.workers,
                checkpoint_opponents=checkpoint_opponent_models,
            )
        for iteration in range(start_iteration, start_iteration + args.iterations):
            league_games = int(round(args.games_per_iteration * args.league_fraction))
            selfplay_games = args.games_per_iteration - league_games
            batches = []
            rollout_stats = {
                "games": 0,
                "samples": 0,
                "average_steps": 0.0,
                "mean_return": 0.0,
                "events": {},
            }
            if args.workers > 1:
                parallel_options = {
                    "games": args.games_per_iteration,
                    "league_fraction": args.league_fraction,
                    "player_choices": args.players,
                    "event_choices": training_events,
                    "opponents": args.opponents,
                    "model_seats": args.model_seats,
                    "temperature": args.temperature,
                    "iteration": iteration,
                    "checkpoint_opponent_probability": args.checkpoint_opponent_probability,
                    "normalize_returns_by_player_count": (
                        args.normalize_returns_by_player_count
                    ),
                }
                if persistent_pool is not None:
                    persistent_pool.sync_model(model)
                    batch, rollout_stats = persistent_pool.collect(
                        numpy_rng, **parallel_options
                    )
                else:
                    batch, rollout_stats = collect_parallel_iteration(
                        model,
                        numpy_rng,
                        workers=args.workers,
                        checkpoint_opponents=checkpoint_opponent_models,
                        **parallel_options,
                    )
            else:
                rollout_stats["workers"] = 1
            if args.workers == 1 and selfplay_games > 0:
                selfplay_batch, selfplay_stats = collect_selfplay(
                    client,
                    model,
                    numpy_rng,
                    games=selfplay_games,
                    player_choices=args.players,
                    temperature=args.temperature,
                    event_choices=training_events,
                    normalize_returns_by_player_count=(
                        args.normalize_returns_by_player_count
                    ),
                )
                batches.append(selfplay_batch)
                rollout_stats["games"] += selfplay_stats["games"]
                rollout_stats["samples"] += selfplay_stats["samples"]
                rollout_stats["average_steps"] += (
                    selfplay_stats["average_steps"] * selfplay_stats["games"]
                )
                rollout_stats["mean_return"] += (
                    selfplay_stats["mean_return"] * selfplay_stats["samples"]
                )
                for key, count in selfplay_stats.get("events", {}).items():
                    rollout_stats["events"][key] = (
                        rollout_stats["events"].get(key, 0) + int(count)
                    )
            if args.workers == 1 and league_games > 0:
                league_batch, league_stats = collect_league(
                    client,
                    model,
                    numpy_rng,
                    games=league_games,
                    player_choices=args.players,
                    opponents=args.opponents,
                    model_seats=args.model_seats,
                    temperature=args.temperature,
                    event_choices=training_events,
                    normalize_returns_by_player_count=(
                        args.normalize_returns_by_player_count
                    ),
                )
                batches.append(league_batch)
                rollout_stats["games"] += league_stats["games"]
                rollout_stats["samples"] += league_stats["samples"]
                rollout_stats["average_steps"] += (
                    league_stats["average_steps"] * league_stats["games"]
                )
                rollout_stats["mean_return"] += (
                    league_stats["mean_return"] * league_stats["samples"]
                )
                for key, count in league_stats.get("events", {}).items():
                    rollout_stats["events"][key] = (
                        rollout_stats["events"].get(key, 0) + int(count)
                    )
            if args.workers == 1:
                batch = merge_batches(batches)
                if rollout_stats["games"]:
                    rollout_stats["average_steps"] /= rollout_stats["games"]
                if rollout_stats["samples"]:
                    rollout_stats["mean_return"] /= rollout_stats["samples"]
            update_stats = ppo_update(
                model,
                optimizer,
                batch,
                epochs=args.epochs,
                minibatch_size=args.minibatch,
                rng=numpy_rng,
            )
            metadata = {
                "name": args.name,
                "stage": stage,
                "algorithm": "PPO self-play/league"
                + (" after greedy warm start" if args.warmstart_games else ""),
                "feature_version": config.feature_version,
                "feature_dim": config.input_dim,
                "action_dim": config.action_dim,
                "hidden_dim": config.hidden_dim,
                "iteration": iteration,
                "seed": args.seed,
                "players": list(args.players),
                "events": list(args.events),
                "none_event_boost": args.none_event_boost,
                "games_per_iteration": args.games_per_iteration,
                "league_fraction": args.league_fraction,
                "opponents": list(args.opponents),
                "model_seats": args.model_seats,
                "warmstart_games": args.warmstart_games,
                "warmstart_learning_rate": args.warmstart_learning_rate,
                "learning_rate": args.learning_rate,
                "epochs": args.epochs,
                "minibatch_size": args.minibatch,
                "temperature": args.temperature,
                "workers": args.workers,
                "threads": thread_count,
                "persistent_workers": args.persistent_workers,
                "normalize_returns_by_player_count": (
                    args.normalize_returns_by_player_count
                ),
                "separate_value_encoder": config.separate_value_encoder,
                "value_encoder_initialized_from_shared": (
                    value_encoder_initialized_from_shared
                ),
                "checkpoint_opponents": checkpoint_opponent_metadata,
                "checkpoint_opponent_probability": args.checkpoint_opponent_probability,
                "device": str(device),
                "git_commit": code_commit(),
                "git_dirty": code_dirty(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "rollout": rollout_stats,
                "ppo": update_stats,
                **(
                    {"parent_checkpoint": resume_parent}
                    if resume_parent is not None
                    else {}
                ),
            }
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            save_checkpoint(temporary, model, metadata=metadata, optimizer=optimizer)
            os.replace(temporary, checkpoint_path)
            record = {
                "iteration": iteration,
                "threads": thread_count,
                "persistent_workers": args.persistent_workers,
                "normalize_returns_by_player_count": (
                    args.normalize_returns_by_player_count
                ),
                "separate_value_encoder": config.separate_value_encoder,
                **rollout_stats,
                **update_stats,
                "timestamp": metadata["timestamp"],
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"iter {iteration:4d} samples {rollout_stats['samples']:6d} "
                f"steps/game {rollout_stats['average_steps']:6.1f} "
                f"return {rollout_stats['mean_return']:+.3f} "
                f"policy {update_stats['policy_loss']:+.4f} "
                f"value {update_stats['value_loss']:.4f} "
                f"entropy {update_stats['entropy']:.3f}",
                flush=True,
            )
    finally:
        if persistent_pool is not None:
            persistent_pool.close()
        client.close()
    print(f"checkpoint: {checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
