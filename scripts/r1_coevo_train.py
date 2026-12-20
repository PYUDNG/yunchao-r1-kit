#!/usr/bin/env python3
"""R1-N P1a: one lineage's generational PPO update in a mixed frozen population."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.credit_assignment import advantage_summary, validate_gae_options  # noqa: E402
from ml.games import ALL_EVENTS  # noqa: E402
from ml.model import (  # noqa: E402
    load_checkpoint,
    load_model,
    model_from_checkpoint,
    restore_appended_parameter_optimizer_state,
    restore_optimizer_state,
    save_checkpoint,
    upgrade_model_to_action_scoring,
)
from ml.parallel import PersistentRolloutPool  # noqa: E402
from ml.ppo import ppo_update  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _normalize_snapshot_iterations(values: list[int], total_iterations: int) -> list[int]:
    selected = sorted(set(int(value) for value in values))
    if any(value < 1 or value > total_iterations for value in selected):
        raise ValueError("保存快照的迭代必须位于本次训练轮数范围内")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--opponents", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lineage", type=int, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--games-per-iteration", type=int, default=48)
    parser.add_argument("--selfplay-fraction", type=float, default=0.4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument(
        "--action-scoring",
        choices=("bilinear", "interaction_mlp", "rank_control"),
        default="bilinear",
        help="动作打分结构：默认原32维双线性；实验臂为交互MLP或匹配容量的低秩对照",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=None,
        help="可选：开启终局奖励的 GAE；不传时保持原始终局回报",
    )
    parser.add_argument(
        "--gae-gamma",
        type=float,
        default=1.0,
        help="GAE 折扣因子；本试点固定为 1.0，不奖励提前获胜",
    )
    parser.add_argument(
        "--save-iterations",
        type=int,
        nargs="*",
        default=[],
        help="可选：在这些已完成的本轮编号额外保存带优化器的快照，默认不保存",
    )
    args = parser.parse_args()
    if args.gae_lambda is None and args.gae_gamma != 1.0:
        parser.error("--gae-gamma 只在显式传入 --gae-lambda 时有效")
    if args.gae_lambda is not None:
        try:
            validate_gae_options(gae_lambda=args.gae_lambda, gamma=args.gae_gamma)
        except ValueError as error:
            parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_iterations = _normalize_snapshot_iterations(args.save_iterations, args.iterations)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    numpy_rng = np.random.default_rng(args.seed)
    payload = load_checkpoint(args.parent)
    model, config = model_from_checkpoint(payload)
    if (
        config.feature_version != 5
        or config.input_dim != 2365
        or config.hidden_dim != 256
    ):
        raise SystemExit(f"P1a只接受既有v5/2365/hidden256父模型：{config}")
    upgraded_action_scoring = False
    if args.action_scoring == "bilinear":
        if config.action_scoring != "bilinear":
            raise SystemExit(
                f"父模型已使用 {config.action_scoring}；继续训练必须显式传同名的 --action-scoring"
            )
    elif config.action_scoring == "bilinear":
        model, config, _ = upgrade_model_to_action_scoring(
            model, config, action_scoring=args.action_scoring
        )
        upgraded_action_scoring = True
    elif config.action_scoring != args.action_scoring:
        raise SystemExit(
            f"父模型动作打分结构为 {config.action_scoring}，与请求 {args.action_scoring} 不一致"
        )
    model = model.to("cpu")
    old_metadata = dict(payload.get("metadata", {}))
    parent_metadata = {
        "path": str(args.parent),
        "sha256": _sha256(args.parent),
        "name": old_metadata.get("name"),
        "iteration": old_metadata.get("iteration"),
        "git_commit": old_metadata.get("git_commit"),
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    restored_optimizer = "optimizer" in payload
    added_action_tensors = sum(
        1
        for name, _ in model.named_parameters()
        if name.startswith("interaction_mlp.")
        or name.startswith("extra_action_trunk.")
        or name.startswith("extra_action_weights.")
    )
    added_action_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("interaction_mlp.")
        or name.startswith("extra_action_trunk.")
        or name.startswith("extra_action_weights.")
    )
    if restored_optimizer:
        if upgraded_action_scoring:
            restore_appended_parameter_optimizer_state(
                optimizer,
                payload,
                added_parameter_tensors=added_action_tensors,
                learning_rate=args.learning_rate,
                device=torch.device("cpu"),
            )
        else:
            restore_optimizer_state(
                optimizer,
                payload,
                learning_rate=args.learning_rate,
                device=torch.device("cpu"),
            )
    opponent_models = []
    opponent_metadata = []
    for path in args.opponents:
        opponent, metadata = load_model(path)
        if (
            opponent.config.feature_version != config.feature_version
            or opponent.config.input_dim != config.input_dim
            or opponent.config.hidden_dim != config.hidden_dim
        ):
            raise SystemExit(f"对手模型配置不符合P1a：{path} {opponent.config}")
        opponent = opponent.to("cpu").eval()
        opponent_models.append(opponent)
        opponent_metadata.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "name": metadata.get("name"),
                "iteration": metadata.get("iteration"),
            }
        )
    if len(opponent_models) != 3:
        raise SystemExit("P1a每个谱系必须恰有三个其他谱系快照作为冻结对手")
    base_iteration = int(old_metadata.get("iteration", 0))
    return_estimation: dict[str, Any] = {
        "kind": (
            "terminal_reward_gae"
            if args.gae_lambda is not None
            else "legacy_terminal_return"
        ),
        "gamma": args.gae_gamma if args.gae_lambda is not None else None,
        "lambda": args.gae_lambda,
    }

    def build_meta(local_iterations: int) -> dict[str, Any]:
        return {
            "name": args.name,
            "stage": "R1-N P1a coevolution mechanism pilot",
            "algorithm": "PPO mixed frozen-population league plus selfplay",
            "feature_version": config.feature_version,
            "feature_dim": config.input_dim,
            "hidden_dim": config.hidden_dim,
            "separate_value_encoder": config.separate_value_encoder,
            "action_scoring": config.action_scoring,
            "interaction_hidden": config.interaction_hidden,
            "capacity_rank": config.capacity_rank,
            "added_action_scoring_parameters": added_action_parameters,
            "lineage": args.lineage,
            "generation": args.generation,
            "seed": args.seed,
            "iteration": base_iteration + local_iterations,
            "local_iterations": local_iterations,
            "games_per_iteration": args.games_per_iteration,
            "selfplay_fraction": args.selfplay_fraction,
            "mixed_population_fraction": 1.0 - args.selfplay_fraction,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "minibatch_size": args.minibatch,
            "temperature": args.temperature,
            "normalize_returns_by_player_count": False,
            "return_estimation": return_estimation,
            "parent_checkpoint": parent_metadata,
            "restored_parent_adam": restored_optimizer,
            "opponents": opponent_metadata,
            "git_commit": code_commit(),
            "git_dirty": code_dirty(),
        }

    started = time.perf_counter()
    log_path = args.output_dir.parent / f"{args.name}.jsonl"
    pool = PersistentRolloutPool(
        model, workers=args.workers, checkpoint_opponents=opponent_models
    )
    saved_snapshots: list[dict[str, Any]] = []
    try:
        with log_path.open("w", encoding="utf-8") as handle:
            for local_iteration in range(1, args.iterations + 1):
                iteration_started = time.perf_counter()
                pool.sync_model(model)
                batch, rollout = pool.collect_evolution(
                    numpy_rng,
                    games=args.games_per_iteration,
                    selfplay_fraction=args.selfplay_fraction,
                    player_choices=tuple(range(2, 9)),
                    event_choices=tuple(ALL_EVENTS),
                    temperature=args.temperature,
                    iteration=local_iteration,
                    gae_lambda=args.gae_lambda,
                    gae_gamma=args.gae_gamma,
                )
                update = ppo_update(
                    model,
                    optimizer,
                    batch,
                    epochs=args.epochs,
                    minibatch_size=args.minibatch,
                    rng=numpy_rng,
                )
                row = {
                    "name": args.name,
                    "lineage": args.lineage,
                    "generation": args.generation,
                    "local_iteration": local_iteration,
                    "iteration": base_iteration + local_iteration,
                    "seed": args.seed,
                    "return_estimation": return_estimation,
                    "rollout": rollout,
                    "update": update,
                    "elapsed_seconds": time.perf_counter() - iteration_started,
                }
                rollout["advantage_summary"] = advantage_summary(
                    batch.returns,
                    batch.advantages,
                    batch.trajectory_lengths,
                )
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                if local_iteration in snapshot_iterations:
                    snapshot_dir = args.output_dir / "snapshots"
                    snapshot_path = snapshot_dir / f"iteration-{local_iteration:06d}.pt"
                    temporary_snapshot = snapshot_path.with_name(snapshot_path.name + ".tmp")
                    snapshot_meta = build_meta(local_iteration)
                    snapshot_meta["snapshot"] = True
                    snapshot_meta["planned_iterations"] = args.iterations
                    save_checkpoint(
                        temporary_snapshot,
                        model,
                        metadata=snapshot_meta,
                        optimizer=optimizer,
                    )
                    temporary_snapshot.replace(snapshot_path)
                    saved_snapshots.append(
                        {
                            "local_iteration": local_iteration,
                            "path": str(snapshot_path),
                            "sha256": _sha256(snapshot_path),
                        }
                    )
                print(
                    f"{args.name} {local_iteration}/{args.iterations} "
                    f"samples={rollout['samples']} "
                    f"selfplay={rollout['selfplay_games']} mixed={rollout['mixed_population_games']} "
                    f"tables_multi={rollout.get('mixed_tables')} "
                    f"elapsed={row['elapsed_seconds']:.1f}s",
                    flush=True,
                )
    finally:
        pool.close()
    elapsed = time.perf_counter() - started
    meta = build_meta(args.iterations)
    checkpoint_path = args.output_dir / "latest.pt"
    temp_path = args.output_dir / "latest.tmp.pt"
    save_checkpoint(temp_path, model, metadata=meta, optimizer=optimizer)
    temp_path.replace(checkpoint_path)
    summary = {
        "name": args.name,
        "lineage": args.lineage,
        "generation": args.generation,
        "passed": True,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "log": str(log_path),
        "elapsed_seconds": elapsed,
        "config": meta,
        "snapshot_iterations_requested": snapshot_iterations,
        "snapshots": saved_snapshots,
    }
    _write_json(args.output_dir / "training-summary.json", summary)
    print(f"done {args.name} elapsed={elapsed:.1f}s sha={summary['checkpoint_sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
