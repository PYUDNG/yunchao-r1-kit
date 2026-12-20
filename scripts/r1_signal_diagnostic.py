#!/usr/bin/env python3
"""Read-only diagnostic of PPO value baselines, advantages and gradient overlap."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.games import ALL_EVENTS  # noqa: E402
from ml.model import PolicyValueNet, load_model  # noqa: E402
from ml.parallel import PersistentRolloutPool  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.signal_diagnostics import SignalDiagnosticPool  # noqa: E402
from ml.signal_gradient import (  # noqa: E402
    compute_shared_trunk_gradients,
    run_counterfactual_probes,
)
from ml.signal_statistics import (  # noqa: E402
    flatten_records,
    json_safe,
    summarize,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameters_digest(model: PolicyValueNet) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _model_manifest(path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
        "name": metadata.get("name"),
        "iteration": metadata.get("iteration"),
        "feature_version": metadata.get("feature_version"),
        "training_git_commit": metadata.get("git_commit"),
        "training_git_dirty": metadata.get("git_dirty"),
    }


def _check_expected_hash(
    manifest: dict[str, Any], expected: str | None, label: str
) -> None:
    if expected is not None and manifest["sha256"] != expected:
        raise SystemExit(
            f"{label} SHA-256 不匹配：{manifest['sha256']} != {expected}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="R1 PPO 学习信号只读诊断")
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "checkpoints" / "r1" / "latest.pt",
    )
    parser.add_argument(
        "--checkpoint-opponents",
        type=Path,
        nargs=3,
        default=[
            ROOT / "checkpoints/r1/experiments/historical60/latest.pt",
            ROOT / "checkpoints/m2/latest.pt",
            ROOT / "checkpoints/r1/experiments/continue60/latest.pt",
        ],
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "checkpoints" / "r1" / "diagnostics" / "signal-v1",
    )
    parser.add_argument("--iterations", type=int, default=125)
    parser.add_argument("--games-per-iteration", type=int, default=48)
    parser.add_argument("--league-fraction", type=float, default=0.6)
    parser.add_argument("--checkpoint-opponent-probability", type=float, default=0.5)
    parser.add_argument("--model-seats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--probe-seed", type=int, default=20261224)
    parser.add_argument("--probe-batches", type=int, default=4)
    parser.add_argument("--skip-gradient", action="store_true")
    parser.add_argument("--expected-model-sha256", default=None)
    parser.add_argument(
        "--training-return-scale",
        choices=("legacy", "per-player"),
        default="legacy",
        help=(
            "模型价值头的训练目标尺度：legacy 为 rank_score/100；"
            "per-player 为 rank_score/(100*(players-1))"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.iterations < 1 or args.games_per_iteration < 1:
        parser.error("iterations 与 games-per-iteration 必须为正数")
    if args.workers < 1:
        parser.error("workers 必须为正数")
    if not 0.0 <= args.checkpoint_opponent_probability <= 1.0:
        parser.error("checkpoint-opponent-probability 必须在 0~1 之间")
    if len(args.checkpoint_opponents) != 3:
        parser.error("R1-D 训练混合需要三个检查点对手")
    if not args.skip_gradient and args.probe_batches < 2:
        parser.error("梯度/反事实探测至少需要两个独立批次")
    out_dir: Path = args.out_dir
    output_names = ("records.npz", "summary.json", "gradient-probe.json")
    if not args.overwrite:
        existing = [out_dir / name for name in output_names if (out_dir / name).exists()]
        if existing:
            raise SystemExit(f"诊断输出已存在，拒绝覆盖：{existing}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.model.resolve()
    model, checkpoint_metadata = load_model(model_path)
    model = model.to("cpu").eval()
    model_manifest = _model_manifest(model_path, checkpoint_metadata)
    _check_expected_hash(model_manifest, args.expected_model_sha256, "模型")
    opponents: list[PolicyValueNet] = []
    opponent_manifests: list[dict[str, Any]] = []
    for path in args.checkpoint_opponents:
        opponent_path = path.resolve()
        opponent, opponent_metadata = load_model(opponent_path)
        opponents.append(opponent.to("cpu").eval())
        opponent_manifests.append(_model_manifest(opponent_path, opponent_metadata))
    initial_parameter_digest = _parameters_digest(model)
    started = time.perf_counter()
    metadata: dict[str, Any] = {
        "diagnostic": "r1-signal-diag-v2",
        "protocol": "ADR-054 R1-F read-only learning-signal retest",
        "training_return_scale": args.training_return_scale,
        "model": model_manifest,
        "checkpoint_opponents": opponent_manifests,
        "diagnostic_code_commit": code_commit(),
        "diagnostic_code_dirty": code_dirty(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sampling": {
            "seed": args.seed,
            "iterations": args.iterations,
            "games_per_iteration": args.games_per_iteration,
            "total_games": args.iterations * args.games_per_iteration,
            "league_fraction": args.league_fraction,
            "checkpoint_opponent_probability": args.checkpoint_opponent_probability,
            "model_seats": args.model_seats,
            "player_choices": list(range(2, 9)),
            "event_choices": list(ALL_EVENTS),
            "temperature": 1.0,
            "opponents": ["greedy"],
        },
    }

    player_choices = tuple(range(2, 9))
    common_sampling = {
        "games": args.games_per_iteration,
        "league_fraction": args.league_fraction,
        "player_choices": player_choices,
        "event_choices": ALL_EVENTS,
        "opponents": ("greedy",),
        "model_seats": args.model_seats,
        "temperature": 1.0,
        "checkpoint_opponent_probability": args.checkpoint_opponent_probability,
    }
    sampling_rng = np.random.default_rng(args.seed)
    records: list[dict[str, Any]] = []
    print(
        f"sampling {args.iterations} batches x {args.games_per_iteration} games "
        f"with {args.workers} workers",
        flush=True,
    )
    with SignalDiagnosticPool(
        model, checkpoint_opponents=opponents, workers=args.workers
    ) as pool:
        for batch_index in range(args.iterations):
            batch_records = pool.collect(
                sampling_rng, batch_index=batch_index, **common_sampling
            )
            records.extend(batch_records)
            if batch_index == 0 or (batch_index + 1) % 10 == 0:
                print(
                    f"sampled batch {batch_index + 1}/{args.iterations}: "
                    f"{len(records)} decisions, elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    arrays = flatten_records(
        records, training_return_scale=args.training_return_scale
    )
    np.savez_compressed(out_dir / "records.npz", **arrays)
    print(f"saved records: {len(records)} decisions", flush=True)
    statistics = summarize(arrays, target_scale=args.training_return_scale)
    print("statistics complete", flush=True)

    gradient_payload: dict[str, Any] = {}
    train_batch = None
    evaluation_batch = None
    if not args.skip_gradient:
        probe_rng = np.random.default_rng(args.probe_seed)
        gradient_batches: list[dict[str, Any]] = []
        with PersistentRolloutPool(
            model, workers=args.workers, checkpoint_opponents=opponents
        ) as pool:
            for probe_index in range(args.probe_batches):
                batch, probe_stats = pool.collect(
                    probe_rng,
                    iteration=probe_index,
                    normalize_returns_by_player_count=(
                        args.training_return_scale == "per-player"
                    ),
                    **common_sampling,
                )
                gradient_batches.append(
                    {
                        "probe_index": probe_index,
                        "games": probe_stats["games"],
                        "decisions": int(len(batch.actions)),
                        "gradient": compute_shared_trunk_gradients(model, batch),
                    }
                )
                if probe_index == 0:
                    train_batch = batch
                elif probe_index == 1:
                    evaluation_batch = batch
                print(
                    f"gradient probe {probe_index + 1}/{args.probe_batches}: "
                    f"{len(batch.actions)} decisions",
                    flush=True,
                )
        assert train_batch is not None and evaluation_batch is not None
        counterfactual = run_counterfactual_probes(
            model, train_batch, evaluation_batch, seed=args.probe_seed
        )
        gradient_payload = {
            "protocol": "ADR-054 read-only gradient and short counterfactual probes",
            "training_return_scale": args.training_return_scale,
            "probe_seed": args.probe_seed,
            "probe_batches": gradient_batches,
            "counterfactual": counterfactual,
        }
        _write_json(out_dir / "gradient-probe.json", gradient_payload)
        print(
            f"gradient/counterfactual complete: original unchanged="
            f"{counterfactual['original_model_unchanged']}",
            flush=True,
        )

    final_parameter_digest = _parameters_digest(model)
    summary_payload = {
        "metadata": metadata,
        "read_only_check": {
            "initial_parameter_digest_sha256": initial_parameter_digest,
            "final_parameter_digest_sha256": final_parameter_digest,
            "parameters_unchanged": initial_parameter_digest == final_parameter_digest,
            "checkpoint_written": False,
        },
        "statistics": statistics,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write_json(out_dir / "summary.json", summary_payload)
    print(
        f"complete: decisions={len(records)} games={statistics['composition']['total_games']} "
        f"raw_ev={statistics['overall']['raw_explained_variance']:.4f} "
        f"normalized_ev={statistics['overall']['normalized_explained_variance']:.4f} "
        f"elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )
    if initial_parameter_digest != final_parameter_digest:
        print("ERROR: model parameters changed during diagnostic", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
