#!/usr/bin/env python3
"""ADR-064: read-only counterfactual sensitivity diagnostic for R1 v6."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.counterfactual_diagnostics import (  # noqa: E402
    CLUSTER_BOOTSTRAP_SAMPLES,
    CLUSTER_BOOTSTRAP_SEED,
    COUNTERFACTUALS,
    first_layer_tail_audit,
    policy_value_changes,
    pool_counterfactual_view,
    selection_tie_counterfactual,
    summarize_variants,
)
from ml.engine import EngineClient  # noqa: E402
from ml.features import (  # noqa: E402
    FEATURE_DIM_V5,
    PHASES,
    action_count,
    action_from_index,
    actors_for,
    build_action_features,
    encode_view,
)
from ml.games import ALL_EVENTS  # noqa: E402
from ml.model import PolicyValueNet, load_model, masked_log_softmax  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.signal_statistics import json_safe  # noqa: E402

DIAGNOSTIC = "r1-counterfactual-v6-v1"
PROTOCOL = "ADR-064 R1-I fixed-input-v6 read-only counterfactual diagnostic"
MODEL_FEATURE_VERSION = 6

_WORKER_MODEL: PolicyValueNet | None = None
_WORKER_BASE_SEED = 0

_ROW_FIELDS = (
    "game_id",
    "phase",
    "players",
    "event_index",
    "round",
    "actor",
    "legal_actions",
    "tv",
    "kl",
    "argmax_changed",
    "value_delta",
    "abs_value_delta",
    "original_value",
    "original_entropy",
)


def _sha256(path: Path) -> str:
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


def _base_seed(seed_text: str) -> int:
    return zlib.crc32(seed_text.encode("utf-8")) & 0x7FFFFFFF


def _derived_rng(
    base_seed: int,
    game_id: int,
    step: int,
    stream: int,
) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([int(base_seed), int(game_id), int(step), int(stream)])
    )


def _empty_buffers() -> dict[str, dict[str, list[Any]]]:
    return {name: {field: [] for field in _ROW_FIELDS} for name in COUNTERFACTUALS}


def _append_rows(
    buffers: dict[str, dict[str, list[Any]]],
    name: str,
    *,
    view: dict[str, Any],
    game_id: int,
    actors: list[int],
    action_counts: np.ndarray,
    metrics: dict[str, torch.Tensor],
    original_values: torch.Tensor,
) -> None:
    count = len(actors)
    destination = buffers[name]
    destination["game_id"].append(np.full(count, game_id, dtype=np.int32))
    destination["phase"].append(
        np.full(count, PHASES.index(str(view["phase"])), dtype=np.int8)
    )
    destination["players"].append(
        np.full(count, len(view["players"]), dtype=np.int8)
    )
    destination["event_index"].append(
        np.full(count, ALL_EVENTS.index(str(view["event"]["key"])), dtype=np.int8)
    )
    destination["round"].append(
        np.full(count, int(view.get("round", 0) or 0), dtype=np.int16)
    )
    destination["actor"].append(np.asarray(actors, dtype=np.int8))
    destination["legal_actions"].append(action_counts.astype(np.int16))
    destination["tv"].append(metrics["tv"].cpu().numpy().astype(np.float32))
    destination["kl"].append(metrics["kl"].cpu().numpy().astype(np.float32))
    destination["argmax_changed"].append(
        metrics["argmax_changed"].cpu().numpy().astype(bool)
    )
    destination["value_delta"].append(
        metrics["value_delta"].cpu().numpy().astype(np.float32)
    )
    destination["abs_value_delta"].append(
        metrics["abs_value_delta"].cpu().numpy().astype(np.float32)
    )
    destination["original_value"].append(
        original_values.cpu().numpy().astype(np.float32)
    )
    destination["original_entropy"].append(
        metrics["original_entropy"].cpu().numpy().astype(np.float32)
    )


def _run_game(job: dict[str, int]) -> dict[str, Any]:
    global _WORKER_MODEL
    if _WORKER_MODEL is None:
        raise RuntimeError("诊断 worker 没有模型")
    model = _WORKER_MODEL
    if model.config.feature_version != MODEL_FEATURE_VERSION:
        raise RuntimeError("固定 v6 诊断需要 feature_version=6 的模型")
    game_id = int(job["game_id"])
    rng = _derived_rng(_WORKER_BASE_SEED, game_id, 0, 0)
    buffers = _empty_buffers()
    selection_decisions = 0
    client = EngineClient()
    try:
        seed = (
            f"r1-v6-cfdiag-v1-p{job['players']}-e{job['event']}"
            f"-r{job['replicate']}"
        )
        response = client.call(
            "new_game",
            players=int(job["players"]),
            event=str(job["event"]),
            initial_hp=150,
            select_order="random",
            score_mode="rank",
            seed=seed,
        )
        state = response["state"]
        view = response["view"]
        step = 0
        with torch.no_grad():
            while not view["game_over"]:
                if step >= 5000:
                    raise RuntimeError(f"诊断对局超过 5000 步：game_id={game_id}")
                actors = actors_for(view)
                if not actors:
                    raise RuntimeError(
                        f"诊断阶段没有行动者：game_id={game_id} phase={view['phase']}"
                    )
                analysis = client.call("analyze_all", state=state)
                candidates = {
                    int(result["player"]): result["candidates"]
                    for result in analysis["results"]
                }
                observations = np.stack(
                    [
                        encode_view(
                            view,
                            actor,
                            feature_version=model.config.feature_version,
                        )
                        for actor in actors
                    ]
                ).astype(np.float32)
                action_features = np.stack(
                    [
                        build_action_features(view, candidates[actor])
                        for actor in actors
                    ]
                ).astype(np.float32)
                action_counts = np.full(
                    len(actors), action_count(view), dtype=np.int64
                )
                tensor_observations = torch.from_numpy(observations)
                tensor_actions = torch.from_numpy(action_features)
                tensor_counts = torch.from_numpy(action_counts)
                logits, original_values = model(
                    tensor_observations, tensor_actions
                )
                log_probs = masked_log_softmax(logits, tensor_counts)

                # Continue the game with the unmodified on-policy sampler.
                probabilities = log_probs.exp().cpu().numpy()
                chosen = [
                    int(rng.choice(len(row), p=row / row.sum()))
                    for row in probabilities
                ]
                actions: list[dict[str, int]] = []
                for actor, action_value in zip(actors, chosen):
                    card_id, position = action_from_index(view, action_value)
                    action: dict[str, int] = {
                        "player": int(actor),
                        "position": int(position),
                    }
                    if card_id:
                        action["card"] = int(card_id)
                    actions.append(action)

                event_key = str(view["event"]["key"])
                for stream, name in enumerate(COUNTERFACTUALS):
                    variant_rng = _derived_rng(
                        _WORKER_BASE_SEED, game_id, step, stream + 1
                    )
                    if name == "selection_tie_order":
                        alternative, eligible = selection_tie_counterfactual(
                            view, variant_rng
                        )
                        if not eligible:
                            continue
                    else:
                        pool = 1 if name.startswith("pool1") else 2
                        alternative = pool_counterfactual_view(
                            view,
                            pool,
                            stress=name.endswith("_stress"),
                            rng=variant_rng,
                        )
                    if alternative is None:
                        continue
                    alternative_observations = np.stack(
                        [
                            encode_view(
                                alternative,
                                actor,
                                feature_version=model.config.feature_version,
                            )
                            for actor in actors
                        ]
                    ).astype(np.float32)
                    if not np.array_equal(
                        alternative_observations[:, :FEATURE_DIM_V5],
                        observations[:, :FEATURE_DIM_V5],
                    ):
                        raise AssertionError(
                            f"反事实改变了 v5 前缀：{name} game={game_id} step={step}"
                        )
                    alt_logits, alternative_values = model(
                        torch.from_numpy(alternative_observations), tensor_actions
                    )
                    alternative_log_probs = masked_log_softmax(
                        alt_logits, tensor_counts
                    )
                    metrics = policy_value_changes(
                        log_probs,
                        original_values,
                        alternative_log_probs,
                        alternative_values,
                    )
                    _append_rows(
                        buffers,
                        name,
                        view=view,
                        game_id=game_id,
                        actors=actors,
                        action_counts=action_counts,
                        metrics=metrics,
                        original_values=original_values,
                    )

                if str(view["phase"]) == "selection":
                    selection_decisions += len(actors)
                response = client.call("step", state=state, actions=actions)
                state = response["state"]
                view = response["view"]
                step += 1
    finally:
        client.close()

    arrays = {}
    for name, fields in buffers.items():
        arrays[name] = {
            field: (
                np.concatenate(values)
                if values
                else np.empty(0, dtype=np.float32)
            )
            for field, values in fields.items()
        }
    return {
        "game_id": game_id,
        "variants": arrays,
        "selection_decisions": int(selection_decisions),
        "steps": int(step),
    }


def _worker_initializer() -> None:
    torch.set_num_threads(1)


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
        "sha256": _sha256(path),
        "name": metadata.get("name"),
        "iteration": metadata.get("iteration"),
        "feature_version": metadata.get("feature_version"),
        "training_git_commit": metadata.get("git_commit"),
        "training_git_dirty": metadata.get("git_dirty"),
        "model_config": metadata.get("model_config"),
    }


def _jobs(games_per_cell: int) -> list[dict[str, int]]:
    jobs: list[dict[str, int]] = []
    game_id = 0
    for players in range(2, 9):
        for event in ALL_EVENTS:
            for replicate in range(games_per_cell):
                jobs.append(
                    {
                        "game_id": game_id,
                        "players": players,
                        "event_index": ALL_EVENTS.index(event),
                        "event": event,
                        "replicate": replicate,
                    }
                )
                game_id += 1
    return jobs


def main() -> int:
    global _WORKER_MODEL
    global _WORKER_BASE_SEED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT
        / "checkpoints"
        / "r1"
        / "experiments"
        / "inputv6-120"
        / "latest.pt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "checkpoints" / "r1" / "diagnostics" / "counterfactual-v6",
    )
    parser.add_argument("--games-per-cell", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed-text", default="r1-v6-cfdiag-v1")
    parser.add_argument(
        "--bootstrap-seed", type=int, default=CLUSTER_BOOTSTRAP_SEED
    )
    parser.add_argument(
        "--bootstrap-samples", type=int, default=CLUSTER_BOOTSTRAP_SAMPLES
    )
    parser.add_argument("--expected-model-sha256", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.games_per_cell < 1:
        parser.error("games-per-cell 必须为正数")
    if args.workers < 1:
        parser.error("workers 必须为正数")
    if args.bootstrap_samples < 1:
        parser.error("bootstrap-samples 必须为正数")
    out_dir: Path = args.out_dir
    output_names = ("records.npz", "summary.json")
    if not args.overwrite:
        existing = [out_dir / name for name in output_names if (out_dir / name).exists()]
        if existing:
            raise SystemExit(f"诊断输出已存在，拒绝覆盖：{existing}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.model.resolve()
    before_file_sha = _sha256(model_path)
    if (
        args.expected_model_sha256 is not None
        and before_file_sha != args.expected_model_sha256
    ):
        raise SystemExit(
            f"模型 SHA-256 不匹配：{before_file_sha} != {args.expected_model_sha256}"
        )
    model, metadata = load_model(model_path)
    model = model.to("cpu").eval()
    if model.config.feature_version != MODEL_FEATURE_VERSION:
        raise SystemExit("ADR-064 只诊断固定特征 v6 模型")
    before_parameter_digest = _parameters_digest(model)
    base_seed = _base_seed(args.seed_text)
    jobs = _jobs(args.games_per_cell)
    started = time.perf_counter()
    print(
        f"games={len(jobs)} workers={args.workers} base_seed={base_seed} "
        f"model_sha256={before_file_sha}",
        flush=True,
    )

    collected = {name: {field: [] for field in _ROW_FIELDS} for name in COUNTERFACTUALS}
    selection_decisions = 0
    total_selection_tie_rows = 0
    total_steps = 0
    try:
        context = multiprocessing.get_context("fork")
    except ValueError as error:
        raise SystemExit("ADR-064 诊断当前仅支持 Linux fork") from error
    _WORKER_MODEL = model
    _WORKER_BASE_SEED = base_seed
    workers = args.workers
    if workers > len(jobs):
        workers = len(jobs)
    with context.Pool(processes=workers, initializer=_worker_initializer) as pool:
        for done, result in enumerate(
            pool.imap_unordered(_run_game, jobs, chunksize=1), start=1
        ):
            selection_decisions += int(result["selection_decisions"])
            total_steps += int(result["steps"])
            for name, fields in result["variants"].items():
                for field, array in fields.items():
                    collected[name][field].append(array)
            total_selection_tie_rows += int(
                len(result["variants"]["selection_tie_order"]["tv"])
            )
            if done == 1 or done % 10 == 0 or done == len(jobs):
                print(
                    f"progress {done}/{len(jobs)} games "
                    f"elapsed={time.perf_counter() - started:.1f}s "
                    f"tie_rows={total_selection_tie_rows}",
                    flush=True,
                )
    _WORKER_MODEL = None
    elapsed = time.perf_counter() - started
    variants = {
        name: {
            field: (
                np.concatenate(
                    [array for array in collected[name][field] if len(array)]
                )
                if any(len(array) for array in collected[name][field])
                else np.empty(0, dtype=np.float32)
            )
            for field in _ROW_FIELDS
        }
        for name in COUNTERFACTUALS
    }
    summary_variants = summarize_variants(
        variants,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    after_parameter_digest = _parameters_digest(model)
    after_file_sha = _sha256(model_path)
    if after_parameter_digest != before_parameter_digest:
        raise RuntimeError("诊断期间模型参数发生了变化")
    if after_file_sha != before_file_sha:
        raise RuntimeError("诊断期间模型权重文件发生了变化")

    # The epoch/context metadata is intentionally small; the exact tensors are
    # in records.npz and can be used to recompute every summary number.
    save_arrays = {}
    for name in COUNTERFACTUALS:
        for field, array in variants[name].items():
            save_arrays[f"{name}.{field}"] = array
    np.savez_compressed(out_dir / "records.npz", **save_arrays)
    summary = {
        "diagnostic": DIAGNOSTIC,
        "protocol": PROTOCOL,
        "created_unix": time.time(),
        "diagnostic_code_commit": code_commit(),
        "diagnostic_code_dirty": code_dirty(),
        "model": _model_manifest(model_path, metadata),
        "model_file_sha256_before": before_file_sha,
        "model_file_sha256_after": after_file_sha,
        "parameters_digest_before": before_parameter_digest,
        "parameters_digest_after": after_parameter_digest,
        "parameters_unchanged": before_parameter_digest == after_parameter_digest,
        "checkpoint_written": False,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sampling": {
            "seed_text": args.seed_text,
            "base_seed": base_seed,
            "games_per_cell": args.games_per_cell,
            "players": list(range(2, 9)),
            "events": list(ALL_EVENTS),
            "cells": 63,
            "total_games": len(jobs),
            "temperature": 1.0,
            "initial_hp": 150,
            "select_order": "random",
            "score_mode": "rank",
            "seat_policy": "all seats use the fixed v6 model",
            "worker_count": workers,
        },
        "actual": {
            "games": len(jobs),
            "steps": total_steps,
            "selection_decisions": selection_decisions,
            "selection_tie_eligible_decisions": total_selection_tie_rows,
            "elapsed_seconds": elapsed,
            "decisions_by_variant": {
                name: int(len(variants[name]["tv"])) for name in COUNTERFACTUALS
            },
        },
        "first_layer_input_weights": first_layer_tail_audit(model),
        "bootstrap": {
            "unit": "game_id",
            "samples": args.bootstrap_samples,
            "seed": args.bootstrap_seed,
        },
        "counterfactuals": summary_variants,
    }
    _write_json(out_dir / "summary.json", summary)
    print(
        f"saved {out_dir / 'summary.json'} and records.npz elapsed={elapsed:.1f}s",
        flush=True,
    )
    print("invariants: parameters_unchanged=true checkpoint_written=false", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
