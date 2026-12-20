#!/usr/bin/env python3
"""ADR-079 read-only measurements for cheap behavioural probe exams.

No optimizer is constructed and no checkpoint is written.  The commands are
deliberately separate so that an expensive replay is reused by later offline
analysis instead of regenerating games for every question.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

from ml.coevolution import (  # noqa: E402
    cell_balanced_weights,
    cell_ids,
    rank_metrics,
    sample_per_cell,
    weighted_pair_means,
)
from ml.engine import EngineClient  # noqa: E402
from ml.features import (  # noqa: E402
    ACTION_DIM,
    ACTION_FEATURE_DIM,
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
from ml.policy_diversity import pair_indices, policy_row_diagnostics  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from scripts.r1_policy_diversity import ROSTER  # noqa: E402

DEFAULT_SEED_TEXT = "r1-opponent-diversity-v1"
DEFAULT_GAMES_PER_CELL = 3
DEFAULT_SAMPLE_SEED = 20261250
DEFAULT_KS = (1, 2, 4, 8, 16, 32, 64, 96)
DEFAULT_REPLICATES = 100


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


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _base_seed(seed_text: str) -> int:
    return zlib.crc32(seed_text.encode("utf-8")) & 0x7FFFFFFF


def _games(games_per_cell: int) -> list[dict[str, int]]:
    games: list[dict[str, int]] = []
    for players in range(2, 9):
        for event_index, event in enumerate(ALL_EVENTS):
            for replicate in range(games_per_cell):
                games.append(
                    {
                        "game_id": len(games),
                        "players": players,
                        "event": event,
                        "event_index": event_index,
                        "replicate": replicate,
                    }
                )
    return games


def _load_reference() -> PolicyValueNet:
    name, relative_path, expected_sha = ROSTER[0]
    path = ROOT / relative_path
    actual = _sha256(path)
    if actual != expected_sha:
        raise SystemExit(f"参照权重哈希不匹配：{name} {actual} != {expected_sha}")
    model, metadata = load_model(path)
    if (
        model.config.feature_version != 5
        or model.config.input_dim != FEATURE_DIM_V5
        or model.config.hidden_dim != 256
    ):
        raise SystemExit(f"参照模型配置不符合 R1-L：{model.config} {metadata.get('name')}")
    return model.to("cpu").eval()


def _load_roster(*, require_hashes: bool = True) -> list[tuple[str, PolicyValueNet, str]]:
    loaded: list[tuple[str, PolicyValueNet, str]] = []
    for name, relative_path, expected_sha in ROSTER:
        path = ROOT / relative_path
        sha = _sha256(path)
        if require_hashes and sha != expected_sha:
            raise SystemExit(f"权重 SHA-256 不匹配：{name} {sha} != {expected_sha}")
        model, metadata = load_model(path)
        if (
            model.config.feature_version != 5
            or model.config.input_dim != FEATURE_DIM_V5
            or model.config.hidden_dim != 256
        ):
            raise SystemExit(f"模型配置不符合 R1-L：{name} {model.config}")
        loaded.append((name, model.to("cpu").eval(), sha))
    return loaded


def _pair_names() -> list[str]:
    names = [entry[0] for entry in ROSTER]
    return [f"{names[left]} | {names[right]}" for left, right in pair_indices(len(names))]


def run_compress(args: argparse.Namespace) -> int:
    """Bootstraps small cell-balanced exam candidates from saved R1-L rows."""
    records = np.load(args.records, allow_pickle=False)
    players = records["players"]
    event_index = records["event_index"]
    cells = cell_ids(players, event_index)
    tv = records["pair_tv"]
    different = records["pair_different"].astype(np.float64)
    weights = cell_balanced_weights(cells)
    reference_tv = weighted_pair_means(tv, weights)
    reference_diff = weighted_pair_means(different, weights)
    row_weighted_tv = tv.astype(np.float64).mean(axis=0)
    row_weighted_diff = different.mean(axis=0)
    ks = [int(value) for value in args.ks.split(",")]
    rng = np.random.default_rng(args.sample_seed)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for k in ks:
        tv_spearman: list[float] = []
        tv_mae: list[float] = []
        diff_spearman: list[float] = []
        diff_mae: list[float] = []
        for _ in range(args.replicates):
            indices = sample_per_cell(cells, k, rng)
            estimate_tv = tv[indices].astype(np.float64).mean(axis=0)
            estimate_diff = different[indices].mean(axis=0)
            tv_metric = rank_metrics(reference_tv, estimate_tv)
            diff_metric = rank_metrics(reference_diff, estimate_diff)
            tv_spearman.append(tv_metric["spearman"])
            tv_mae.append(tv_metric["mae"])
            diff_spearman.append(diff_metric["spearman"])
            diff_mae.append(diff_metric["mae"])
        tv_spearman_array = np.asarray(tv_spearman)
        diff_spearman_array = np.asarray(diff_spearman)
        tv_mae_array = np.asarray(tv_mae)
        diff_mae_array = np.asarray(diff_mae)
        simultaneous = (
            (tv_spearman_array >= args.min_spearman)
            & (diff_spearman_array >= args.min_spearman)
            & (tv_mae_array <= args.max_tv_mae)
            & (diff_mae_array <= args.max_diff_mae)
        )
        pass_count = int(simultaneous.sum())
        result = {
            "per_cell": k,
            "rows": int(k * len(np.unique(cells))),
            "fraction_of_rows": float(k * len(np.unique(cells)) / len(cells)),
            "tv_spearman": {
                "median": float(np.median(tv_spearman_array)),
                "p10": float(np.quantile(tv_spearman_array, 0.10)),
                "min": float(tv_spearman_array.min()),
            },
            "diff_spearman": {
                "median": float(np.median(diff_spearman_array)),
                "p10": float(np.quantile(diff_spearman_array, 0.10)),
                "min": float(diff_spearman_array.min()),
            },
            "tv_mae": {
                "median": float(np.median(tv_mae_array)),
                "p90": float(np.quantile(tv_mae_array, 0.90)),
                "max": float(tv_mae_array.max()),
            },
            "diff_mae": {
                "median": float(np.median(diff_mae_array)),
                "p90": float(np.quantile(diff_mae_array, 0.90)),
                "max": float(diff_mae_array.max()),
            },
            "simultaneous_pass_count": pass_count,
            "simultaneous_pass_rate": float(pass_count / args.replicates),
            "passes": pass_count >= int(np.ceil(args.replicates * args.min_pass_rate)),
        }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    selected = next((item["per_cell"] for item in results if item["passes"]), None)
    summary = {
        "diagnostic": "r1-coevolution-p0-exam-compression",
        "records": str(args.records),
        "sample_seed": args.sample_seed,
        "replicates": args.replicates,
        "candidate_ks": ks,
        "thresholds": {
            "min_spearman": args.min_spearman,
            "max_tv_mae": args.max_tv_mae,
            "max_diff_mae": args.max_diff_mae,
            "min_pass_rate": args.min_pass_rate,
        },
        "reference_definition": "63 player-count-by-event cells equal weight; decisions equal within cell",
        "reference_tv": reference_tv.tolist(),
        "reference_diff": reference_diff.tolist(),
        "reference_row_weighted_tv": row_weighted_tv.tolist(),
        "reference_row_weighted_diff": row_weighted_diff.tolist(),
        "tv_cell_vs_row_cost": rank_metrics(row_weighted_tv, reference_tv),
        "diff_cell_vs_row_cost": rank_metrics(row_weighted_diff, reference_diff),
        "pair_names": _pair_names(),
        "results": results,
        "selected_k": selected,
        "selected_rows": None if selected is None else selected * 63,
        "elapsed_seconds": time.perf_counter() - started,
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
    }
    _write_json(args.output, summary)
    print(f"saved {args.output}; selected_k={selected}", flush=True)
    return 0


def run_build_panel(args: argparse.Namespace) -> int:
    """Replays the fixed R1-L games once and stores raw public decision tensors."""
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / "reference-panel.npz"
    summary_path = out_dir / "reference-panel.json"
    if not args.overwrite and (panel_path.exists() or summary_path.exists()):
        raise SystemExit(f"输出已存在；如要覆盖请加 --overwrite：{out_dir}")
    torch.set_num_threads(args.threads)
    model = _load_reference()
    digest_before = _parameters_digest(model)
    base_seed = _base_seed(args.seed_text)
    jobs = _games(args.games_per_cell)
    metadata_buffers: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "game_id",
            "players",
            "event_index",
            "phase",
            "round",
            "actor",
            "legal_actions",
        )
    }
    observations: list[np.ndarray] = []
    action_features: list[np.ndarray] = []
    started = time.perf_counter()
    steps = 0
    with torch.inference_mode():
        for job_index, job in enumerate(jobs, start=1):
            game_id = int(job["game_id"])
            rng = np.random.default_rng(np.random.SeedSequence([base_seed, game_id]))
            client = EngineClient()
            try:
                game_seed = (
                    f"{args.seed_text}-p{job['players']}-e{job['event']}"
                    f"-r{job['replicate']}"
                )
                response = client.call(
                    "new_game",
                    players=int(job["players"]),
                    event=str(job["event"]),
                    initial_hp=150,
                    select_order="random",
                    score_mode="rank",
                    seed=game_seed,
                )
                state = response["state"]
                view = response["view"]
                game_steps = 0
                while not view["game_over"]:
                    if game_steps >= 5000:
                        raise RuntimeError(f"诊断对局超过 5000 步：game_id={game_id}")
                    actors = actors_for(view)
                    if not actors:
                        raise RuntimeError(f"阶段没有行动者：game_id={game_id}")
                    analysis = client.call("analyze_all", state=state)
                    candidates = {
                        int(result["player"]): result["candidates"]
                        for result in analysis["results"]
                    }
                    obs = np.stack(
                        [
                            encode_view(view, actor, feature_version=5)
                            for actor in actors
                        ]
                    ).astype(np.float32)
                    action_feat = np.stack(
                        [
                            build_action_features(view, candidates[actor])
                            for actor in actors
                        ]
                    ).astype(np.float32)
                    counts = np.full(len(actors), action_count(view), dtype=np.int64)
                    game_phase = str(view["phase"])
                    game_round = int(view.get("round", 0) or 0)
                    player_total = len(view["players"])
                    with torch.inference_mode():
                        logits, _ = model(
                            torch.from_numpy(obs), torch.from_numpy(action_feat)
                        )
                        log_probs = masked_log_softmax(logits, torch.from_numpy(counts))
                        probabilities = log_probs.exp().cpu().numpy()
                    if not np.isfinite(probabilities).all():
                        raise RuntimeError(f"策略概率非有限：game_id={game_id}")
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
                    response = client.call("step", state=state, actions=actions)
                    state = response["state"]
                    view = response["view"]
                    observations.append(obs)
                    action_features.append(action_feat)
                    actor_count = len(actors)
                    metadata_buffers["game_id"].append(
                        np.full(actor_count, game_id, dtype=np.int32)
                    )
                    metadata_buffers["players"].append(
                        np.full(actor_count, player_total, dtype=np.int8)
                    )
                    metadata_buffers["event_index"].append(
                        np.full(actor_count, job["event_index"], dtype=np.int8)
                    )
                    metadata_buffers["phase"].append(
                        np.full(
                            actor_count,
                            PHASES.index(game_phase),
                            dtype=np.int8,
                        )
                    )
                    metadata_buffers["round"].append(
                        np.full(
                            actor_count,
                            game_round,
                            dtype=np.int16,
                        )
                    )
                    metadata_buffers["actor"].append(
                        np.asarray(actors, dtype=np.int8)
                    )
                    metadata_buffers["legal_actions"].append(
                        counts.astype(np.int16)
                    )
                    steps += 1
                    game_steps += 1
            finally:
                client.close()
            if job_index == 1 or job_index % 10 == 0 or job_index == len(jobs):
                print(
                    f"progress {job_index}/{len(jobs)} games steps={steps} "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    arrays: dict[str, np.ndarray] = {
        name: np.concatenate(chunks) for name, chunks in metadata_buffers.items()
    }
    arrays["observations"] = np.concatenate(observations)
    arrays["action_features"] = np.concatenate(action_features)
    arrays["action_counts"] = arrays["legal_actions"].astype(np.int64)
    count = len(arrays["game_id"])
    if len(jobs) != 189 or count != 22613:
        raise RuntimeError(f"重放规模不符：games={len(jobs)} decisions={count}")
    if arrays["observations"].shape != (count, FEATURE_DIM_V5):
        raise RuntimeError(f"局面特征形状错误：{arrays['observations'].shape}")
    if arrays["action_features"].shape != (
        count,
        ACTION_DIM,
        ACTION_FEATURE_DIM,
    ):
        raise RuntimeError(f"行动特征形状错误：{arrays['action_features'].shape}")
    if float(arrays["observations"].max()) <= 0.0:
        raise RuntimeError("局面特征意外全为非正")
    if _parameters_digest(model) != digest_before:
        raise RuntimeError("重放期间参照模型参数发生变化")
    temporary = out_dir / "reference-panel.tmp.npz"
    np.savez(temporary, **arrays)
    temporary.replace(panel_path)
    summary = {
        "diagnostic": "r1-coevolution-p0-reference-panel",
        "seed_text": args.seed_text,
        "games_per_cell": args.games_per_cell,
        "cells": 63,
        "games": len(jobs),
        "steps": steps,
        "decisions": count,
        "feature_dim": FEATURE_DIM_V5,
        "action_feature_dim": ACTION_FEATURE_DIM,
        "action_dim": ACTION_DIM,
        "temperature": 1.0,
        "selection_rng": "default_rng(SeedSequence([crc32(seed_text), game_id]))",
        "elapsed_seconds": elapsed,
        "panel": str(panel_path),
        "panel_sha256": _sha256(panel_path),
        "panel_bytes": panel_path.stat().st_size,
        "parameters_digest_before": digest_before,
        "parameters_digest_after": _parameters_digest(model),
        "checkpoint_written": False,
        "threads": args.threads,
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
    }
    _write_json(summary_path, summary)
    print(f"saved {panel_path} and {summary_path}", flush=True)
    return 0


def run_eval_panel(args: argparse.Namespace) -> int:
    """Evaluates frozen R1-L models on saved probes and checks original results."""
    torch.set_num_threads(args.threads)
    panel = np.load(args.panel, allow_pickle=False)
    observations = panel["observations"]
    action_features = panel["action_features"]
    counts = panel["action_counts"].astype(np.int64)
    count = len(counts)
    loaded = _load_roster()
    models = [model for _, model, _ in loaded]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pair_list = pair_indices(len(models))
    pair_tensor = torch.tensor(pair_list, dtype=torch.long)
    digest_before = [_parameters_digest(model) for model in models]
    buffers: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
            "entropy",
            "top_probability",
            "top_index",
            "tv",
            "different",
        )
    }
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, count, args.batch_size):
            end = min(start + args.batch_size, count)
            obs = torch.from_numpy(observations[start:end])
            acts = torch.from_numpy(action_features[start:end])
            batch_counts = torch.from_numpy(counts[start:end])
            logits = torch.stack([model(obs, acts)[0] for model in models], dim=0)
            log_probs = masked_log_softmax(logits, batch_counts)
            if not bool(torch.isfinite(log_probs).all()):
                raise RuntimeError(f"推理概率非有限：rows {start}:{end}")
            diagnostics = policy_row_diagnostics(log_probs, pair_tensor)
            for key in buffers:
                buffers[key].append(diagnostics[key])
            if start == 0 or end == count or end % (args.batch_size * 6) == 0:
                print(f"evaluated {end}/{count} decisions", flush=True)
    elapsed = time.perf_counter() - started
    arrays = {key: np.concatenate(chunks) for key, chunks in buffers.items()}
    if np.any(arrays["top_index"] >= counts[:, None]):
        raise RuntimeError("模型首选索引超出合法动作数")
    digest_after = [_parameters_digest(model) for model in models]
    if digest_before != digest_after:
        raise RuntimeError("推理期间模型参数发生变化")
    output_records = args.output_dir / "panel-records.npz"
    arrays["pair_tv"] = arrays.pop("tv")
    arrays["pair_different"] = arrays.pop("different")
    np.savez_compressed(output_records, **arrays)
    new_tv = arrays["pair_tv"].astype(np.float64)
    new_diff = arrays["pair_different"]
    cells = cell_ids(panel["players"], panel["event_index"])
    weights = cell_balanced_weights(cells)
    comparisons: dict[str, float] | None = None
    reproduction: bool | None = None
    if args.original_records is not None:
        old = np.load(args.original_records, allow_pickle=False)
        old_tv = old["pair_tv"].astype(np.float64)
        old_diff = old["pair_different"]
        max_tv_row = float(np.max(np.abs(new_tv - old_tv)))
        mean_tv_row = float(np.mean(np.abs(new_tv - old_tv)))
        exact_diff = float(np.mean(new_diff == old_diff))
        exact_top = float(np.mean(arrays["top_index"] == old["top_index"]))
        comparisons = {
            "max_abs_row_tv": max_tv_row,
            "mean_abs_row_tv": mean_tv_row,
            "pair_different_exact_rate": exact_diff,
            "top_index_exact_rate": exact_top,
            "row_weighted_tv_max_abs_difference": float(
                np.max(np.abs(new_tv.mean(axis=0) - old_tv.mean(axis=0)))
            ),
            "row_weighted_diff_max_abs_difference": float(
                np.max(np.abs(new_diff.mean(axis=0) - old_diff.mean(axis=0)))
            ),
            "cell_weighted_tv_max_abs_difference": float(
                np.max(
                    np.abs(
                        weighted_pair_means(new_tv, weights)
                        - weighted_pair_means(old_tv, weights)
                    )
                )
            ),
            "cell_weighted_diff_max_abs_difference": float(
                np.max(
                    np.abs(
                        weighted_pair_means(new_diff.astype(np.float64), weights)
                        - weighted_pair_means(
                            old_diff.astype(np.float64), weights
                        )
                    )
                )
            ),
        }
        reproduction = (
            comparisons["top_index_exact_rate"] >= 0.9999
            and max(
                comparisons["row_weighted_tv_max_abs_difference"],
                comparisons["cell_weighted_tv_max_abs_difference"],
            )
            <= 1.0e-5
            and max(
                comparisons["row_weighted_diff_max_abs_difference"],
                comparisons["cell_weighted_diff_max_abs_difference"],
            )
            <= 1.0e-4
        )
    summary = {
        "diagnostic": "r1-coevolution-p0-panel-evaluation",
        "panel": str(args.panel),
        "original_records": (
            None if args.original_records is None else str(args.original_records)
        ),
        "models": [name for name, _, _ in loaded],
        "rows": count,
        "elapsed_seconds": elapsed,
        "rows_per_second": float(count / elapsed) if elapsed else None,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "comparison_to_r1l": comparisons,
        "reproduced": reproduction,
        "row_weighted_tv": new_tv.mean(axis=0).tolist(),
        "row_weighted_diff": new_diff.mean(axis=0).tolist(),
        "cell_weighted_tv": weighted_pair_means(new_tv, weights).tolist(),
        "cell_weighted_diff": weighted_pair_means(
            new_diff.astype(np.float64), weights
        ).tolist(),
        "parameters_digest_before": digest_before,
        "parameters_digest_after": digest_after,
        "checkpoint_written": False,
        "records": str(output_records),
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
    }
    _write_json(args.output_dir / "eval-summary.json", summary)
    print(json.dumps({"reproduced": reproduction, "comparison": comparisons}), flush=True)
    return 0 if reproduction is not False else 2


def _log_probs_for_batch(
    models: list[PolicyValueNet],
    obs: torch.Tensor,
    acts: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    logits = torch.stack([model(obs, acts)[0] for model in models], dim=0)
    return masked_log_softmax(logits, counts)


def _classify_once(
    models: list[PolicyValueNet],
    observations: np.ndarray,
    action_features: np.ndarray,
    counts: np.ndarray,
    pair_tensor: torch.Tensor,
    batch_size: int,
) -> None:
    with torch.inference_mode():
        for start in range(0, len(counts), batch_size):
            end = min(start + batch_size, len(counts))
            obs = torch.from_numpy(observations[start:end])
            acts = torch.from_numpy(action_features[start:end])
            batch_counts = torch.from_numpy(counts[start:end].astype(np.int64))
            log_probs = _log_probs_for_batch(models, obs, acts, batch_counts)
            policy_row_diagnostics(log_probs, pair_tensor)


def run_benchmark(args: argparse.Namespace) -> int:
    """Times warm classification for real loaded weights and saves a small exam."""
    panel = np.load(args.panel, allow_pickle=False)
    records = np.load(args.records, allow_pickle=False)
    cells = cell_ids(panel["players"], panel["event_index"])
    loaded = _load_roster()
    models = [model for _, model, _ in loaded]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if len(models) < 14:
        raise RuntimeError("R1-L 清单不足14只模型")
    # Reuse real loaded networks to measure twenty model-forwards; this is a
    # compute benchmark, not a claim that twenty distinct strategies exist.
    benchmark_models = models + models[:6]
    pairs20 = torch.tensor(pair_indices(20), dtype=torch.long)
    pairs14 = torch.tensor(pair_indices(14), dtype=torch.long)
    ks = [int(value) for value in args.ks.split(",")]
    results: list[dict[str, Any]] = []
    selected_arrays: dict[str, Any] | None = None
    for k in ks:
        indices = np.sort(
            sample_per_cell(cells, k, np.random.default_rng([args.sample_seed, k]))
        )
        obs = panel["observations"][indices]
        acts = panel["action_features"][indices]
        counts = panel["action_counts"][indices]
        for threads in args.threads:
            torch.set_num_threads(threads)
            _classify_once(
                benchmark_models, obs, acts, counts, pairs20, args.batch_size
            )
            timings = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                _classify_once(
                    benchmark_models, obs, acts, counts, pairs20, args.batch_size
                )
                timings.append(time.perf_counter() - start)
            results.append(
                {
                    "kind": "warm_20_forwards",
                    "distinct_models": 14,
                    "forward_count": 20,
                    "per_cell": k,
                    "rows": len(indices),
                    "threads": threads,
                    "seconds": timings,
                    "median_seconds": float(np.median(timings)),
                    "max_seconds": float(np.max(timings)),
                }
            )
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        if k == args.selected_k:
            # Measure one genuinely distinct new snapshot against saved 14-prototype
            # probability tables (the same operation used for fast routine routing).
            torch.set_num_threads(args.single_threads)
            with torch.inference_mode():
                obs_t = torch.from_numpy(obs)
                acts_t = torch.from_numpy(acts)
                counts_t = torch.from_numpy(counts.astype(np.int64))
                prototypes = []
                for model in models:
                    log_probs = masked_log_softmax(
                        model(obs_t, acts_t)[0], counts_t
                    )
                    prototypes.append(log_probs.exp())
                prototype_tensor = torch.stack(prototypes, dim=0)
                new_model = models[1]
                single_times = []
                for _ in range(args.single_repeats):
                    start = time.perf_counter()
                    probs = masked_log_softmax(
                        new_model(obs_t, acts_t)[0], counts_t
                    ).exp()
                    tv_to_proto = 0.5 * (
                        probs.unsqueeze(0) - prototype_tensor
                    ).abs().sum(dim=-1)
                    means = tv_to_proto.mean(dim=1)
                    _ = torch.argmax(probs, dim=-1)
                    single_times.append(time.perf_counter() - start)
                single_proto_distances = means.cpu().numpy().tolist()
            results.append(
                {
                    "kind": "single_snapshot_to_14_prototypes",
                    "per_cell": k,
                    "rows": len(indices),
                    "threads": args.single_threads,
                    "seconds": single_times,
                    "median_seconds": float(np.median(single_times)),
                    "max_seconds": float(np.max(single_times)),
                    "new_model": loaded[1][0],
                    "prototype_models": [name for name, _, _ in loaded],
                    "mean_tv_to_prototypes": single_proto_distances,
                    "new_model_is_one_of_prototypes": True,
                }
            )
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            selected_arrays = {
                "observations": obs,
                "action_features": acts,
                "action_counts": counts.astype(np.int16),
                "players": panel["players"][indices],
                "event_index": panel["event_index"][indices],
                "phase": panel["phase"][indices],
                "game_id": panel["game_id"][indices],
                "round": panel["round"][indices],
                "actor": panel["actor"][indices],
                "source_row": indices.astype(np.int64),
            }
    # Cold-load timing is kept separate from warm in-memory classification.
    torch.set_num_threads(args.single_threads)
    load_times = []
    for _ in range(3):
        start = time.perf_counter()
        for _, relative_path, _ in ROSTER:
            load_model(ROOT / relative_path)
        load_times.append(time.perf_counter() - start)
    benchmark = {
        "diagnostic": "r1-coevolution-p0-forward-benchmark",
        "selected_k": args.selected_k,
        "selected_rows": (
            None if selected_arrays is None else len(selected_arrays["action_counts"])
        ),
        "sample_seed": args.sample_seed,
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "results": results,
        "cold_load_14_models_seconds": load_times,
        "cold_load_14_models_median_seconds": float(np.median(load_times)),
        "note": "20 forwards use the 14 distinct R1-L models plus six repeated loaded models; not 20 distinct policies.",
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
    }
    _write_json(args.output_dir / "benchmark.json", benchmark)
    if selected_arrays is not None:
        exam_dir = args.output_dir / "exam"
        exam_dir.mkdir(parents=True, exist_ok=True)
        exam_path = exam_dir / f"exam-k{args.selected_k}.npz"
        np.savez_compressed(exam_path, **selected_arrays)
        manifest = {
            "version": f"p0-r1l-default-k{args.selected_k}-v1",
            "source_panel": str(args.panel),
            "rows": int(len(selected_arrays["source_row"])),
            "per_cell": args.selected_k,
            "cells": 63,
            "sample_seed": args.sample_seed,
            "selection": "per-cell uniform without replacement; sorted by source row",
            "source_row": selected_arrays["source_row"].tolist(),
            "exam_sha256": _sha256(exam_path),
            "exam_bytes": exam_path.stat().st_size,
            "warning": "Development probe panel only; all source games were driven by the default model and it is not a sealed confirmation set.",
        }
        _write_json(exam_dir / "manifest.json", manifest)
    print(f"saved {args.output_dir / 'benchmark.json'}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    compress = subparsers.add_parser("compress")
    compress.add_argument("--records", type=Path, required=True)
    compress.add_argument("--output", type=Path, required=True)
    compress.add_argument("--ks", default=",".join(str(k) for k in DEFAULT_KS))
    compress.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    compress.add_argument("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    compress.add_argument("--min-spearman", type=float, default=0.95)
    compress.add_argument("--max-tv-mae", type=float, default=0.015)
    compress.add_argument("--max-diff-mae", type=float, default=0.020)
    compress.add_argument("--min-pass-rate", type=float, default=0.90)
    compress.set_defaults(func=run_compress)

    build = subparsers.add_parser("build-panel")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--seed-text", default=DEFAULT_SEED_TEXT)
    build.add_argument("--games-per-cell", type=int, default=DEFAULT_GAMES_PER_CELL)
    build.add_argument("--threads", type=int, default=8)
    build.add_argument("--overwrite", action="store_true")
    build.set_defaults(func=run_build_panel)

    evaluate = subparsers.add_parser("eval-panel")
    evaluate.add_argument("--panel", type=Path, required=True)
    evaluate.add_argument("--original-records", type=Path)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--threads", type=int, default=8)
    evaluate.add_argument("--batch-size", type=int, default=2048)
    evaluate.set_defaults(func=run_eval_panel)

    benchmark = subparsers.add_parser("benchmark")
    benchmark.add_argument("--panel", type=Path, required=True)
    benchmark.add_argument("--records", type=Path, required=True)
    benchmark.add_argument("--output-dir", type=Path, required=True)
    benchmark.add_argument("--selected-k", type=int, required=True)
    benchmark.add_argument("--ks", required=True)
    benchmark.add_argument("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    benchmark.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8, 32])
    benchmark.add_argument("--single-threads", type=int, default=4)
    benchmark.add_argument("--repeats", type=int, default=3)
    benchmark.add_argument("--single-repeats", type=int, default=5)
    benchmark.add_argument("--batch-size", type=int, default=2048)
    benchmark.set_defaults(func=run_benchmark)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
