#!/usr/bin/env python3
"""ADR-074 read-only policy diversity audit for existing frozen models."""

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
from ml.policy_diversity import (  # noqa: E402
    pair_indices,
    policy_row_diagnostics,
    summarize_records,
)
from ml.provenance import code_commit, code_dirty  # noqa: E402

DIAGNOSTIC = "r1-policy-diversity-v1"
PROTOCOL = "ADR-074 R1-L fixed frozen-opponent policy diversity audit"
DEFAULT_SEED_TEXT = "r1-opponent-diversity-v1"
DEFAULT_BOOTSTRAP_SEED = 20261241
DEFAULT_GAMES_PER_CELL = 3

# Reference first.  All entries are complete, feature-v5 checkpoints whose
# identities were fixed in ADR-074 before this script produced any result.
ROSTER: tuple[tuple[str, str, str], ...] = (
    (
        "reference:r1-v5-balanced120",
        "checkpoints/r1/experiments/balanced120/latest.pt",
        "94b83272771a15b8716c6cf48f318b7b2a2c5797e526b678f5d12dbfd1c692af",
    ),
    (
        "m2-v5-ppo",
        "checkpoints/m2/m2-v5-ppo-iter60.pt",
        "fc74a24bbc28722b69d179e9ae612312a4da5b63c8264acab7423b63f4743647",
    ),
    (
        "m2-v5-ppo2",
        "checkpoints/m2/latest.pt",
        "15ef61036218ed036847f9fc2c9e9f81654ef7a9e3d76fbebeaaf66d3433596b",
    ),
    (
        "r1-v5-continue60",
        "checkpoints/r1/experiments/continue60/latest.pt",
        "3a3d9cd3bc29466efd8908f333dfcf8c3784b1334d7f5813580a40597b8a02bf",
    ),
    (
        "r1-v5-hist60",
        "checkpoints/r1/experiments/historical60/latest.pt",
        "037ca9e49e02065c4452660adf0703bd17ff31555fd35248e10d4170e4908aa0",
    ),
    (
        "r1-v5-ladder60",
        "checkpoints/r1/experiments/ladder60/latest.pt",
        "f6823dd69485e9c2b4d293b0f8f4cee32da99df5624d4fd3ae9c0099b86e9451",
    ),
    (
        "r1-v5-strongpool120",
        "checkpoints/r1/experiments/strongpool120/latest.pt",
        "84b34d2f6ab032ff0ce5e8e6ca00936570ca1b16e021531fa32cccd6d17cdd7e",
    ),
    (
        "r1-v5-returnnorm120",
        "checkpoints/r1/experiments/returnnorm120/latest.pt",
        "e76a3c43d134ce72221ff6bdedda7840be2354cd4379d75c37ab6e4964740efb",
    ),
    (
        "r1-v5-decoupledcritic120",
        "checkpoints/r1/experiments/decoupledcritic120/latest.pt",
        "2bc4455c390eb2069c7904b52d5c1901438189403b934f087fd874970ec7d8de",
    ),
    (
        "r1-v5-sharedcritic-control120",
        "checkpoints/r1/experiments/decoupledcritic-control120/latest.pt",
        "15dfe9a01dd56ae2cd25c5ff6556a9fb80665ce8792b3af8d1a108e1a6461aed",
    ),
    (
        "r1-v5-batch192-s1",
        "checkpoints/r1/experiments/v5-batch192-s1/latest.pt",
        "8a737f5d450f317398e3a0cec8adf094a8aa3e281638f9f9e51f8b22c1572edb",
    ),
    (
        "r1-v5-batch192-s2",
        "checkpoints/r1/experiments/v5-batch192-s2/latest.pt",
        "173f1c9699d3ee9ac99e08c2a24d6be04185b32b7abdf538ad8ac0fab7510cd4",
    ),
    (
        "r1k-fromzero-v5-s1",
        "checkpoints/r1/experiments/r1k-fromzero-v5-s1/latest.pt",
        "06eb5a84124d3d8c927a78b500d05a1909727ae839f48b944e0a3455d651d06b",
    ),
    (
        "r1k-fromzero-v5-s2",
        "checkpoints/r1/experiments/r1k-fromzero-v5-s2/latest.pt",
        "8ada250cbfbc0dc19dff6e5a343b1d29ff80dcb46ffad3cfe399c309ed073878",
    ),
)

_ROW_FIELDS = (
    "game_id",
    "players",
    "event_index",
    "phase",
    "round",
    "actor",
    "legal_actions",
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


def _jobs(games_per_cell: int) -> list[dict[str, int]]:
    jobs: list[dict[str, int]] = []
    game_id = 0
    for players in range(2, 9):
        for event_number, event in enumerate(ALL_EVENTS):
            for replicate in range(games_per_cell):
                jobs.append(
                    {
                        "game_id": game_id,
                        "players": players,
                        "event": event,
                        "event_index": event_number,
                        "replicate": replicate,
                    }
                )
                game_id += 1
    return jobs


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _manifest_entry(
    name: str,
    relative_path: str,
    sha256: str,
    metadata: dict[str, Any],
    model: PolicyValueNet,
) -> dict[str, Any]:
    return {
        "name": name,
        "path": relative_path,
        "file_sha256": sha256,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "feature_version": int(model.config.feature_version),
        "input_dim": int(model.config.input_dim),
        "hidden_dim": int(model.config.hidden_dim),
        "separate_value_encoder": bool(model.config.separate_value_encoder),
        "metadata_name": metadata.get("name"),
        "metadata_seed": metadata.get("seed"),
        "metadata_iteration": metadata.get("iteration"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "checkpoints" / "r1" / "diagnostics" / "opponent-diversity",
    )
    parser.add_argument("--seed-text", default=DEFAULT_SEED_TEXT)
    parser.add_argument("--games-per-cell", type=int, default=DEFAULT_GAMES_PER_CELL)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.games_per_cell < 1 or args.bootstrap_samples < 1:
        parser.error("games-per-cell 和 bootstrap-samples 必须为正")
    if args.threads < 1:
        parser.error("threads 必须为正")
    out_dir = args.output.resolve()
    summary_path = out_dir / "summary.json"
    records_path = out_dir / "records.npz"
    if not args.overwrite and (summary_path.exists() or records_path.exists()):
        raise SystemExit(f"输出已存在；如要明确覆盖请加 --overwrite：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    names = [entry[0] for entry in ROSTER]
    pair_list = pair_indices(len(ROSTER))
    pair_names = [f"{names[left]} | {names[right]}" for left, right in pair_list]
    pair_tensor = torch.tensor(pair_list, dtype=torch.long)
    manifest: list[dict[str, Any]] = []
    models: list[PolicyValueNet] = []
    digest_before: list[str] = []
    sha_before: list[str] = []
    for name, relative_path, expected_sha in ROSTER:
        path = ROOT / relative_path
        sha = _sha256(path)
        if sha != expected_sha:
            raise SystemExit(
                f"权重 SHA-256 不匹配：{name} {sha} != {expected_sha}"
            )
        model, metadata = load_model(path)
        if (
            model.config.feature_version != 5
            or model.config.input_dim != FEATURE_DIM_V5
            or model.config.hidden_dim != 256
        ):
            raise SystemExit(
                f"诊断清单期望 feature v5 / 2365 / hidden256：{name} "
                f"{model.config}"
            )
        model = model.to("cpu").eval()
        models.append(model)
        sha_before.append(sha)
        digest_before.append(_parameters_digest(model))
        manifest.append(_manifest_entry(name, relative_path, sha, metadata, model))

    base_seed = _base_seed(args.seed_text)
    jobs = _jobs(args.games_per_cell)
    buffers: dict[str, list[np.ndarray]] = {
        field: [] for field in _ROW_FIELDS
    }
    buffers.update(
        {
            "entropy": [],
            "top_probability": [],
            "top_index": [],
            "pair_tv": [],
            "pair_different": [],
        }
    )
    started = time.perf_counter()
    print(
        f"models={len(models)} games={len(jobs)} base_seed={base_seed} "
        f"output={out_dir}",
        flush=True,
    )
    steps = 0
    decisions = 0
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
                        raise RuntimeError(
                            f"阶段没有行动者：game_id={game_id} "
                            f"phase={view['phase']}"
                        )
                    analysis = client.call("analyze_all", state=state)
                    candidates = {
                        int(result["player"]): result["candidates"]
                        for result in analysis["results"]
                    }
                    observations = np.stack(
                        [
                            encode_view(view, actor, feature_version=5)
                            for actor in actors
                        ]
                    ).astype(np.float32)
                    action_features = np.stack(
                        [
                            build_action_features(view, candidates[actor])
                            for actor in actors
                        ]
                    ).astype(np.float32)
                    counts_numpy = np.full(
                        len(actors), action_count(view), dtype=np.int64
                    )
                    tensor_observations = torch.from_numpy(observations)
                    tensor_actions = torch.from_numpy(action_features)
                    tensor_counts = torch.from_numpy(counts_numpy)
                    logits = torch.stack(
                        [
                            model(tensor_observations, tensor_actions)[0]
                            for model in models
                        ],
                        dim=0,
                    )
                    log_probabilities = masked_log_softmax(logits, tensor_counts)
                    if not bool(torch.isfinite(log_probabilities).all()):
                        raise RuntimeError(f"策略概率出现非有限值：game_id={game_id}")
                    diagnostics = policy_row_diagnostics(
                        log_probabilities, pair_tensor
                    )
                    actor_count = len(actors)
                    buffers["game_id"].append(
                        np.full(actor_count, game_id, dtype=np.int32)
                    )
                    buffers["players"].append(
                        np.full(actor_count, len(view["players"]), dtype=np.int8)
                    )
                    buffers["event_index"].append(
                        np.full(actor_count, job["event_index"], dtype=np.int8)
                    )
                    buffers["phase"].append(
                        np.full(actor_count, PHASES.index(str(view["phase"])), dtype=np.int8)
                    )
                    buffers["round"].append(
                        np.full(
                            actor_count,
                            int(view.get("round", 0) or 0),
                            dtype=np.int16,
                        )
                    )
                    buffers["actor"].append(np.asarray(actors, dtype=np.int8))
                    buffers["legal_actions"].append(counts_numpy.astype(np.int16))
                    buffers["entropy"].append(diagnostics["entropy"])
                    buffers["top_probability"].append(diagnostics["top_probability"])
                    buffers["top_index"].append(diagnostics["top_index"])
                    buffers["pair_tv"].append(diagnostics["tv"])
                    buffers["pair_different"].append(diagnostics["different"])

                    probabilities = log_probabilities[0].exp().cpu().numpy()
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
                    steps += 1
                    decisions += actor_count
                    game_steps += 1
            finally:
                client.close()
            if job_index == 1 or job_index % 10 == 0 or job_index == len(jobs):
                print(
                    f"progress {job_index}/{len(jobs)} games "
                    f"steps={steps} decisions={decisions} "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    elapsed = time.perf_counter() - started

    arrays = {
        field: np.concatenate(chunks) if chunks else np.empty(0)
        for field, chunks in buffers.items()
    }
    if np.any(arrays["top_index"] >= arrays["legal_actions"][:, None]):
        raise RuntimeError("首选动作索引超过合法动作数量")
    if any(len(chunks) == 0 for chunks in buffers.values()):
        raise RuntimeError("没有收集到诊断记录")
    if len(arrays["game_id"]) != decisions:
        raise RuntimeError("决策行数与记录的决策数量不一致")
    expected_games = len(jobs)
    if len(np.unique(arrays["game_id"])) != expected_games:
        raise RuntimeError("诊断对局覆盖不完整")
    cells = (
        arrays["players"].astype(np.int32) * len(ALL_EVENTS)
        + arrays["event_index"].astype(np.int32)
    )
    unique_cells = np.unique(cells)
    if len(unique_cells) != 63:
        raise RuntimeError("诊断没有覆盖 63 个人数×事件单元")
    for cell in unique_cells:
        if len(np.unique(arrays["game_id"][cells == cell])) != args.games_per_cell:
            raise RuntimeError("某个单元的对局数不正确")

    results = summarize_records(
        game_id=arrays["game_id"],
        players=arrays["players"],
        event_index=arrays["event_index"],
        phase=arrays["phase"],
        entropy=arrays["entropy"],
        top_probability=arrays["top_probability"],
        top_index=arrays["top_index"],
        tv=arrays["pair_tv"],
        different=arrays["pair_different"],
        model_names=names,
        pair_names=pair_names,
        phase_names=list(PHASES),
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )

    sha_after = [_sha256(ROOT / entry[1]) for entry in ROSTER]
    digest_after = [_parameters_digest(model) for model in models]
    if sha_after != sha_before or sha_after != [entry[2] for entry in ROSTER]:
        raise RuntimeError("诊断期间模型文件发生了变化")
    if digest_after != digest_before:
        raise RuntimeError("诊断期间模型参数发生了变化")

    np.savez_compressed(records_path, **arrays)
    summary = {
        "diagnostic": DIAGNOSTIC,
        "protocol": PROTOCOL,
        "created_unix": time.time(),
        "diagnostic_code_commit": code_commit(),
        "diagnostic_code_dirty": code_dirty(),
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "threads": args.threads,
        },
        "sampling": {
            "seed_text": args.seed_text,
            "base_seed": base_seed,
            "games_per_cell": args.games_per_cell,
            "players": list(range(2, 9)),
            "events": list(ALL_EVENTS),
            "cells": 63,
            "total_games": expected_games,
            "temperature": 1.0,
            "initial_hp": 150,
            "select_order": "random",
            "score_mode": "rank",
            "seat_policy": "all seats use reference r1-v5-balanced120",
            "game_seed_format": f"{args.seed_text}-p<players>-e<event>-r<replicate>",
        },
        "manifest": manifest,
        "integrity": {
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "parameters_digest_before": digest_before,
            "parameters_digest_after": digest_after,
            "files_unchanged": sha_after == sha_before,
            "parameters_unchanged": digest_after == digest_before,
            "checkpoint_written": False,
        },
        "actual": {
            **results["actual"],
            "steps": steps,
            "elapsed_seconds": elapsed,
            "legal_action_counts_min": int(arrays["legal_actions"].min()),
            "legal_action_counts_max": int(arrays["legal_actions"].max()),
        },
        "results": {
            "models": results["models"],
            "pairs": results["pairs"],
            "by_phase": results["by_phase"],
        },
        "bootstrap": results["bootstrap"],
    }
    _write_json(summary_path, summary)
    print(
        f"saved {summary_path} and {records_path} elapsed={elapsed:.1f}s; "
        "parameters_unchanged=true checkpoint_written=false",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
