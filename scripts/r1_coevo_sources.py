#!/usr/bin/env python3
"""Generate small exploratory multi-source probe pools for ADR-079 P0.

These states are for measuring the cold-start coverage idea only.  They are
not a representative sample of human players and do not train any model.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevolution import cell_ids  # noqa: E402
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
from ml.model import load_model, masked_log_softmax  # noqa: E402
from scripts.r1_coevo_p0 import (  # noqa: E402
    ROSTER,
    _base_seed,
    _parameters_digest,
    _sha256,
    _write_json,
)

MODEL_SOURCES = {
    "returnnorm120": "r1-v5-returnnorm120",
    "fromzero-v5-s1": "r1k-fromzero-v5-s1",
}


def _actions_from_indices(view: dict, actors: list[int], chosen: list[int]) -> list[dict]:
    actions: list[dict[str, int]] = []
    for actor, action_value in zip(actors, chosen):
        card_id, position = action_from_index(view, int(action_value))
        action: dict[str, int] = {"player": int(actor), "position": int(position)}
        if card_id:
            action["card"] = int(card_id)
        actions.append(action)
    return actions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", required=True, choices=("uniform_legal", "greedy", *MODEL_SOURCES)
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--games-per-cell", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / "panel.npz"
    summary_path = out_dir / "panel-summary.json"
    if not args.overwrite and (panel_path.exists() or summary_path.exists()):
        raise SystemExit(f"输出已存在；如要覆盖请加 --overwrite：{out_dir}")
    torch.set_num_threads(args.threads)
    model = None
    model_name = MODEL_SOURCES.get(args.source)
    model_digest_before = None
    model_sha = None
    if model_name is not None:
        entry = next(item for item in ROSTER if item[0] == model_name)
        path = ROOT / entry[1]
        model_sha = _sha256(path)
        if model_sha != entry[2]:
            raise SystemExit(f"来源模型 SHA 不匹配：{model_name}")
        model, _ = load_model(path)
        model = model.to("cpu").eval()
        model_digest_before = _parameters_digest(model)
    seed_text = f"r1-coevo-p0-source-{args.source}-v1"
    base_seed = _base_seed(seed_text)
    metadata: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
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
    decisions = 0
    game_id = 0
    for players in range(2, 9):
        for event_index, event in enumerate(ALL_EVENTS):
            for replicate in range(args.games_per_cell):
                rng = np.random.default_rng(np.random.SeedSequence([base_seed, game_id]))
                client = EngineClient()
                try:
                    game_seed = (
                        f"{seed_text}-p{players}-e{event}-r{replicate}"
                    )
                    response = client.call(
                        "new_game",
                        players=players,
                        event=event,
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
                            raise RuntimeError(f"来源对局超过5000步：game_id={game_id}")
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
                        if args.source == "uniform_legal":
                            chosen = [
                                int(rng.integers(count)) for count in counts
                            ]
                            actions = _actions_from_indices(view, actors, chosen)
                        elif args.source == "greedy":
                            bot_response = client.call(
                                "bot_actions",
                                state=state,
                                bots=["greedy"] * len(view["players"]),
                            )
                            actions = [
                                {
                                    "player": int(action["player"]),
                                    "card": int(action.get("card", 0)),
                                    "position": int(action["position"]),
                                }
                                for action in bot_response["actions"]
                            ]
                            if sorted(item["player"] for item in actions) != actors:
                                raise RuntimeError("贪心来源没有覆盖全部当前行动者")
                        else:
                            assert model is not None
                            with torch.inference_mode():
                                logits = model(
                                    torch.from_numpy(obs), torch.from_numpy(action_feat)
                                )[0]
                                probabilities = masked_log_softmax(
                                    logits, torch.from_numpy(counts)
                                ).exp().cpu().numpy()
                            chosen = [
                                int(rng.choice(len(row), p=row / row.sum()))
                                for row in probabilities
                            ]
                            actions = _actions_from_indices(view, actors, chosen)
                        game_phase = str(view["phase"])
                        game_round = int(view.get("round", 0) or 0)
                        player_total = len(view["players"])
                        response = client.call("step", state=state, actions=actions)
                        state = response["state"]
                        view = response["view"]
                        observations.append(obs)
                        action_features.append(action_feat)
                        actor_count = len(actors)
                        metadata["game_id"].append(
                            np.full(actor_count, game_id, dtype=np.int32)
                        )
                        metadata["players"].append(
                            np.full(actor_count, player_total, dtype=np.int8)
                        )
                        metadata["event_index"].append(
                            np.full(actor_count, event_index, dtype=np.int8)
                        )
                        metadata["phase"].append(
                            np.full(
                                actor_count,
                                PHASES.index(game_phase),
                                dtype=np.int8,
                            )
                        )
                        metadata["round"].append(
                            np.full(actor_count, game_round, dtype=np.int16)
                        )
                        metadata["actor"].append(np.asarray(actors, dtype=np.int8))
                        metadata["legal_actions"].append(counts.astype(np.int16))
                        steps += 1
                        decisions += actor_count
                        game_steps += 1
                finally:
                    client.close()
                if game_id == 0 or (game_id + 1) % 10 == 0 or game_id == 62:
                    print(
                        f"{args.source}: {game_id + 1}/63 games steps={steps} "
                        f"decisions={decisions} elapsed={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
                game_id += 1
    elapsed = time.perf_counter() - started
    arrays = {key: np.concatenate(chunks) for key, chunks in metadata.items()}
    arrays["action_counts"] = arrays["legal_actions"].astype(np.int64)
    arrays["observations"] = np.concatenate(observations)
    arrays["action_features"] = np.concatenate(action_features)
    if len(arrays["game_id"]) != decisions:
        raise RuntimeError("决策行数与计数不一致")
    if arrays["observations"].shape != (decisions, FEATURE_DIM_V5):
        raise RuntimeError(f"局面形状错误：{arrays['observations'].shape}")
    if arrays["action_features"].shape != (
        decisions,
        ACTION_DIM,
        ACTION_FEATURE_DIM,
    ):
        raise RuntimeError(f"行动特征形状错误：{arrays['action_features'].shape}")
    if len(np.unique(cell_ids(arrays["players"], arrays["event_index"]))) != 63:
        raise RuntimeError("来源面板未覆盖63单元")
    if not np.isfinite(arrays["observations"]).all():
        raise RuntimeError("局面特征出现非有限值")
    if not np.isfinite(arrays["action_features"]).all():
        raise RuntimeError("行动特征出现非有限值")
    if model is not None and _parameters_digest(model) != model_digest_before:
        raise RuntimeError("来源模型参数发生变化")
    temporary = out_dir / "panel.tmp.npz"
    np.savez(temporary, **arrays)
    temporary.replace(panel_path)
    summary = {
        "diagnostic": "r1-coevolution-p0-multisource-probe-pool",
        "source": args.source,
        "source_model": model_name,
        "source_model_sha256": model_sha,
        "seed_text": seed_text,
        "games_per_cell": args.games_per_cell,
        "games": game_id,
        "cells": 63,
        "steps": steps,
        "decisions": decisions,
        "elapsed_seconds": elapsed,
        "panel_sha256": _sha256(panel_path),
        "panel_bytes": panel_path.stat().st_size,
        "checkpoint_written": False,
        "exploratory": True,
        "note": "Small state-coverage prototype, not a representative player distribution.",
    }
    _write_json(summary_path, summary)
    print(f"saved {panel_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
