"""Search-branch value-training tools for the M3 training pilot.

The pilot keeps the policy network and feature encoder from ``m2-v5-ppo2``
frozen and changes only the final linear value head.  Training examples are
search-shaped branches: from a self-play root, force one of the policy's top
candidate actions, sample the other actors (and the rest of a selection
round), then continue with the direct policy to the terminal result.  The
leaf state is labelled with that final rank score.

The C++ engine remains the only rule judge.  This module never changes the
default fast path or promotes a checkpoint automatically.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .analysis import ModelAnalyzer
from .calibration import calibration_metrics
from .features import (
    EVENT_KEYS,
    action_count,
    action_from_index,
    action_index,
    actors_for,
    encode_view,
)
from .games import event_label
from .model import PolicyValueNet

DATA_KEYS = (
    "observations",
    "returns",
    "leaf_ids",
    "dead_totals",
    "players",
    "events",
    "phases",
    "candidate_slots",
)


@dataclass(frozen=True)
class BranchDataConfig:
    """One player-count/event group of search-branch data."""

    players: int = 4
    event: str = "none"
    games: int = 16
    roots_per_game: int = 3
    candidates_per_root: int = 2
    seed_base: str = "m3-branch"
    initial_hp: int = 150
    max_steps: int = 5000

    def validate(self) -> None:
        if self.players < 2 or self.players > 8:
            raise ValueError("players 必须在 2~8 之间")
        if self.event not in EVENT_KEYS:
            raise ValueError(f"不支持的已结算事件：{self.event!r}")
        if self.games < 1:
            raise ValueError("games 必须为正整数")
        if self.roots_per_game < 1:
            raise ValueError("roots_per_game 必须为正整数")
        if self.candidates_per_root < 1:
            raise ValueError("candidates_per_root 必须为正整数")
        if self.initial_hp < 1:
            raise ValueError("initial_hp 必须为正整数")
        if self.max_steps < 1:
            raise ValueError("max_steps 必须为正整数")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _seed_from_text(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _legal_probabilities(probabilities: np.ndarray, count: int) -> np.ndarray:
    legal = np.asarray(probabilities[:count], dtype=np.float64)
    total = float(legal.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(count, 1.0 / count, dtype=np.float64)
    return legal / total


def _sample_action_index(
    rng: np.random.Generator,
    probabilities: np.ndarray,
    count: int,
) -> int:
    return int(rng.choice(count, p=_legal_probabilities(probabilities, count)))


def _action_from_value(
    view: dict[str, Any],
    player: int,
    value: int,
) -> dict[str, int]:
    card_id, position = action_from_index(view, value)
    action = {"player": int(player), "position": int(position)}
    if card_id:
        action["card"] = int(card_id)
    return action


def _candidate_action(
    view: dict[str, Any],
    player: int,
    candidate: dict[str, Any],
) -> dict[str, int]:
    action = {
        "player": int(player),
        "position": int(candidate["position"]),
    }
    if view["phase"] == "selection":
        action["card"] = int(candidate.get("card_id", 0))
    return action


def _candidate_index(view: dict[str, Any], candidate: dict[str, Any]) -> int:
    return action_index(
        view,
        int(candidate.get("card_id", 0)),
        int(candidate["position"]),
    )


def _top_candidates(
    view: dict[str, Any],
    candidates: list[dict[str, Any]],
    probabilities: np.ndarray,
    limit: int,
) -> list[dict[str, Any]]:
    ordered = sorted(
        candidates,
        key=lambda item: (
            -float(probabilities[_candidate_index(view, item)]),
            _candidate_index(view, item),
        ),
    )
    return ordered[: max(1, int(limit))]


def _direct_action(
    analyzer: ModelAnalyzer,
    view: dict[str, Any],
    player: int,
    candidates: list[dict[str, Any]],
) -> dict[str, int]:
    probabilities, _ = analyzer.score(view, player, candidates)
    count = action_count(view)
    index = int(np.argmax(probabilities[:count]))
    return _action_from_value(view, player, index)


def _candidate_map(client: Any, state: str) -> dict[int, list[dict[str, Any]]]:
    analysis = client.call("analyze_all", state=state)
    return {
        int(result["player"]): list(result.get("candidates", []))
        for result in analysis.get("results", [])
    }


def _direct_step(
    client: Any,
    analyzer: ModelAnalyzer,
    state: str,
    view: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    if view["phase"] == "selection":
        actor = int(view.get("selection_current", -1))
        if actor < 0:
            raise RuntimeError("选秀阶段没有当前玩家")
        analysis = client.call("analyze", state=state, player=actor, limit=180)
        action = _direct_action(
            analyzer,
            view,
            actor,
            list(analysis.get("candidates", [])),
        )
        response = client.call("step", state=state, actions=[action])
    else:
        actors = actors_for(view)
        if not actors:
            raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
        by_player = _candidate_map(client, state)
        actions: list[dict[str, int]] = []
        for actor in actors:
            candidates = by_player.get(actor)
            if not candidates:
                raise RuntimeError(f"引擎没有返回玩家 {actor + 1} 的候选行动")
            actions.append(_direct_action(analyzer, view, actor, candidates))
        response = client.call("step", state=state, actions=actions)
    return response["state"], response["view"]


def _rollout_direct(
    client: Any,
    analyzer: ModelAnalyzer,
    state: str,
    view: dict[str, Any],
    *,
    max_steps: int,
) -> tuple[str, dict[str, Any], int]:
    steps = 0
    while not view.get("game_over"):
        if steps >= max_steps:
            raise RuntimeError(f"直接策略推演超过最大步数 {max_steps}")
        state, view = _direct_step(client, analyzer, state, view)
        steps += 1
    return state, view, steps


def _finish_selection_round(
    client: Any,
    analyzer: ModelAnalyzer,
    state: str,
    view: dict[str, Any],
    rng: np.random.Generator,
    *,
    max_steps: int,
) -> tuple[str, dict[str, Any], int]:
    """Samples the remaining selection picks, mirroring M3 selection search."""
    steps = 0
    while not view.get("game_over") and view.get("phase") == "selection":
        if steps >= max_steps:
            raise RuntimeError(f"选秀推演超过最大步数 {max_steps}")
        actor = int(view.get("selection_current", -1))
        if actor < 0:
            raise RuntimeError("选秀阶段没有当前玩家")
        analysis = client.call("analyze", state=state, player=actor, limit=180)
        candidates = list(analysis.get("candidates", []))
        if not candidates:
            raise RuntimeError("选秀阶段没有候选行动")
        probabilities, _ = analyzer.score(view, actor, candidates)
        index = _sample_action_index(rng, probabilities, action_count(view))
        action = _action_from_value(view, actor, index)
        response = client.call("step", state=state, actions=[action])
        state = response["state"]
        view = response["view"]
        steps += 1
    return state, view, steps


def _branch_leaves(
    client: Any,
    analyzer: ModelAnalyzer,
    state: str,
    view: dict[str, Any],
    config: BranchDataConfig,
    rng: np.random.Generator,
) -> list[tuple[str, dict[str, Any], int]]:
    """Returns ``(state, view, candidate_slot)`` leaves for one root."""
    phase = str(view["phase"])
    if phase == "selection":
        target = int(view.get("selection_current", -1))
        if target < 0:
            return []
        analysis = client.call("analyze", state=state, player=target, limit=180)
        candidates = list(analysis.get("candidates", []))
        if not candidates:
            return []
        probabilities, _ = analyzer.score(view, target, candidates)
        selected = _top_candidates(
            view,
            candidates,
            probabilities,
            config.candidates_per_root,
        )
        leaves: list[tuple[str, dict[str, Any], int]] = []
        for slot, candidate in enumerate(selected):
            response = client.call(
                "step",
                state=state,
                actions=[_candidate_action(view, target, candidate)],
            )
            leaf_state = response["state"]
            leaf_view = response["view"]
            leaf_state, leaf_view, _ = _finish_selection_round(
                client,
                analyzer,
                leaf_state,
                leaf_view,
                rng,
                max_steps=config.max_steps,
            )
            leaves.append((leaf_state, leaf_view, slot))
        return leaves

    actors = actors_for(view)
    if not actors:
        return []
    by_player = _candidate_map(client, state)
    target = int(rng.choice(actors))
    target_candidates = by_player.get(target)
    if not target_candidates:
        return []
    target_probabilities, _ = analyzer.score(view, target, target_candidates)
    selected = _top_candidates(
        view,
        target_candidates,
        target_probabilities,
        config.candidates_per_root,
    )

    sampled_opponents: dict[int, dict[str, int]] = {}
    count = action_count(view)
    for actor in actors:
        if actor == target:
            continue
        candidates = by_player.get(actor)
        if not candidates:
            raise RuntimeError(f"引擎没有返回玩家 {actor + 1} 的候选行动")
        probabilities, _ = analyzer.score(view, actor, candidates)
        index = _sample_action_index(rng, probabilities, count)
        sampled_opponents[actor] = _action_from_value(view, actor, index)

    leaves = []
    for slot, candidate in enumerate(selected):
        actions: list[dict[str, int]] = []
        for actor in actors:
            if actor == target:
                actions.append(_candidate_action(view, target, candidate))
            else:
                actions.append(sampled_opponents[actor])
        response = client.call("step", state=state, actions=actions)
        leaves.append((response["state"], response["view"], slot))
    return leaves


def _capture_direct_game(
    client: Any,
    analyzer: ModelAnalyzer,
    config: BranchDataConfig,
    seed: str,
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, Any]]:
    """Plays a direct-policy game and reservoir-samples root states."""
    response = client.call(
        "new_game",
        players=config.players,
        event=config.event,
        initial_hp=config.initial_hp,
        select_order="random",
        score_mode="rank",
        seed=seed,
    )
    state = response["state"]
    view = response["view"]
    root_rng = np.random.default_rng(_seed_from_text(f"{seed}:roots"))
    roots: list[tuple[str, dict[str, Any]]] = []
    seen = 0
    steps = 0
    while not view.get("game_over"):
        if steps >= config.max_steps:
            raise RuntimeError(f"自博弈对局超过最大步数 {config.max_steps}")
        seen += 1
        if len(roots) < config.roots_per_game:
            roots.append((state, view))
        else:
            slot = int(root_rng.integers(0, seen))
            if slot < config.roots_per_game:
                roots[slot] = (state, view)
        state, view = _direct_step(client, analyzer, state, view)
        steps += 1
    return roots, {"steps": steps, "decision_states": seen}


def collect_branch_group(
    client: Any,
    analyzer: ModelAnalyzer,
    config: BranchDataConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Collects terminal-labelled search-branch leaves for one group."""
    config.validate()
    feature_version = int(analyzer.model.config.feature_version)
    started = time.perf_counter()
    observations: list[np.ndarray] = []
    returns: list[float] = []
    leaf_ids: list[int] = []
    dead_totals: list[float] = []
    players: list[int] = []
    events: list[str] = []
    phases: list[str] = []
    candidate_slots: list[int] = []
    stats = {
        "players": int(config.players),
        "event": config.event,
        "games": int(config.games),
        "roots_used": 0,
        "branches": 0,
        "leaves": 0,
        "samples": 0,
        "skipped_terminal_leaves": 0,
        "rollout_steps": 0,
        "game_steps": 0,
    }
    next_leaf_id = 0
    for game_index in range(config.games):
        seed = (
            f"{config.seed_base}-p{config.players}-{config.event}-{game_index}"
        )
        roots, game_stats = _capture_direct_game(client, analyzer, config, seed)
        stats["game_steps"] += int(game_stats["steps"])
        stats["roots_used"] += len(roots)
        for root_index, (root_state, root_view) in enumerate(roots):
            branch_rng = np.random.default_rng(
                _seed_from_text(f"{seed}:branch:{root_index}")
            )
            leaves = _branch_leaves(
                client,
                analyzer,
                root_state,
                root_view,
                config,
                branch_rng,
            )
            stats["branches"] += len(leaves)
            for leaf_state, leaf_view, candidate_slot in leaves:
                if leaf_view.get("game_over"):
                    stats["skipped_terminal_leaves"] += 1
                    continue
                final_state, final_view, rollout_steps = _rollout_direct(
                    client,
                    analyzer,
                    leaf_state,
                    leaf_view,
                    max_steps=config.max_steps,
                )
                del final_state
                stats["rollout_steps"] += int(rollout_steps)
                final_scores = {
                    int(player["id"]): float(player.get("rank_score", 0.0))
                    for player in final_view.get("players", [])
                }
                leaf_players = list(leaf_view.get("players", []))
                dead_total = sum(
                    float(player.get("rank_score", 0.0))
                    for player in leaf_players
                    if not player.get("alive")
                )
                alive = [
                    int(player["id"]) for player in leaf_players if player.get("alive")
                ]
                if not alive:
                    stats["skipped_terminal_leaves"] += 1
                    continue
                for player in alive:
                    observations.append(
                        encode_view(
                            leaf_view,
                            player,
                            feature_version=feature_version,
                        )
                    )
                    returns.append(final_scores[player] / 100.0)
                    leaf_ids.append(next_leaf_id)
                    dead_totals.append(float(dead_total))
                    players.append(int(config.players))
                    events.append(event_label(leaf_view))
                    phases.append(str(leaf_view["phase"]))
                    candidate_slots.append(int(candidate_slot))
                next_leaf_id += 1
                stats["leaves"] += 1
                stats["samples"] += len(alive)
    if not observations:
        raise RuntimeError("搜索分支数据没有产生任何样本")
    data = {
        "observations": np.stack(observations).astype(np.float32),
        "returns": np.asarray(returns, dtype=np.float32),
        "leaf_ids": np.asarray(leaf_ids, dtype=np.int64),
        "dead_totals": np.asarray(dead_totals, dtype=np.float32),
        "players": np.asarray(players, dtype=np.int32),
        "events": np.asarray(events, dtype=np.str_),
        "phases": np.asarray(phases, dtype=np.str_),
        "candidate_slots": np.asarray(candidate_slots, dtype=np.int8),
    }
    stats["average_branches_per_root"] = (
        stats["branches"] / stats["roots_used"] if stats["roots_used"] else 0.0
    )
    stats["average_rollout_steps"] = (
        stats["rollout_steps"] / stats["leaves"] if stats["leaves"] else 0.0
    )
    stats["feature_version"] = feature_version
    stats["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
    return data, stats


def save_branch_dataset(
    path: Path | str,
    data: dict[str, np.ndarray],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    missing = [key for key in DATA_KEYS if key not in data]
    if missing:
        raise ValueError(f"数据缺少字段：{', '.join(missing)}")
    np.savez_compressed(target, **{key: data[key] for key in DATA_KEYS})


def load_branch_dataset(path: Path | str) -> dict[str, np.ndarray]:
    target = Path(path)
    with np.load(target, allow_pickle=False) as archive:
        data = {key: np.asarray(archive[key]) for key in archive.files}
    missing = [key for key in DATA_KEYS if key not in data]
    if missing:
        raise ValueError(f"数据文件 {target} 缺少字段：{', '.join(missing)}")
    return data


def load_branch_directory(path: Path | str) -> tuple[dict[str, np.ndarray], list[Path]]:
    directory = Path(path)
    files = sorted(directory.glob("*.npz"))
    if not files:
        raise ValueError(f"目录中没有搜索分支数据：{directory}")
    parts = [load_branch_dataset(file) for file in files]
    merged: dict[str, list[np.ndarray]] = {key: [] for key in DATA_KEYS}
    leaf_offset = 0
    for data in parts:
        leaf_ids = np.asarray(data["leaf_ids"], dtype=np.int64)
        shifted = leaf_ids + leaf_offset
        if len(leaf_ids):
            leaf_offset += int(leaf_ids.max()) + 1
        for key in DATA_KEYS:
            merged[key].append(shifted if key == "leaf_ids" else data[key])
    return (
        {
            key: np.concatenate(items, axis=0)
            for key, items in merged.items()
        },
        files,
    )


def normalized_value_predictions(
    raw_values: np.ndarray,
    leaf_ids: np.ndarray,
    dead_totals: np.ndarray,
) -> np.ndarray:
    """Makes each leaf's alive-player values sum to minus the dead total."""
    raw = np.asarray(raw_values, dtype=np.float64)
    leaves = np.asarray(leaf_ids, dtype=np.int64)
    dead = np.asarray(dead_totals, dtype=np.float64)
    if not (len(raw) == len(leaves) == len(dead)):
        raise ValueError("原始值、leaf_ids 和 dead_totals 长度不一致")
    unique, inverse = np.unique(leaves, return_inverse=True)
    sums = np.bincount(inverse, weights=raw, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    dead_by_leaf = np.zeros(len(unique), dtype=np.float64)
    for index, value in zip(inverse, dead):
        dead_by_leaf[index] = value
    shift = -(dead_by_leaf + sums) / np.maximum(counts, 1)
    return raw + shift[inverse]


def _raw_values(model: PolicyValueNet, observations: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    tensor = torch.from_numpy(np.asarray(observations, dtype=np.float32)).to(device)
    with torch.no_grad():
        hidden = model.trunk(tensor)
        values = model.value(hidden).squeeze(-1)
    return values.detach().cpu().numpy().astype(np.float64)


def _group_labels(data: dict[str, np.ndarray]) -> list[str]:
    players = np.asarray(data["players"], dtype=np.int64)
    events = np.asarray(data["events"]).astype(str)
    return [f"{int(player)}:{event}" for player, event in zip(players, events)]


def _metrics_for_pairs(
    predicted: np.ndarray,
    actual: np.ndarray,
) -> dict[str, Any]:
    return calibration_metrics(
        [(float(left), float(right)) for left, right in zip(predicted, actual)]
    )


def evaluate_value_on_data(
    model: PolicyValueNet,
    data: dict[str, np.ndarray],
) -> dict[str, Any]:
    raw_points = _raw_values(model, data["observations"]) * 100.0
    dead_totals = np.asarray(data["dead_totals"], dtype=np.float64)
    leaf_ids = np.asarray(data["leaf_ids"], dtype=np.int64)
    normalized = normalized_value_predictions(raw_points, leaf_ids, dead_totals)
    actual = np.asarray(data["returns"], dtype=np.float64) * 100.0
    labels = np.asarray(_group_labels(data), dtype=object)
    groups: list[dict[str, Any]] = []
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        players_text, event = str(label).split(":", 1)
        groups.append(
            {
                "players": int(players_text),
                "event": event,
                "samples": int(mask.sum()),
                "leaves": int(len(np.unique(leaf_ids[mask]))),
                "raw": _metrics_for_pairs(raw_points[mask], actual[mask]),
                "normalized": _metrics_for_pairs(
                    normalized[mask],
                    actual[mask],
                ),
            }
        )
    return {
        "samples": int(len(actual)),
        "leaves": int(len(np.unique(leaf_ids))),
        "raw": _metrics_for_pairs(raw_points, actual),
        "normalized": _metrics_for_pairs(normalized, actual),
        "groups": groups,
    }


def _sample_weights(
    data: dict[str, np.ndarray],
    *,
    group_balanced: bool,
) -> np.ndarray:
    count = len(data["returns"])
    if not group_balanced:
        return np.ones(count, dtype=np.float32)
    labels = np.asarray(_group_labels(data), dtype=object)
    unique, inverse = np.unique(labels, return_inverse=True)
    group_counts = np.bincount(inverse, minlength=len(unique))
    weights = np.asarray(
        [
            count / (len(unique) * group_counts[int(group)])
            for group in inverse
        ],
        dtype=np.float32,
    )
    return weights / float(weights.mean())


def train_value_head(
    model: PolicyValueNet,
    train_data: dict[str, np.ndarray],
    validation_data: dict[str, np.ndarray],
    *,
    epochs: int = 20,
    learning_rate: float = 3.0e-3,
    batch_size: int = 256,
    seed: int = 20261218,
    group_balanced: bool = True,
    weight_decay: float = 0.0,
    early_stopping_patience: int = 5,
) -> dict[str, Any]:
    """Trains only the final value layer on frozen network features."""
    if epochs < 1:
        raise ValueError("epochs 必须为正整数")
    if batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate 必须为正数")
    if early_stopping_patience < 1:
        raise ValueError("early_stopping_patience 必须为正整数")
    train_returns = np.asarray(train_data["returns"], dtype=np.float32)
    val_returns = np.asarray(validation_data["returns"], dtype=np.float32)
    if len(train_returns) == 0 or len(val_returns) == 0:
        raise ValueError("训练集和验证集都不能为空")

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    model.eval()
    baseline_metrics = evaluate_value_on_data(model, validation_data)
    original_non_value = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if not key.startswith("value.")
    }
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.value.parameters():
        parameter.requires_grad = True

    with torch.no_grad():
        train_hidden = model.trunk(
            torch.from_numpy(
                np.asarray(train_data["observations"], dtype=np.float32)
            ).to(device)
        )
        val_hidden = model.trunk(
            torch.from_numpy(
                np.asarray(validation_data["observations"], dtype=np.float32)
            ).to(device)
        )
    train_targets = torch.from_numpy(train_returns).to(device)
    val_leaf_ids = np.asarray(validation_data["leaf_ids"], dtype=np.int64)
    val_dead_totals = np.asarray(validation_data["dead_totals"], dtype=np.float64)
    val_actual_points = val_returns.astype(np.float64) * 100.0
    train_weights = _sample_weights(
        train_data,
        group_balanced=group_balanced,
    )
    weight_tensor = torch.from_numpy(train_weights).to(device)
    optimizer = torch.optim.Adam(
        model.value.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    best_mae = float("inf")
    best_epoch = 0
    best_value_state: dict[str, torch.Tensor] | None = None
    patience = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.value.train()
        permutation = np_rng.permutation(len(train_returns))
        batch_losses: list[float] = []
        for start in range(0, len(permutation), batch_size):
            indices = torch.from_numpy(
                permutation[start : start + batch_size].astype(np.int64)
            ).to(device)
            values = model.value(train_hidden[indices]).squeeze(-1)
            errors = values - train_targets[indices]
            loss = torch.mean(weight_tensor[indices] * errors.pow(2))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu().item()))
        model.value.eval()
        with torch.no_grad():
            val_raw = model.value(val_hidden).squeeze(-1).cpu().numpy()
        val_raw_points = val_raw.astype(np.float64) * 100.0
        val_normalized = normalized_value_predictions(
            val_raw_points,
            val_leaf_ids,
            val_dead_totals,
        )
        val_norm_mae = float(np.mean(np.abs(val_normalized - val_actual_points)))
        val_raw_mae = float(np.mean(np.abs(val_raw_points - val_actual_points)))
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(batch_losses)),
                "val_normalized_mae": val_norm_mae,
                "val_raw_mae": val_raw_mae,
            }
        )
        if val_norm_mae < best_mae:
            best_mae = val_norm_mae
            best_epoch = epoch
            best_value_state = {
                key: value.detach().clone()
                for key, value in model.value.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= early_stopping_patience:
                break
    if best_value_state is None:
        raise RuntimeError("价值头训练没有产生有效结果")
    model.value.load_state_dict(best_value_state)
    model.eval()
    for key, value in original_non_value.items():
        if not torch.equal(model.state_dict()[key].detach(), value):
            raise RuntimeError(f"价值头训练意外修改了非价值参数：{key}")
    final_metrics = evaluate_value_on_data(model, validation_data)
    return {
        "config": {
            "epochs": int(epochs),
            "learning_rate": float(learning_rate),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "group_balanced": bool(group_balanced),
            "weight_decay": float(weight_decay),
            "early_stopping_patience": int(early_stopping_patience),
        },
        "train_samples": int(len(train_returns)),
        "train_leaves": int(len(np.unique(train_data["leaf_ids"]))),
        "validation_samples": int(len(val_returns)),
        "validation_leaves": int(len(np.unique(val_leaf_ids))),
        "best_epoch": int(best_epoch),
        "best_validation_normalized_mae": float(best_mae),
        "baseline": baseline_metrics,
        "final": final_metrics,
        "history": history,
        "policy_unchanged": True,
        "trained_parameters": "value.weight,value.bias",
    }
