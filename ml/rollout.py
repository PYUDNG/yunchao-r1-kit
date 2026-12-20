"""Self-play rollouts collected through the C++ rule engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .credit_assignment import trajectory_targets
from .engine import EngineClient
from .features import (
    action_count,
    action_from_index,
    actors_for,
    build_action_features,
    encode_view,
)
from .games import choose_event, event_label
from .model import PolicyValueNet, masked_log_softmax
from .signal_records import (
    append_decision_context,
    append_game_diagnostics,
    new_player_record,
)


@dataclass
class RolloutBatch:
    observations: np.ndarray
    action_features: np.ndarray
    actions: np.ndarray
    action_counts: np.ndarray
    old_log_probs: np.ndarray
    old_values: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray
    # One entry per contiguous player-game trajectory in the flattened arrays.
    # Optional so existing hand-built test batches and callers remain valid.
    trajectory_lengths: np.ndarray | None = None


def terminal_rank_rewards(
    view: dict[str, Any],
    *,
    normalize_by_player_count: bool = False,
) -> dict[int, float]:
    """Returns each player's terminal rank score as a training return.

    The legacy scale is ``rank_score / 100``.  The optional per-player scale
    divides that value by ``players - 1``, matching the evaluation score.
    """
    player_count = len(view["players"])
    if normalize_by_player_count:
        if player_count < 2:
            raise ValueError("按人数归一化回报至少需要 2 名玩家")
        scale = 100.0 * (player_count - 1)
    else:
        scale = 100.0
    return {
        int(player["id"]): float(player["rank_score"]) / scale
        for player in view["players"]
    }


def merge_batches(batches: list[RolloutBatch]) -> RolloutBatch:
    """Concatenates on-policy batches collected with the same model version."""
    if not batches:
        raise ValueError("没有可合并的训练批次")
    old_values = np.concatenate([batch.old_values for batch in batches])
    returns = np.concatenate([batch.returns for batch in batches])
    advantages = np.concatenate([batch.advantages for batch in batches])
    lengths = [batch.trajectory_lengths for batch in batches]
    if all(item is None for item in lengths):
        trajectory_lengths = None
    elif any(item is None for item in lengths):
        raise ValueError("批次混合了带与不带玩家—对局边界的记录")
    else:
        trajectory_lengths = np.concatenate(
            [np.asarray(item, dtype=np.int64) for item in lengths]
        )
    return RolloutBatch(
        observations=np.concatenate([batch.observations for batch in batches], axis=0),
        action_features=np.concatenate(
            [batch.action_features for batch in batches], axis=0
        ),
        actions=np.concatenate([batch.actions for batch in batches]),
        action_counts=np.concatenate([batch.action_counts for batch in batches]),
        old_log_probs=np.concatenate([batch.old_log_probs for batch in batches]),
        old_values=old_values,
        returns=returns,
        advantages=advantages,
        trajectory_lengths=trajectory_lengths,
    )


def collect_selfplay(
    client: EngineClient,
    model: PolicyValueNet,
    rng: np.random.Generator,
    *,
    games: int,
    player_choices: tuple[int, ...] = (2, 4, 5),
    max_steps: int = 5000,
    temperature: float = 1.0,
    seed_prefix: str = "sp",
    event_choices: tuple[str, ...] = ("none",),
    diagnostic_records: list[dict[str, Any]] | None = None,
    normalize_returns_by_player_count: bool = False,
    gae_lambda: float | None = None,
    gae_gamma: float = 1.0,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """Collects complete games in which the model controls every seat."""
    if games < 1:
        raise ValueError("games 必须为正数")
    if temperature <= 0:
        raise ValueError("temperature 必须为正数")
    device = next(model.parameters()).device
    feature_version = model.config.feature_version
    obs_batches: list[np.ndarray] = []
    action_feature_batches: list[np.ndarray] = []
    action_batches: list[np.ndarray] = []
    count_batches: list[np.ndarray] = []
    log_prob_batches: list[np.ndarray] = []
    value_batches: list[np.ndarray] = []
    return_batches: list[np.ndarray] = []
    advantage_batches: list[np.ndarray] = []
    length_batches: list[np.ndarray] = []
    actual_return_batches: list[np.ndarray] = []

    was_training = model.training
    model.eval()
    total_steps = 0
    event_counts: dict[str, int] = {}
    try:
        with torch.no_grad():
            for game_index in range(games):
                players = int(player_choices[int(rng.integers(0, len(player_choices)))])
                event = choose_event(rng, event_choices)
                seed = f"{seed_prefix}-{int(rng.integers(0, 2**31 - 1))}-{game_index}"
                response = client.call(
                    "new_game",
                    players=players,
                    event=event,
                    initial_hp=150,
                    select_order="random",
                    score_mode="rank",
                    seed=seed,
                )
                state = response["state"]
                view = response["view"]
                resolved_event = event_label(view)
                event_counts[resolved_event] = event_counts.get(resolved_event, 0) + 1
                per_player: dict[int, dict[str, Any]] = {
                    int(player["id"]): new_player_record(
                        diagnostic=diagnostic_records is not None
                    )
                    for player in view["players"]
                }
                steps = 0
                while not view["game_over"]:
                    if steps >= max_steps:
                        raise RuntimeError(f"自博弈对局超过最大步数 {max_steps}")
                    actors = actors_for(view)
                    if not actors:
                        raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
                    analysis = client.call("analyze_all", state=state)
                    analysis_by_player = {
                        int(result["player"]): result["candidates"]
                        for result in analysis["results"]
                    }
                    observations = np.stack(
                        [
                            encode_view(view, player, feature_version=feature_version)
                            for player in actors
                        ]
                    )
                    action_features = np.stack(
                        [
                            build_action_features(view, analysis_by_player[player])
                            for player in actors
                        ]
                    )
                    counts = np.full(len(actors), action_count(view), dtype=np.int64)
                    tensor_obs = torch.from_numpy(observations).to(device)
                    tensor_action_features = torch.from_numpy(action_features).to(device)
                    tensor_counts = torch.from_numpy(counts).to(device)
                    logits, values = model(tensor_obs, tensor_action_features)
                    log_probs = masked_log_softmax(logits / temperature, tensor_counts)
                    distribution = torch.distributions.Categorical(logits=log_probs)
                    sampled = distribution.sample()
                    sampled_log_probs = distribution.log_prob(sampled)

                    actions: list[dict[str, int]] = []
                    for actor_index, player in enumerate(actors):
                        action_value = int(sampled[actor_index].item())
                        card_id, position = action_from_index(view, action_value)
                        action: dict[str, int] = {"player": player, "position": position}
                        if card_id:
                            action["card"] = card_id
                        actions.append(action)
                        record = per_player[player]
                        record["observations"].append(observations[actor_index])
                        record["action_features"].append(action_features[actor_index])
                        record["actions"].append(action_value)
                        record["action_counts"].append(int(counts[actor_index]))
                        record["log_probs"].append(
                            float(sampled_log_probs[actor_index].detach().cpu().item())
                        )
                        record["values"].append(
                            float(values[actor_index].detach().cpu().item())
                        )
                        append_decision_context(record, view)

                    response = client.call("step", state=state, actions=actions)
                    state = response["state"]
                    view = response["view"]
                    steps += 1
                total_steps += steps

                rank_rewards = terminal_rank_rewards(
                    view,
                    normalize_by_player_count=normalize_returns_by_player_count,
                )
                for player, record in per_player.items():
                    if not record["observations"]:
                        continue
                    count = len(record["observations"])
                    reward = np.float32(rank_rewards[player])
                    obs_batches.append(np.stack(record["observations"]).astype(np.float32))
                    action_feature_batches.append(
                        np.stack(record["action_features"]).astype(np.float32)
                    )
                    action_batches.append(np.asarray(record["actions"], dtype=np.int64))
                    count_batches.append(np.asarray(record["action_counts"], dtype=np.int64))
                    log_prob_batches.append(np.asarray(record["log_probs"], dtype=np.float32))
                    value_batches.append(np.asarray(record["values"], dtype=np.float32))
                    targets, advantages = trajectory_targets(
                        record["values"],
                        float(reward),
                        gae_lambda=gae_lambda,
                        gamma=gae_gamma,
                    )
                    return_batches.append(targets)
                    advantage_batches.append(advantages)
                    length_batches.append(np.asarray([count], dtype=np.int64))
                    actual_return_batches.append(
                        np.full(count, reward, dtype=np.float32)
                    )
                append_game_diagnostics(
                    diagnostic_records,
                    per_player,
                    game_index=game_index,
                    seed=seed,
                    players=players,
                    event=resolved_event,
                    rewards=rank_rewards,
                    steps=steps,
                )
    finally:
        model.train(was_training)

    if not obs_batches:
        raise RuntimeError("自博弈没有产生任何训练样本")
    observations = np.concatenate(obs_batches, axis=0)
    old_values = np.concatenate(value_batches)
    returns = np.concatenate(return_batches)
    actual_returns = np.concatenate(actual_return_batches)
    batch = RolloutBatch(
        observations=observations,
        action_features=np.concatenate(action_feature_batches, axis=0),
        actions=np.concatenate(action_batches),
        action_counts=np.concatenate(count_batches),
        old_log_probs=np.concatenate(log_prob_batches),
        old_values=old_values,
        returns=returns,
        advantages=np.concatenate(advantage_batches),
        trajectory_lengths=np.concatenate(length_batches),
    )
    stats = {
        "games": games,
        "samples": int(len(batch.actions)),
        "average_steps": total_steps / games,
        "mean_return": float(np.mean(actual_returns)),
        "events": event_counts,
    }
    return batch, stats
