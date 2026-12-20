"""On-policy model rollouts against baseline opponents."""

from __future__ import annotations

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
from .rollout import RolloutBatch, terminal_rank_rewards
from .signal_records import (
    append_decision_context,
    append_game_diagnostics,
    new_player_record,
)


def _seat_controllers(
    players: int,
    model_seats: int,
    opponent: str,
    rng: np.random.Generator,
) -> list[str]:
    base = ["model"] * model_seats + [opponent] * (players - model_seats)
    order = rng.permutation(players)
    return [base[int(index)] for index in order]


def collect_league(
    client: EngineClient,
    model: PolicyValueNet,
    rng: np.random.Generator,
    *,
    games: int,
    player_choices: tuple[int, ...] = (2, 4, 5),
    opponents: tuple[str, ...] = ("greedy", "random", "timeout"),
    model_seats: int = 1,
    max_steps: int = 5000,
    temperature: float = 1.0,
    seed_prefix: str = "league",
    event_choices: tuple[str, ...] = ("none",),
    diagnostic_records: list[dict[str, Any]] | None = None,
    normalize_returns_by_player_count: bool = False,
    gae_lambda: float | None = None,
    gae_gamma: float = 1.0,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """Collects on-policy model decisions against baseline-controlled seats."""
    if games < 1:
        raise ValueError("games 必须为正数")
    if model_seats < 1:
        raise ValueError("model_seats 至少为 1")
    if not opponents:
        raise ValueError("至少需要一个基线对手")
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
                if players <= model_seats:
                    raise ValueError(
                        f"{players} 人局无法给模型分配 {model_seats} 个座位并保留对手"
                    )
                opponent = opponents[int(rng.integers(0, len(opponents)))]
                seat_controllers = _seat_controllers(players, model_seats, opponent, rng)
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
                    if seat_controllers[int(player["id"])] == "model"
                }
                steps = 0
                while not view["game_over"]:
                    if steps >= max_steps:
                        raise RuntimeError(f"联赛对局超过最大步数 {max_steps}")
                    actors = actors_for(view)
                    if not actors:
                        raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
                    model_actors = [
                        actor for actor in actors if seat_controllers[actor] == "model"
                    ]
                    actions_by_player: dict[int, dict[str, int]] = {}
                    if model_actors:
                        analysis = client.call("analyze_all", state=state)
                        analysis_by_player = {
                            int(result["player"]): result["candidates"]
                            for result in analysis["results"]
                        }
                        observations = np.stack(
                            [
                                encode_view(
                                    view,
                                    actor,
                                    feature_version=feature_version,
                                )
                                for actor in model_actors
                            ]
                        )
                        action_features = np.stack(
                            [
                                build_action_features(
                                    view, analysis_by_player[actor]
                                )
                                for actor in model_actors
                            ]
                        )
                        counts = np.full(
                            len(model_actors), action_count(view), dtype=np.int64
                        )
                        tensor_obs = torch.from_numpy(observations).to(device)
                        tensor_action_features = torch.from_numpy(action_features).to(device)
                        tensor_counts = torch.from_numpy(counts).to(device)
                        logits, values = model(tensor_obs, tensor_action_features)
                        log_probs = masked_log_softmax(
                            logits / temperature, tensor_counts
                        )
                        distribution = torch.distributions.Categorical(logits=log_probs)
                        sampled = distribution.sample()
                        sampled_log_probs = distribution.log_prob(sampled)
                        for index, actor in enumerate(model_actors):
                            action_value = int(sampled[index].item())
                            card_id, position = action_from_index(view, action_value)
                            action = {"player": actor, "position": position}
                            if card_id:
                                action["card"] = card_id
                            actions_by_player[actor] = action
                            record = per_player[actor]
                            record["observations"].append(observations[index])
                            record["action_features"].append(action_features[index])
                            record["actions"].append(action_value)
                            record["action_counts"].append(int(counts[index]))
                            record["log_probs"].append(
                                float(sampled_log_probs[index].detach().cpu().item())
                            )
                            record["values"].append(
                                float(values[index].detach().cpu().item())
                            )
                            append_decision_context(record, view)
                    if len(actions_by_player) < len(actors):
                        bots = [
                            "timeout" if controller == "model" else controller
                            for controller in seat_controllers
                        ]
                        bot_response = client.call(
                            "bot_actions", state=state, bots=bots
                        )
                        for action in bot_response["actions"]:
                            actor = int(action["player"])
                            if actor not in actions_by_player:
                                actions_by_player[actor] = action
                    actions = [actions_by_player[actor] for actor in actors]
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
                    count_batches.append(
                        np.asarray(record["action_counts"], dtype=np.int64)
                    )
                    log_prob_batches.append(
                        np.asarray(record["log_probs"], dtype=np.float32)
                    )
                    value_batches.append(
                        np.asarray(record["values"], dtype=np.float32)
                    )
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
        raise RuntimeError("联赛没有产生任何模型训练样本")
    old_values = np.concatenate(value_batches)
    returns = np.concatenate(return_batches)
    actual_returns = np.concatenate(actual_return_batches)
    batch = RolloutBatch(
        observations=np.concatenate(obs_batches, axis=0),
        action_features=np.concatenate(action_feature_batches, axis=0),
        actions=np.concatenate(action_batches),
        action_counts=np.concatenate(count_batches),
        old_log_probs=np.concatenate(log_prob_batches),
        old_values=old_values,
        returns=returns,
        advantages=np.concatenate(advantage_batches),
        trajectory_lengths=np.concatenate(length_batches),
    )
    return batch, {
        "games": games,
        "samples": int(len(batch.actions)),
        "average_steps": total_steps / games,
        "mean_return": float(np.mean(actual_returns)),
        "events": event_counts,
    }


def collect_checkpoint_league(
    client: EngineClient,
    model: PolicyValueNet,
    opponent_model: PolicyValueNet,
    rng: np.random.Generator,
    *,
    games: int,
    player_choices: tuple[int, ...] = (2, 4, 5),
    model_seats: int = 1,
    max_steps: int = 5000,
    temperature: float = 1.0,
    seed_prefix: str = "checkpoint-league",
    event_choices: tuple[str, ...] = ("none",),
    diagnostic_records: list[dict[str, Any]] | None = None,
    normalize_returns_by_player_count: bool = False,
    gae_lambda: float | None = None,
    gae_gamma: float = 1.0,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """Collects learner trajectories against a frozen checkpoint opponent.

    The opponent fills the non-learner seats and plays deterministically with
    argmax.  Only the learner's seats contribute samples, so the checkpoint
    supplies training signal without changing the PPO update.
    """
    if games < 1:
        raise ValueError("games 必须为正数")
    if model_seats < 1:
        raise ValueError("model_seats 至少为 1")
    device = next(model.parameters()).device
    opponent_device = next(opponent_model.parameters()).device
    expected_action_count = model.config.action_dim
    if opponent_model.config.action_dim != expected_action_count:
        raise ValueError("对手检查点的行动空间与训练模型不一致")
    feature_version = model.config.feature_version
    opponent_feature_version = opponent_model.config.feature_version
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
    opponent_was_training = opponent_model.training
    model.eval()
    opponent_model.eval()
    total_steps = 0
    event_counts: dict[str, int] = {}
    try:
        with torch.no_grad():
            for game_index in range(games):
                players = int(player_choices[int(rng.integers(0, len(player_choices)))])
                if players <= model_seats:
                    raise ValueError(
                        f"{players} 人局无法给模型分配 {model_seats} 个座位并保留对手"
                    )
                event = choose_event(rng, event_choices)
                seat_controllers = _seat_controllers(
                    players, model_seats, "checkpoint", rng
                )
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
                    if seat_controllers[int(player["id"])] == "model"
                }
                steps = 0
                while not view["game_over"]:
                    if steps >= max_steps:
                        raise RuntimeError(f"检查点联赛对局超过最大步数 {max_steps}")
                    actors = actors_for(view)
                    if not actors:
                        raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
                    learner_actors = [
                        actor for actor in actors if seat_controllers[actor] == "model"
                    ]
                    opponent_actors = [
                        actor
                        for actor in actors
                        if seat_controllers[actor] == "checkpoint"
                    ]
                    analysis = client.call("analyze_all", state=state)
                    analysis_by_player = {
                        int(result["player"]): result["candidates"]
                        for result in analysis["results"]
                    }
                    actions_by_player: dict[int, dict[str, int]] = {}
                    if learner_actors:
                        observations = np.stack(
                            [
                                encode_view(
                                    view,
                                    actor,
                                    feature_version=feature_version,
                                )
                                for actor in learner_actors
                            ]
                        )
                        action_features = np.stack(
                            [
                                build_action_features(
                                    view, analysis_by_player[actor]
                                )
                                for actor in learner_actors
                            ]
                        )
                        counts = np.full(
                            len(learner_actors), action_count(view), dtype=np.int64
                        )
                        tensor_obs = torch.from_numpy(observations).to(device)
                        tensor_action_features = torch.from_numpy(action_features).to(device)
                        tensor_counts = torch.from_numpy(counts).to(device)
                        logits, values = model(tensor_obs, tensor_action_features)
                        log_probs = masked_log_softmax(
                            logits / temperature, tensor_counts
                        )
                        distribution = torch.distributions.Categorical(logits=log_probs)
                        sampled = distribution.sample()
                        sampled_log_probs = distribution.log_prob(sampled)
                        for index, actor in enumerate(learner_actors):
                            action_value = int(sampled[index].item())
                            card_id, position = action_from_index(view, action_value)
                            action = {"player": actor, "position": position}
                            if card_id:
                                action["card"] = card_id
                            actions_by_player[actor] = action
                            record = per_player[actor]
                            record["observations"].append(observations[index])
                            record["action_features"].append(action_features[index])
                            record["actions"].append(action_value)
                            record["action_counts"].append(int(counts[index]))
                            record["log_probs"].append(
                                float(sampled_log_probs[index].detach().cpu().item())
                            )
                            record["values"].append(
                                float(values[index].detach().cpu().item())
                            )
                            append_decision_context(record, view)
                    if opponent_actors:
                        observations = np.stack(
                            [
                                encode_view(
                                    view,
                                    actor,
                                    feature_version=opponent_feature_version,
                                )
                                for actor in opponent_actors
                            ]
                        )
                        action_features = np.stack(
                            [
                                build_action_features(
                                    view, analysis_by_player[actor]
                                )
                                for actor in opponent_actors
                            ]
                        )
                        counts = np.full(
                            len(opponent_actors), action_count(view), dtype=np.int64
                        )
                        logits, _ = opponent_model(
                            torch.from_numpy(observations).to(opponent_device),
                            torch.from_numpy(action_features).to(opponent_device),
                        )
                        masked = masked_log_softmax(
                            logits, torch.from_numpy(counts).to(opponent_device)
                        )
                        selected = masked.argmax(dim=-1)
                        for index, actor in enumerate(opponent_actors):
                            action_value = int(selected[index].detach().cpu().item())
                            card_id, position = action_from_index(view, action_value)
                            action = {"player": actor, "position": position}
                            if card_id:
                                action["card"] = card_id
                            actions_by_player[actor] = action
                    actions = [actions_by_player[actor] for actor in actors]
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
                    count_batches.append(
                        np.asarray(record["action_counts"], dtype=np.int64)
                    )
                    log_prob_batches.append(
                        np.asarray(record["log_probs"], dtype=np.float32)
                    )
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
        opponent_model.train(opponent_was_training)

    if not obs_batches:
        raise RuntimeError("检查点联赛没有产生任何模型训练样本")
    old_values = np.concatenate(value_batches)
    returns = np.concatenate(return_batches)
    actual_returns = np.concatenate(actual_return_batches)
    batch = RolloutBatch(
        observations=np.concatenate(obs_batches, axis=0),
        action_features=np.concatenate(action_feature_batches, axis=0),
        actions=np.concatenate(action_batches),
        action_counts=np.concatenate(count_batches),
        old_log_probs=np.concatenate(log_prob_batches),
        old_values=old_values,
        returns=returns,
        advantages=np.concatenate(advantage_batches),
        trajectory_lengths=np.concatenate(length_batches),
    )
    return batch, {
        "games": games,
        "samples": int(len(batch.actions)),
        "average_steps": total_steps / games,
        "mean_return": float(np.mean(actual_returns)),
        "events": event_counts,
    }
