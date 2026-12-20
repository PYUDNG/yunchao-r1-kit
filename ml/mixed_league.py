"""Mixed-seat league rollouts for the ADR-078 coevolution pilot.

Only the focal learner contributes PPO samples.  Other seats are filled by
frozen population members, cycling through distinct opponents within each game.
This is deliberately separate from the legacy homogeneous-opponent league.
"""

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


def mixed_seat_assignment(
    players: int, opponent_count: int, rng: np.random.Generator
) -> tuple[int, list[int]]:
    """Returns learner seat and one opponent index per non-learner seat.

    Opponents are drawn as shuffled cycles: three-player games with at least two
    available opponents necessarily contain two distinct opponents, while
    eight-player games balance all available opponents as evenly as possible.
    """
    if players < 2 or opponent_count < 1:
        raise ValueError("人数至少为2且对手数至少为1")
    learner_seat = int(rng.integers(0, players))
    non_learner = [seat for seat in range(players) if seat != learner_seat]
    cycle: list[int] = []
    while len(cycle) < len(non_learner):
        cycle.extend(int(value) for value in rng.permutation(opponent_count))
    return learner_seat, cycle[: len(non_learner)]


def collect_mixed_league(
    client: EngineClient,
    model: PolicyValueNet,
    opponent_models: list[PolicyValueNet],
    rng: np.random.Generator,
    *,
    games: int,
    player_choices: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8),
    max_steps: int = 5000,
    temperature: float = 1.0,
    seed_prefix: str = "mixed",
    event_choices: tuple[str, ...] = ("none",),
    normalize_returns_by_player_count: bool = False,
    gae_lambda: float | None = None,
    gae_gamma: float = 1.0,
    diagnostic_records: list[dict[str, Any]] | None = None,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """Collects learner trajectories in heterogeneous frozen-population tables."""
    if games < 1 or not opponent_models:
        raise ValueError("games 与对手模型列表必须非空")
    device = next(model.parameters()).device
    for opponent in opponent_models:
        if opponent.config.action_dim != model.config.action_dim:
            raise ValueError("对手行动空间与学习模型不一致")
        if opponent.config.feature_version != model.config.feature_version:
            raise ValueError("对手特征版本与学习模型不一致")
        if next(opponent.parameters()).device.type != "cpu":
            raise ValueError("探索性混合联赛只支持CPU冻结对手")
    feature_version = model.config.feature_version
    observations_buffer: list[np.ndarray] = []
    action_feature_buffer: list[np.ndarray] = []
    action_buffer: list[np.ndarray] = []
    count_buffer: list[np.ndarray] = []
    log_prob_buffer: list[np.ndarray] = []
    value_buffer: list[np.ndarray] = []
    return_buffer: list[np.ndarray] = []
    advantage_buffer: list[np.ndarray] = []
    length_buffer: list[np.ndarray] = []
    actual_return_buffer: list[np.ndarray] = []
    was_training = model.training
    model.eval()
    opponent_states = [opponent.training for opponent in opponent_models]
    for opponent in opponent_models:
        opponent.eval()
    total_steps = 0
    event_counts: dict[str, int] = {}
    opponent_seat_counts = [0 for _ in opponent_models]
    mixed_tables = 0
    try:
        with torch.no_grad():
            for game_index in range(games):
                players = int(player_choices[int(rng.integers(0, len(player_choices)))])
                event = choose_event(rng, event_choices)
                learner_seat, seat_opponents = mixed_seat_assignment(
                    players, len(opponent_models), rng
                )
                assignment = [-1] * players
                for seat, opponent_index in zip(
                    [seat for seat in range(players) if seat != learner_seat],
                    seat_opponents,
                ):
                    assignment[seat] = opponent_index
                    opponent_seat_counts[opponent_index] += 1
                if len(set(seat_opponents)) >= 2:
                    mixed_tables += 1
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
                learner_obs: list[np.ndarray] = []
                learner_action_features: list[np.ndarray] = []
                learner_actions: list[int] = []
                learner_counts: list[int] = []
                learner_log_probs: list[float] = []
                learner_values: list[float] = []
                per_player: dict[int, dict[str, Any]] = {}
                if diagnostic_records is not None:
                    per_player[learner_seat] = new_player_record(diagnostic=True)
                steps = 0
                while not view["game_over"]:
                    if steps >= max_steps:
                        raise RuntimeError(f"混合联赛对局超过最大步数 {max_steps}")
                    actors = actors_for(view)
                    if not actors:
                        raise RuntimeError(f"阶段没有行动者：{view['phase']}")
                    analysis = client.call("analyze_all", state=state)
                    candidates = {
                        int(result["player"]): result["candidates"]
                        for result in analysis["results"]
                    }
                    actions_by_player: dict[int, dict[str, int]] = {}
                    learner_actors = [
                        actor for actor in actors if assignment[actor] == -1
                    ]
                    if learner_actors:
                        obs = torch.from_numpy(
                            np.stack(
                                [
                                    encode_view(
                                        view,
                                        actor,
                                        feature_version=feature_version,
                                    )
                                    for actor in learner_actors
                                ]
                            ).astype(np.float32)
                        )
                        action_features = torch.from_numpy(
                            np.stack(
                                [
                                    build_action_features(view, candidates[actor])
                                    for actor in learner_actors
                                ]
                            ).astype(np.float32)
                        )
                        counts = torch.full(
                            (len(learner_actors),),
                            action_count(view),
                            dtype=torch.int64,
                        )
                        logits, values = model(obs, action_features)
                        log_probs = masked_log_softmax(
                            logits / temperature, counts
                        )
                        distribution = torch.distributions.Categorical(logits=log_probs)
                        sampled = distribution.sample()
                        sampled_log_probs = distribution.log_prob(sampled)
                        for index, actor in enumerate(learner_actors):
                            action_value = int(sampled[index].item())
                            card_id, position = action_from_index(view, action_value)
                            action = {"player": int(actor), "position": int(position)}
                            if card_id:
                                action["card"] = int(card_id)
                            actions_by_player[int(actor)] = action
                            learner_obs.append(obs[index].cpu().numpy())
                            learner_action_features.append(
                                action_features[index].cpu().numpy()
                            )
                            learner_actions.append(action_value)
                            learner_counts.append(int(counts[index]))
                            learner_log_probs.append(
                                float(sampled_log_probs[index].cpu().item())
                            )
                            learner_values.append(float(values[index].cpu().item()))
                            if diagnostic_records is not None:
                                record = per_player[learner_seat]
                                record["observations"].append(
                                    learner_obs[-1]
                                )
                                record["action_features"].append(
                                    learner_action_features[-1]
                                )
                                record["actions"].append(action_value)
                                record["action_counts"].append(int(counts[index]))
                                record["log_probs"].append(learner_log_probs[-1])
                                record["values"].append(learner_values[-1])
                                append_decision_context(record, view)
                    for opponent_index, opponent_model in enumerate(opponent_models):
                        opponent_actors = [
                            actor for actor in actors if assignment[actor] == opponent_index
                        ]
                        if not opponent_actors:
                            continue
                        obs = torch.from_numpy(
                            np.stack(
                                [
                                    encode_view(
                                        view,
                                        actor,
                                        feature_version=feature_version,
                                    )
                                    for actor in opponent_actors
                                ]
                            ).astype(np.float32)
                        )
                        action_features = torch.from_numpy(
                            np.stack(
                                [
                                    build_action_features(view, candidates[actor])
                                    for actor in opponent_actors
                                ]
                            ).astype(np.float32)
                        )
                        counts = torch.full(
                            (len(opponent_actors),),
                            action_count(view),
                            dtype=torch.int64,
                        )
                        logits, _ = opponent_model(obs, action_features)
                        selected = masked_log_softmax(logits, counts).argmax(dim=-1)
                        for index, actor in enumerate(opponent_actors):
                            action_value = int(selected[index].item())
                            card_id, position = action_from_index(view, action_value)
                            action = {"player": int(actor), "position": int(position)}
                            if card_id:
                                action["card"] = int(card_id)
                            actions_by_player[int(actor)] = action
                    response = client.call(
                        "step",
                        state=state,
                        actions=[actions_by_player[int(actor)] for actor in actors],
                    )
                    state = response["state"]
                    view = response["view"]
                    steps += 1
                total_steps += steps
                rank_rewards = terminal_rank_rewards(
                    view,
                    normalize_by_player_count=normalize_returns_by_player_count,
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
                if learner_obs:
                    reward = np.float32(rank_rewards[learner_seat])
                    observations_buffer.append(
                        np.stack(learner_obs).astype(np.float32)
                    )
                    action_feature_buffer.append(
                        np.stack(learner_action_features).astype(np.float32)
                    )
                    action_buffer.append(np.asarray(learner_actions, dtype=np.int64))
                    count_buffer.append(np.asarray(learner_counts, dtype=np.int64))
                    log_prob_buffer.append(
                        np.asarray(learner_log_probs, dtype=np.float32)
                    )
                    value_buffer.append(np.asarray(learner_values, dtype=np.float32))
                    targets, advantages = trajectory_targets(
                        learner_values,
                        float(reward),
                        gae_lambda=gae_lambda,
                        gamma=gae_gamma,
                    )
                    return_buffer.append(targets)
                    advantage_buffer.append(advantages)
                    length_buffer.append(
                        np.asarray([len(learner_actions)], dtype=np.int64)
                    )
                    actual_return_buffer.append(
                        np.full(len(learner_actions), reward, dtype=np.float32)
                    )
    finally:
        model.train(was_training)
        for opponent, was_training_state in zip(opponent_models, opponent_states):
            opponent.train(was_training_state)
    if not observations_buffer:
        raise RuntimeError("混合联赛没有产生学习样本")
    old_values = np.concatenate(value_buffer)
    returns = np.concatenate(return_buffer)
    actual_returns = np.concatenate(actual_return_buffer)
    batch = RolloutBatch(
        observations=np.concatenate(observations_buffer).astype(np.float32),
        action_features=np.concatenate(action_feature_buffer).astype(np.float32),
        actions=np.concatenate(action_buffer),
        action_counts=np.concatenate(count_buffer),
        old_log_probs=np.concatenate(log_prob_buffer),
        old_values=old_values,
        returns=returns,
        advantages=np.concatenate(advantage_buffer),
        trajectory_lengths=np.concatenate(length_buffer),
    )
    return batch, {
        "games": games,
        "samples": int(len(batch.actions)),
        "average_steps": total_steps / games,
        "mean_return": float(np.mean(actual_returns)),
        "events": event_counts,
        "mixed_tables": mixed_tables,
        "opponent_seat_counts": opponent_seat_counts,
    }
