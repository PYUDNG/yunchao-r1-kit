"""Optional behavior-cloning warm start from the engine's greedy baseline.

This is only an initialization aid for the first M1 checkpoint.  The subsequent
learning loop is PPO on self-play/league games.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .engine import EngineClient
from .features import (
    FEATURE_VERSION,
    action_count,
    actors_for,
    build_action_features,
    encode_view,
)
from .games import choose_event, event_label
from .model import PolicyValueNet, masked_log_softmax


@dataclass
class ImitationBatch:
    observations: np.ndarray
    action_features: np.ndarray
    actions: np.ndarray
    action_counts: np.ndarray
    returns: np.ndarray


def collect_imitation(
    client: EngineClient,
    rng: np.random.Generator,
    *,
    games: int,
    player_choices: tuple[int, ...] = (2, 4, 5),
    teacher: str = "greedy",
    max_steps: int = 5000,
    seed_prefix: str = "imitation",
    event_choices: tuple[str, ...] = ("none",),
    feature_version: int = FEATURE_VERSION,
) -> tuple[ImitationBatch, dict[str, Any]]:
    """Plays teacher-vs-teacher games and records public states with teacher moves."""
    if games < 1:
        raise ValueError("games 必须为正数")
    observations: list[np.ndarray] = []
    action_features: list[np.ndarray] = []
    actions: list[int] = []
    counts: list[int] = []
    returns: list[float] = []
    total_steps = 0
    event_counts: dict[str, int] = {}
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
        per_player: dict[int, list[tuple[np.ndarray, np.ndarray, int, int]]] = {
            int(player["id"]): [] for player in view["players"]
        }
        steps = 0
        while not view["game_over"]:
            if steps >= max_steps:
                raise RuntimeError(f"模仿对局超过最大步数 {max_steps}")
            actors = actors_for(view)
            if not actors:
                raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
            teacher_response = client.call(
                "bot_actions",
                state=state,
                bots=[teacher] * players,
            )
            teacher_actions = {
                int(action["player"]): action for action in teacher_response["actions"]
            }
            analysis = client.call("analyze_all", state=state)
            analysis_by_player = {
                int(result["player"]): result["candidates"]
                for result in analysis["results"]
            }
            stage_actions: list[dict[str, int]] = []
            stage_count = action_count(view)
            for actor in actors:
                action = teacher_actions[actor]
                position = int(action["position"])
                if view["phase"] == "selection":
                    index = (int(action["card"]) - 1) * 20 + position
                else:
                    index = position
                if not 0 <= index < stage_count:
                    raise RuntimeError(f"教师行动越界：{index} >= {stage_count}")
                per_player[actor].append(
                    (
                        encode_view(view, actor, feature_version=feature_version),
                        build_action_features(view, analysis_by_player[actor]),
                        index,
                        stage_count,
                    )
                )
                stage_actions.append(action)
            response = client.call("step", state=state, actions=stage_actions)
            state = response["state"]
            view = response["view"]
            steps += 1
        total_steps += steps
        rank_rewards = {
            int(player["id"]): float(player["rank_score"]) / 100.0
            for player in view["players"]
        }
        for player, samples in per_player.items():
            for observation, features, action, count in samples:
                observations.append(observation)
                action_features.append(features)
                actions.append(action)
                counts.append(count)
                returns.append(rank_rewards[player])
    if not observations:
        raise RuntimeError("模仿数据为空")
    batch = ImitationBatch(
        observations=np.stack(observations).astype(np.float32),
        action_features=np.stack(action_features).astype(np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        action_counts=np.asarray(counts, dtype=np.int64),
        returns=np.asarray(returns, dtype=np.float32),
    )
    return batch, {
        "games": games,
        "samples": len(actions),
        "average_steps": total_steps / games,
        "events": event_counts,
    }


def imitation_update(
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    batch: ImitationBatch,
    *,
    epochs: int = 2,
    minibatch_size: int = 256,
    value_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Trains the policy by cross-entropy toward teacher actions."""
    device = next(model.parameters()).device
    observations = torch.from_numpy(batch.observations).to(device)
    action_features = torch.from_numpy(batch.action_features).to(device)
    actions = torch.from_numpy(batch.actions).to(device)
    counts = torch.from_numpy(batch.action_counts).to(device)
    returns = torch.from_numpy(batch.returns).to(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(
        int(rng.integers(0, 2**31 - 1)) if rng is not None else 0
    )
    totals = {"cross_entropy": 0.0, "accuracy": 0.0, "value_loss": 0.0, "updates": 0.0}
    model.train()
    for _ in range(epochs):
        permutation = torch.randperm(len(batch.actions), generator=generator)
        for start in range(0, len(permutation), minibatch_size):
            indices = permutation[start : start + minibatch_size].to(device)
            logits, values = model(observations[indices], action_features[indices])
            log_probs = masked_log_softmax(logits, counts[indices])
            chosen = log_probs.gather(1, actions[indices].unsqueeze(1)).squeeze(1)
            cross_entropy = -chosen.mean()
            value_loss = torch.nn.functional.mse_loss(values, returns[indices])
            loss = cross_entropy + value_coef * value_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            accuracy = (log_probs.argmax(dim=-1) == actions[indices]).float().mean()
            totals["cross_entropy"] += float(cross_entropy.detach().cpu().item())
            totals["accuracy"] += float(accuracy.detach().cpu().item())
            totals["value_loss"] += float(value_loss.detach().cpu().item())
            totals["updates"] += 1.0
    updates = totals.pop("updates")
    if updates:
        for key in totals:
            totals[key] /= updates
    model.eval()
    return totals
