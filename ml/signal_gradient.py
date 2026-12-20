"""Read-only gradient geometry and short critic-only counterfactual probes."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from .model import PolicyValueNet, masked_log_softmax
from .ppo import ppo_update
from .rollout import RolloutBatch


def _flat_unused_to_zero(gradients: tuple[torch.Tensor | None, ...]) -> torch.Tensor:
    pieces = [
        gradient.detach().reshape(-1)
        if gradient is not None
        else torch.zeros(0)
        for gradient in gradients
    ]
    return torch.cat(pieces) if pieces else torch.zeros(0)


def _norm(vector: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(vector).item())


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float | None:
    denominator = _norm(first) * _norm(second)
    if denominator <= 1e-30:
        return None
    return float(torch.dot(first, second).item() / denominator)


def compute_shared_trunk_gradients(
    model: PolicyValueNet,
    batch: RolloutBatch,
    *,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
) -> dict[str, Any]:
    """Computes policy/value gradients on the shared encoder without stepping."""
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("梯度探测只支持 CPU 模型")
    was_training = model.training
    model.eval()
    observations = torch.from_numpy(batch.observations)
    action_features = torch.from_numpy(batch.action_features)
    actions = torch.from_numpy(batch.actions)
    action_counts = torch.from_numpy(batch.action_counts)
    old_log_probs = torch.from_numpy(batch.old_log_probs)
    returns = torch.from_numpy(batch.returns)
    advantages = batch.advantages.astype(np.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
    advantage_tensor = torch.from_numpy(advantages)
    try:
        logits, values = model(observations, action_features)
        log_probs_all = masked_log_softmax(logits, action_counts)
        new_log_probs = log_probs_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        ratios = torch.exp(new_log_probs - old_log_probs)
        surrogate = torch.minimum(
            ratios * advantage_tensor,
            torch.clamp(ratios, 1.0 - 0.2, 1.0 + 0.2) * advantage_tensor,
        )
        policy_loss = -surrogate.mean()
        value_loss = torch.nn.functional.mse_loss(values, returns)
        probabilities = log_probs_all.exp()
        entropy = -(probabilities * log_probs_all).sum(dim=-1).mean()
        trunk = list(model.trunk.parameters())
        policy_grads = torch.autograd.grad(
            policy_loss, trunk, retain_graph=True, allow_unused=True
        )
        entropy_grads = torch.autograd.grad(
            entropy, trunk, retain_graph=True, allow_unused=True
        )
        value_grads = torch.autograd.grad(value_loss, trunk, allow_unused=True)
        policy_vector = _flat_unused_to_zero(policy_grads)
        entropy_vector = _flat_unused_to_zero(entropy_grads)
        actor_vector = policy_vector - entropy_coef * entropy_vector
        value_vector = value_coef * _flat_unused_to_zero(value_grads)
        actor_norm = _norm(actor_vector)
        value_norm = _norm(value_vector)
        per_parameter: list[dict[str, Any]] = []
        for (name, _), policy_grad, entropy_grad, value_grad in zip(
            model.trunk.named_parameters(), policy_grads, entropy_grads, value_grads
        ):
            if policy_grad is None or entropy_grad is None or value_grad is None:
                continue
            actor_grad = policy_grad - entropy_coef * entropy_grad
            weighted_value_grad = value_coef * value_grad
            per_parameter.append(
                {
                    "name": name,
                    "shape": list(policy_grad.shape),
                    "actor_gradient_norm": _norm(actor_grad.reshape(-1)),
                    "value_gradient_norm": _norm(weighted_value_grad.reshape(-1)),
                    "cosine": _cosine(actor_grad.reshape(-1), weighted_value_grad.reshape(-1)),
                }
            )
        return {
            "policy_surrogate_loss": float(policy_loss.detach().item()),
            "value_loss_unweighted": float(value_loss.detach().item()),
            "entropy": float(entropy.detach().item()),
            "advantage_mean_normalized": float(advantages.mean()),
            "advantage_std_normalized": float(advantages.std()),
            "actor_gradient_l2": actor_norm,
            "policy_gradient_l2": _norm(policy_vector),
            "weighted_entropy_gradient_l2": float(abs(entropy_coef) * _norm(entropy_vector)),
            "value_gradient_unweighted_l2": _norm(_flat_unused_to_zero(value_grads)),
            "weighted_value_gradient_l2": value_norm,
            "value_to_actor_gradient_norm_ratio": (
                value_norm / actor_norm if actor_norm > 1e-30 else None
            ),
            "weighted_value_gradient_share": (
                value_norm / (actor_norm + value_norm)
                if actor_norm + value_norm > 1e-30
                else None
            ),
            "cosine_actor_vs_weighted_value": _cosine(actor_vector, value_vector),
            "per_parameter": per_parameter,
        }
    finally:
        model.train(was_training)


def _evaluate_snapshot(
    model: PolicyValueNet,
    batch: RolloutBatch,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Returns policy probabilities and value readouts on a fixed batch."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            observations = torch.from_numpy(batch.observations)
            action_features = torch.from_numpy(batch.action_features)
            action_counts = torch.from_numpy(batch.action_counts)
            returns = torch.from_numpy(batch.returns).double()
            logits, values = model(observations, action_features)
            log_probs = masked_log_softmax(logits / temperature, action_counts)
            probabilities = log_probs.exp()
            masked_logits = logits.masked_fill(
                ~(
                    torch.arange(logits.shape[-1]).unsqueeze(0)
                    < action_counts.unsqueeze(1)
                ),
                -1.0e9,
            )
            argmax = masked_logits.argmax(dim=-1)
            predicted = values.detach().double()
            residual = returns - predicted
            centered = returns - returns.mean()
            ev = 1.0 - float(torch.dot(residual, residual).item()) / float(
                torch.dot(centered, centered).item()
            )
            return {
                "probabilities": probabilities.cpu(),
                "argmax": argmax.cpu(),
                "value_mse": float(torch.mean(residual * residual).item()),
                "value_mae": float(torch.mean(residual.abs()).item()),
                "value_bias_actual_minus_predicted": float(residual.mean().item()),
                "value_explained_variance": ev,
                "value_mean": float(predicted.mean().item()),
                "actual_mean": float(returns.mean().item()),
            }
    finally:
        model.train(was_training)


def _policy_drift(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    first = before["probabilities"]
    second = after["probabilities"]
    total_variation = 0.5 * (first - second).abs().sum(dim=-1)
    first_log = first.clamp_min(1.0e-30).log()
    second_log = second.clamp_min(1.0e-30).log()
    kl = (first * (first_log - second_log)).sum(dim=-1).clamp_min(0.0)
    return {
        "mean_total_variation": float(total_variation.mean().item()),
        "median_total_variation": float(total_variation.median().item()),
        "p90_total_variation": float(torch.quantile(total_variation, 0.9).item()),
        "max_total_variation": float(total_variation.max().item()),
        "argmax_change_fraction": float(
            (before["argmax"] != after["argmax"]).float().mean().item()
        ),
        "mean_kl_original_to_updated": float(kl.mean().item()),
    }


def _evaluation_readout(snapshot: dict[str, Any]) -> dict[str, float]:
    return {
        key: snapshot[key]
        for key in (
            "value_mse",
            "value_mae",
            "value_bias_actual_minus_predicted",
            "value_explained_variance",
            "value_mean",
            "actual_mean",
        )
    }


def run_counterfactual_probes(
    model: PolicyValueNet,
    train_batch: RolloutBatch,
    evaluation_batch: RolloutBatch,
    *,
    seed: int,
    learning_rate: float = 1.0e-4,
    epochs: int = 3,
    minibatch_size: int = 256,
    value_coef: float = 0.5,
    max_grad_norm: float = 0.5,
) -> dict[str, Any]:
    """Short in-memory value-only and full-PPO updates on separate clones."""
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("反事实探测只支持 CPU 模型")
    original_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    baseline = _evaluate_snapshot(model, evaluation_batch)

    value_model = copy.deepcopy(model).cpu().train()
    observations = torch.from_numpy(train_batch.observations)
    returns = torch.from_numpy(train_batch.returns)
    optimizer = torch.optim.Adam(value_model.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    epoch_losses: list[float] = []
    for _ in range(epochs):
        permutation = torch.randperm(len(train_batch.actions), generator=generator)
        weighted_loss_sum = 0.0
        updates = 0
        for start in range(0, len(permutation), minibatch_size):
            indices = permutation[start : start + minibatch_size]
            values = value_model.state_value(observations[indices])
            loss = value_coef * torch.nn.functional.mse_loss(values, returns[indices])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(value_model.parameters(), max_grad_norm)
            optimizer.step()
            weighted_loss_sum += float(loss.detach().item())
            updates += 1
        epoch_losses.append(weighted_loss_sum / max(updates, 1))
    value_after = _evaluate_snapshot(value_model, evaluation_batch)

    full_model = copy.deepcopy(model).cpu()
    full_optimizer = torch.optim.Adam(full_model.parameters(), lr=learning_rate)
    full_metrics = ppo_update(
        full_model,
        full_optimizer,
        train_batch,
        epochs=epochs,
        minibatch_size=minibatch_size,
        rng=np.random.default_rng(int(seed) + 1),
    )
    full_after = _evaluate_snapshot(full_model, evaluation_batch)

    unchanged = all(
        torch.equal(value, original_state[key])
        for key, value in model.state_dict().items()
    )
    return {
        "probe_protocol": {
            "train_decisions": int(len(train_batch.actions)),
            "evaluation_decisions": int(len(evaluation_batch.actions)),
            "optimizer": "fresh Adam for each clone (not the checkpoint's resumed Adam state)",
            "learning_rate": learning_rate,
            "epochs": epochs,
            "minibatch_size": minibatch_size,
            "value_coef": value_coef,
            "max_grad_norm": max_grad_norm,
            "value_only_updates_trunk_and_value_head": True,
        },
        "original_model_unchanged": unchanged,
        "evaluation_baseline": _evaluation_readout(baseline),
        "value_only": {
            "epoch_weighted_training_value_loss": epoch_losses,
            "evaluation": _evaluation_readout(value_after),
            "policy_drift_from_original": _policy_drift(baseline, value_after),
        },
        "full_ppo_reference_fresh_adam": {
            "training_metrics": full_metrics,
            "evaluation": _evaluation_readout(full_after),
            "policy_drift_from_original": _policy_drift(baseline, full_after),
        },
    }
