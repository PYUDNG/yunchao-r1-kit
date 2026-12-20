"""PPO update for the shared policy/value network."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .model import PolicyValueNet, masked_log_softmax
from .rollout import RolloutBatch


def _parameter_groups(
    model: PolicyValueNet,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    if not model.config.separate_value_encoder:
        raise ValueError("只有独立价值编码器模型可以拆分梯度组")
    value_parameters = [
        *model.value_trunk.parameters(),
        *model.value.parameters(),
    ]
    value_ids = {id(parameter) for parameter in value_parameters}
    policy_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in value_ids
    ]
    if len(policy_parameters) + len(value_parameters) != len(list(model.parameters())):
        raise ValueError("策略与价值参数分组存在重复或遗漏")
    return policy_parameters, value_parameters


def ppo_update(
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    *,
    epochs: int = 4,
    minibatch_size: int = 256,
    clip_ratio: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Runs clipped policy-gradient updates on one collected batch."""
    if len(batch.observations) == 0:
        raise ValueError("训练批次为空")
    device = next(model.parameters()).device
    observations = torch.from_numpy(batch.observations).to(device)
    action_features = torch.from_numpy(batch.action_features).to(device)
    actions = torch.from_numpy(batch.actions).to(device)
    action_counts = torch.from_numpy(batch.action_counts).to(device)
    old_log_probs = torch.from_numpy(batch.old_log_probs).to(device)
    returns = torch.from_numpy(batch.returns).to(device)
    advantages = batch.advantages.astype(np.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
    advantages_tensor = torch.from_numpy(advantages).to(device)
    generator = torch.Generator(device="cpu")
    if rng is not None:
        generator.manual_seed(int(rng.integers(0, 2**31 - 1)))
    else:
        generator.manual_seed(0)

    metrics = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clip_fraction": 0.0,
        "updates": 0.0,
    }
    if model.config.separate_value_encoder:
        metrics["policy_grad_norm"] = 0.0
        metrics["value_grad_norm"] = 0.0
    model.train()
    for _ in range(epochs):
        permutation = torch.randperm(len(batch.observations), generator=generator)
        for start in range(0, len(permutation), minibatch_size):
            indices = permutation[start : start + minibatch_size].to(device)
            logits, values = model(observations[indices], action_features[indices])
            log_probs_all = masked_log_softmax(logits, action_counts[indices])
            new_log_probs = log_probs_all.gather(1, actions[indices].unsqueeze(1)).squeeze(1)
            ratios = torch.exp(new_log_probs - old_log_probs[indices])
            batch_advantages = advantages_tensor[indices]
            surrogate = torch.minimum(
                ratios * batch_advantages,
                torch.clamp(ratios, 1.0 - clip_ratio, 1.0 + clip_ratio) * batch_advantages,
            )
            policy_loss = -surrogate.mean()
            value_loss = torch.nn.functional.mse_loss(values, returns[indices])
            probabilities = log_probs_all.exp()
            entropy = -(probabilities * log_probs_all).sum(dim=-1).mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            if model.config.separate_value_encoder:
                policy_parameters, value_parameters = _parameter_groups(model)
                policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy_parameters, max_grad_norm
                )
                value_grad_norm = torch.nn.utils.clip_grad_norm_(
                    value_parameters, max_grad_norm
                )
                metrics["policy_grad_norm"] += float(policy_grad_norm.detach().cpu().item())
                metrics["value_grad_norm"] += float(value_grad_norm.detach().cpu().item())
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approximate_kl = torch.mean(old_log_probs[indices] - new_log_probs).abs()
                clipped = ((ratios - 1.0).abs() > clip_ratio).float().mean()
            metrics["policy_loss"] += float(policy_loss.detach().cpu().item())
            metrics["value_loss"] += float(value_loss.detach().cpu().item())
            metrics["entropy"] += float(entropy.detach().cpu().item())
            metrics["approx_kl"] += float(approximate_kl.cpu().item())
            metrics["clip_fraction"] += float(clipped.cpu().item())
            metrics["updates"] += 1.0
    updates = metrics.pop("updates")
    if updates:
        for key in metrics:
            metrics[key] /= updates
    model.eval()
    return metrics
