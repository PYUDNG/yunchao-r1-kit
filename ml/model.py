"""Small shared policy/value network for the first M1 model."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .features import (
    ACTION_DIM,
    ACTION_FEATURE_DIM,
    FEATURE_DIM,
    FEATURE_VERSION,
    SUPPORTED_FEATURE_VERSIONS,
    feature_dim,
)


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = FEATURE_DIM
    action_feature_dim: int = ACTION_FEATURE_DIM
    hidden_dim: int = 128
    action_dim: int = ACTION_DIM
    feature_version: int = FEATURE_VERSION
    separate_value_encoder: bool = False
    action_scoring: str = "bilinear"
    interaction_hidden: int = 128
    capacity_rank: int = 26

    def __post_init__(self) -> None:
        if self.action_scoring not in {"bilinear", "interaction_mlp", "rank_control"}:
            raise ValueError(f"未知动作打分结构：{self.action_scoring!r}")
        if self.interaction_hidden < 1 or self.capacity_rank < 1:
            raise ValueError("动作打分扩展的隐藏维数和秩必须为正")


class PolicyValueNet(nn.Module):
    """State encoder plus state-dependent linear scoring of action features."""

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.trunk = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
        )
        self.action_trunk = nn.Sequential(
            nn.Linear(config.action_feature_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.action_weights = nn.Linear(config.hidden_dim, 32)
        self.value = nn.Linear(config.hidden_dim, 1)
        # Keep this assignment last so old parameter indices and checkpoint
        # layouts stay unchanged when the experimental branch is disabled.
        if config.separate_value_encoder:
            self.value_trunk = nn.Sequential(
                nn.Linear(config.input_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.ReLU(),
            )
        else:
            self.value_trunk = None
        # Experimental action scorers are appended after every original module
        # so old parameter order and old optimizer state indices stay intact.
        self.interaction_mlp: nn.Sequential | None = None
        self.extra_action_trunk: nn.Sequential | None = None
        self.extra_action_weights: nn.Linear | None = None
        if config.action_scoring == "interaction_mlp":
            self.interaction_mlp = nn.Sequential(
                nn.Linear(64, config.interaction_hidden),
                nn.ReLU(),
                nn.Linear(config.interaction_hidden, 1),
            )
            # A zero-initialised residual output starts numerically identical
            # to the parent's bilinear scorer.
            nn.init.zeros_(self.interaction_mlp[-1].weight)
            nn.init.zeros_(self.interaction_mlp[-1].bias)
        elif config.action_scoring == "rank_control":
            rank = config.capacity_rank
            self.extra_action_trunk = nn.Sequential(
                nn.Linear(config.action_feature_dim, rank),
                nn.ReLU(),
                nn.Linear(rank, rank),
                nn.ReLU(),
            )
            self.extra_action_weights = nn.Linear(config.hidden_dim, rank)
            # The added rank is active only through training: initial logits
            # remain exactly the parent's because its state projection is zero.
            nn.init.zeros_(self.extra_action_weights.weight)
            nn.init.zeros_(self.extra_action_weights.bias)

    def forward(
        self,
        observations: torch.Tensor,
        action_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(observations)
        weights = self.action_weights(hidden)
        action_embedding = self.action_trunk(action_features)
        logits = torch.einsum("bk,bak->ba", weights, action_embedding)
        if self.interaction_mlp is not None:
            state_tokens = weights.unsqueeze(1).expand(
                -1, action_embedding.shape[1], -1
            )
            interaction_input = torch.cat((state_tokens, action_embedding), dim=-1)
            logits = logits + self.interaction_mlp(interaction_input).squeeze(-1)
        elif self.extra_action_trunk is not None and self.extra_action_weights is not None:
            extra_weights = self.extra_action_weights(hidden)
            extra_embedding = self.extra_action_trunk(action_features)
            logits = logits + torch.einsum("bk,bak->ba", extra_weights, extra_embedding)
        value_hidden = self.value_trunk(observations) if self.value_trunk is not None else hidden
        return logits, self.value(value_hidden).squeeze(-1)

    def state_value(self, observations: torch.Tensor) -> torch.Tensor:
        """Returns only the value head output, skipping the action branch."""
        hidden = (
            self.value_trunk(observations)
            if self.value_trunk is not None
            else self.trunk(observations)
        )
        return self.value(hidden).squeeze(-1)


def masked_log_softmax(logits: torch.Tensor, action_counts: torch.Tensor) -> torch.Tensor:
    """Masks actions beyond the current stage's compact action space."""
    positions = torch.arange(logits.shape[-1], device=logits.device).unsqueeze(0)
    mask = positions < action_counts.unsqueeze(1)
    return torch.log_softmax(logits.masked_fill(~mask, -1.0e9), dim=-1)


def save_checkpoint(
    path: Path | str,
    model: PolicyValueNet,
    *,
    metadata: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "model_config": asdict(model.config),
        "model": model.state_dict(),
        "metadata": metadata,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, target)


def load_checkpoint(path: Path | str, map_location: str = "cpu") -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("不支持的模型检查点格式")
    if "model" not in payload or "model_config" not in payload:
        raise ValueError("模型检查点缺少模型或配置")
    return payload


def restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    payload: dict[str, Any],
    *,
    learning_rate: float,
    device: torch.device | None = None,
) -> None:
    """恢复优化器状态，并强制使用本次训练请求的学习率。"""
    if "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
        if device is not None:
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(device)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def upgrade_model_to_separate_value_encoder(
    model: PolicyValueNet,
    config: ModelConfig,
) -> tuple[PolicyValueNet, ModelConfig, bool]:
    """Copies the shared encoder into a new critic trunk, preserving outputs.

    The policy encoder and heads stay in their original parameter slots. The
    new value trunk is appended after the existing value head; this both keeps
    old Adam state indices aligned and lets the caller continue the optimizer
    state for all pre-existing parameters.
    """
    if config.separate_value_encoder:
        return model, config, False
    separated_config = ModelConfig(
        input_dim=config.input_dim,
        action_feature_dim=config.action_feature_dim,
        hidden_dim=config.hidden_dim,
        action_dim=config.action_dim,
        feature_version=config.feature_version,
        separate_value_encoder=True,
    )
    was_training = model.training
    cpu_rng_state = torch.get_rng_state()
    try:
        separated = PolicyValueNet(separated_config)
    finally:
        torch.set_rng_state(cpu_rng_state)
    old_state = model.state_dict()
    new_state = separated.state_dict()
    for key, tensor in new_state.items():
        source_key = key
        if key.startswith("value_trunk."):
            source_key = "trunk." + key[len("value_trunk.") :]
        if source_key not in old_state:
            raise ValueError(f"隔离价值编码器时找不到权重 {source_key}")
        source = old_state[source_key]
        if source.shape != tensor.shape:
            raise ValueError(f"隔离价值编码器时权重形状不一致：{key}")
        new_state[key] = source.detach().clone()
    separated.load_state_dict(new_state)
    separated.train(was_training)
    return separated, separated_config, True


def upgrade_model_to_action_scoring(
    model: PolicyValueNet,
    config: ModelConfig,
    *,
    action_scoring: str,
) -> tuple[PolicyValueNet, ModelConfig, bool]:
    """Appends an experimental action scorer while preserving parent outputs.

    The original action branch, state trunk and value head keep their shapes
    and parameter order.  New parameters are appended after all parent
    parameters.  Both experimental variants are zero-output at construction:
    the interaction MLP has a zero final layer and the rank-control branch has
    a zero state projection.  Thus a parent checkpoint continues from exactly
    the same logits and state values before its first optimisation step.
    """

    if action_scoring not in {"interaction_mlp", "rank_control"}:
        raise ValueError(f"不支持的动作打分升级：{action_scoring!r}")
    if config.separate_value_encoder:
        raise ValueError("动作打分扩展实验不叠加独立价值编码器")
    if config.action_scoring == action_scoring:
        return model, config, False
    if config.action_scoring != "bilinear":
        raise ValueError(f"已启用 {config.action_scoring}，不能再升级到 {action_scoring}")
    upgraded_config = replace(config, action_scoring=action_scoring)
    was_training = model.training
    cpu_rng_state = torch.get_rng_state()
    try:
        upgraded = PolicyValueNet(upgraded_config)
    finally:
        torch.set_rng_state(cpu_rng_state)
    old_state = model.state_dict()
    new_state = upgraded.state_dict()
    for key, tensor in old_state.items():
        if key not in new_state:
            raise ValueError(f"升级动作打分结构时找不到父权重 {key}")
        if new_state[key].shape != tensor.shape:
            raise ValueError(f"升级动作打分结构时父权重形状不一致：{key}")
        new_state[key] = tensor.detach().clone()
    upgraded.load_state_dict(new_state)
    upgraded.train(was_training)
    return upgraded, upgraded_config, True


def seed_separated_value_encoder_optimizer_state(
    optimizer: torch.optim.Optimizer,
    model: PolicyValueNet,
) -> None:
    """Seeds the new critic Adam moments from the shared trunk they copied.

    This must run after the parent optimizer state has been restored. Only
    missing value-trunk state is filled; a checkpoint that already contains
    its own optimizer state is left untouched.
    """
    if not model.config.separate_value_encoder:
        raise ValueError("只有独立价值编码器模型需要初始化价值编码器优化器状态")
    named_parameters = dict(model.named_parameters())
    if "value_trunk.0.weight" not in named_parameters:
        raise ValueError("独立价值编码器缺少预期参数")
    for suffix in ("0.weight", "0.bias", "2.weight", "2.bias"):
        source = named_parameters[f"trunk.{suffix}"]
        target = named_parameters[f"value_trunk.{suffix}"]
        if optimizer.state.get(target):
            continue
        source_state = optimizer.state.get(source)
        if not source_state:
            continue
        optimizer.state[target] = {
            key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
            for key, value in source_state.items()
        }


def restore_separated_value_encoder_optimizer_state(
    optimizer: torch.optim.Optimizer,
    model: PolicyValueNet,
    payload: dict[str, Any],
    *,
    learning_rate: float,
    device: torch.device | None = None,
) -> None:
    """Restores shared-parent Adam state after appending the critic trunk.

    PyTorch validates that every saved parameter-group size matches. The four
    new critic-trunk parameters are appended after all parent parameters, so
    only those missing IDs need to be added before the ordinary restore and
    moment seeding.
    """
    if not model.config.separate_value_encoder:
        raise ValueError("只有独立价值编码器模型可以恢复扩展后的优化器状态")
    source_optimizer = payload.get("optimizer")
    if not isinstance(source_optimizer, dict):
        raise ValueError("检查点缺少父优化器状态")
    patched_optimizer = copy.deepcopy(source_optimizer)
    saved_groups = patched_optimizer.get("param_groups", [])
    current_groups = optimizer.param_groups
    if len(saved_groups) != len(current_groups):
        raise ValueError("父优化器参数组数量与独立价值编码器模型不一致")
    for saved_group, current_group in zip(saved_groups, current_groups):
        saved_ids = list(saved_group["params"])
        extra = len(current_group["params"]) - len(saved_ids)
        if extra != 4:
            raise ValueError("父优化器参数数量与独立价值编码器模型不匹配")
        saved_group["params"] = saved_ids + list(range(len(saved_ids), len(saved_ids) + extra))
    patched_payload = dict(payload)
    patched_payload["optimizer"] = patched_optimizer
    restore_optimizer_state(
        optimizer, patched_payload, learning_rate=learning_rate, device=device
    )
    seed_separated_value_encoder_optimizer_state(optimizer, model)


def restore_appended_parameter_optimizer_state(
    optimizer: torch.optim.Optimizer,
    payload: dict[str, Any],
    *,
    added_parameter_tensors: int,
    learning_rate: float,
    device: torch.device | None = None,
) -> None:
    """Restores parent Adam state after appending new action-scorer parameters.

    Saved optimizer parameter IDs cover only the parent parameters.  The new
    parameters are appended last, so the saved IDs keep their meaning and the
    current optimizer's trailing IDs are appended to the saved parameter list.
    New parameters receive empty Adam state, which PyTorch initialises on their
    first gradient step; all parent moments are restored unchanged.
    """

    source_optimizer = payload.get("optimizer")
    if not isinstance(source_optimizer, dict):
        raise ValueError("检查点缺少父优化器状态")
    if added_parameter_tensors < 1:
        raise ValueError("新增参数张量数量必须为正")
    patched_optimizer = copy.deepcopy(source_optimizer)
    saved_groups = patched_optimizer.get("param_groups", [])
    current_groups = optimizer.param_groups
    if len(saved_groups) != len(current_groups):
        raise ValueError("父优化器参数组数量与扩展后模型不一致")
    for saved_group, current_group in zip(saved_groups, current_groups):
        saved_ids = list(saved_group["params"])
        extra = len(current_group["params"]) - len(saved_ids)
        if extra != added_parameter_tensors:
            raise ValueError(
                "父优化器参数数量与新增动作打分参数不匹配："
                f"需要 {added_parameter_tensors}，实际 {extra}"
            )
        saved_group["params"] = saved_ids + list(current_group["params"][len(saved_ids):])
    patched_payload = dict(payload)
    patched_payload["optimizer"] = patched_optimizer
    restore_optimizer_state(
        optimizer, patched_payload, learning_rate=learning_rate, device=device
    )


def model_from_checkpoint(payload: dict[str, Any]) -> tuple[PolicyValueNet, ModelConfig]:
    raw_config = dict(payload["model_config"])
    if "action_feature_dim" not in raw_config:
        raise ValueError("旧版检查点没有行动特征配置，请用当前特征版本重新训练")
    config = ModelConfig(**raw_config)
    if config.feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError(
            f"模型特征版本 {config.feature_version} 不在支持列表 "
            f"{SUPPORTED_FEATURE_VERSIONS} 中"
        )
    if config.input_dim != feature_dim(config.feature_version):
        raise ValueError(
            f"模型输入维度 {config.input_dim} 与特征版本 "
            f"{config.feature_version} 的维度 {feature_dim(config.feature_version)} 不一致"
        )
    model = PolicyValueNet(config)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, config


def upgrade_model_to_current(
    model: PolicyValueNet,
    config: ModelConfig,
) -> tuple[PolicyValueNet, ModelConfig, bool]:
    """Pads earlier input layers to the current feature version.

    Every newer feature version keeps all earlier features as its prefix, so
    padding the first state-encoder linear layer with zeros on the right
    preserves the old model's output when the appended inputs are absent.
    """
    if config.feature_version == FEATURE_VERSION:
        return model, config, False
    if config.feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError(f"不支持升级未知特征版本 {config.feature_version}")
    if config.feature_version > FEATURE_VERSION:
        raise ValueError(
            f"不支持从特征版本 {config.feature_version} 降级到 {FEATURE_VERSION}"
        )
    upgraded_config = replace(
        config,
        input_dim=FEATURE_DIM,
        feature_version=FEATURE_VERSION,
    )
    upgraded = PolicyValueNet(upgraded_config)
    old_state = model.state_dict()
    new_state = upgraded.state_dict()
    for key, tensor in new_state.items():
        if key not in old_state:
            raise ValueError(f"迁移时找不到权重 {key}")
        source = old_state[key]
        if key in ("trunk.0.weight", "value_trunk.0.weight"):
            if source.shape[0] != tensor.shape[0] or source.shape[1] != config.input_dim:
                raise ValueError(f"特征升级时 {key} 权重形状不符合预期")
            padded = torch.zeros_like(tensor)
            padded[:, : source.shape[1]] = source
            new_state[key] = padded
        else:
            if source.shape != tensor.shape:
                raise ValueError(f"迁移时权重形状不一致：{key}")
            new_state[key] = source
    upgraded.load_state_dict(new_state)
    upgraded.eval()
    return upgraded, upgraded_config, True


def load_model(path: Path | str) -> tuple[PolicyValueNet, dict[str, Any]]:
    payload = load_checkpoint(path)
    model, _ = model_from_checkpoint(payload)
    return model, payload.get("metadata", {})
