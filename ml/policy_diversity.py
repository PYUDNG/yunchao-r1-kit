"""Read-only policy diversity statistics for frozen opponents.

The module contains only numeric summaries and bootstrap helpers.  Engine
sampling and checkpoint loading live in ``scripts/r1_policy_diversity.py``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


def pair_indices(model_count: int) -> list[tuple[int, int]]:
    """Returns every unordered model pair in one stable order."""
    if model_count < 2:
        raise ValueError("至少需要两个模型才有成对比较")
    return [
        (left, right)
        for left in range(model_count)
        for right in range(left + 1, model_count)
    ]


def policy_row_diagnostics(
    log_probabilities: torch.Tensor,
    pair_tensor: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Summarizes one actor-wise decision for every fixed model.

    ``log_probabilities`` has shape ``[models, actors, legal_actions]``.  The
    masked probabilities are at temperature 1.0.  Ties in argmax resolve to
    the smallest legal action index, matching the deterministic frozen
    opponents used by training and evaluation.
    """
    if log_probabilities.ndim != 3:
        raise ValueError("策略概率必须为 [模型, 行动者, 合法行动] 三维张量")
    if pair_tensor.ndim != 2 or pair_tensor.shape[1] != 2:
        raise ValueError("成对索引必须为 [对数, 2]")
    probabilities = log_probabilities.exp()
    entropy = torch.special.entr(probabilities).sum(dim=-1)
    top_probability, top_index = probabilities.max(dim=-1)
    top_by_actor = top_index.transpose(0, 1)
    pair_left = pair_tensor[:, 0]
    pair_right = pair_tensor[:, 1]
    tv = torch.clamp(
        (
            0.5
            * (probabilities[pair_left] - probabilities[pair_right])
            .abs()
            .sum(dim=-1)
        ).transpose(0, 1),
        0.0,
        1.0,
    )
    different = top_by_actor[:, pair_left] != top_by_actor[:, pair_right]
    return {
        "entropy": entropy.transpose(0, 1).cpu().numpy().astype(np.float32),
        "top_probability": top_probability.transpose(0, 1)
        .cpu()
        .numpy()
        .astype(np.float32),
        "top_index": top_by_actor.cpu().numpy().astype(np.int16),
        "tv": tv.cpu().numpy().astype(np.float32),
        "different": different.cpu().numpy().astype(bool),
    }


def _game_sums(values: np.ndarray, inverse: np.ndarray, games: int) -> np.ndarray:
    flat = np.asarray(values).reshape(len(values), -1)
    return np.stack(
        [
            np.bincount(inverse, weights=flat[:, column], minlength=games)
            for column in range(flat.shape[1])
        ],
        axis=1,
    ).astype(np.float64)


def _bootstrap_means(
    game_sums: np.ndarray,
    game_counts: np.ndarray,
    strata: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, list[float] | list[np.ndarray]]:
    """Ratio estimator over a stratified whole-game bootstrap."""
    if np.any(game_counts <= 0):
        raise ValueError("每局都必须至少有一条决策")
    weight = np.zeros((samples, len(game_counts)), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for stratum in np.unique(strata):
        indices = np.flatnonzero(strata == stratum)
        draw = np.full(len(indices), 1.0 / len(indices), dtype=np.float64)
        weight[:, indices] = rng.multinomial(len(indices), draw, size=samples)
    numerator = weight.astype(np.float64) @ game_sums
    denominator = weight.astype(np.float64) @ game_counts
    boot = numerator / denominator[:, None]
    point = game_sums.sum(axis=0) / float(game_counts.sum())
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        "estimate": point.tolist(),
        "ci_low": low.tolist(),
        "ci_high": high.tolist(),
    }


def summarize_records(
    *,
    game_id: np.ndarray,
    players: np.ndarray,
    event_index: np.ndarray,
    phase: np.ndarray,
    entropy: np.ndarray,
    top_probability: np.ndarray,
    top_index: np.ndarray,
    tv: np.ndarray,
    different: np.ndarray,
    model_names: Sequence[str],
    pair_names: Sequence[str],
    phase_names: Sequence[str],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    """Builds model-level, pair-level and descriptive phase-level results."""
    model_count = len(model_names)
    pair_count = len(pair_names)
    expected_pairs = len(model_names) * (len(model_names) - 1) // 2
    rows = len(game_id)
    if pair_count != expected_pairs:
        raise ValueError("模型数与成对名称数量不一致")
    if entropy.shape != (rows, model_count):
        raise ValueError("熵数组形状不正确")
    if top_probability.shape != (rows, model_count):
        raise ValueError("最大概率数组形状不正确")
    if top_index.shape != (rows, model_count):
        raise ValueError("首选索引数组形状不正确")
    if tv.shape != (rows, pair_count) or different.shape != (rows, pair_count):
        raise ValueError("成对数组形状不正确")
    if not np.isfinite(entropy).all() or not np.isfinite(top_probability).all():
        raise ValueError("策略统计出现非有限值")
    if not np.isfinite(tv).all():
        raise ValueError("TV 出现非有限值")
    if np.any(tv < 0.0) or np.any(tv > 1.0):
        raise ValueError("TV 必须位于 [0, 1]")
    if np.any(top_index < 0):
        raise ValueError("首选索引不能为负")

    unique_games, first, inverse = np.unique(
        game_id, return_index=True, return_inverse=True
    )
    games = len(unique_games)
    game_counts = np.bincount(inverse, minlength=games).astype(np.float64)
    game_players = np.asarray(players)[first].astype(np.int64)
    game_event = np.asarray(event_index)[first].astype(np.int64)
    event_count = max(int(game_event.max()) + 1, 1)
    strata = game_players * event_count + game_event

    def boot(values: np.ndarray) -> dict[str, list[float]]:
        sums = _game_sums(values, inverse, games)
        result = _bootstrap_means(
            sums,
            game_counts,
            strata,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        )
        return {
            "estimate": [float(value) for value in result["estimate"]],
            "ci_low": [float(value) for value in result["ci_low"]],
            "ci_high": [float(value) for value in result["ci_high"]],
        }

    entropy_result = boot(entropy)
    top_probability_result = boot(top_probability)
    tv_result = boot(tv)
    different_result = boot(different.astype(np.float64))
    models = []
    for model_number, name in enumerate(model_names):
        models.append(
            {
                "model": name,
                "mean_policy_entropy_nats": {
                    key: value[model_number]
                    for key, value in entropy_result.items()
                },
                "mean_top_probability": {
                    key: value[model_number]
                    for key, value in top_probability_result.items()
                },
            }
        )
    pairs = []
    for pair_number, name in enumerate(pair_names):
        pairs.append(
            {
                "pair": name,
                "mean_tv": {
                    key: value[pair_number] for key, value in tv_result.items()
                },
                "top1_disagreement_rate": {
                    key: value[pair_number]
                    for key, value in different_result.items()
                },
            }
        )

    phases: dict[str, Any] = {}
    phase_values = np.asarray(phase)
    for phase_number, name in enumerate(phase_names):
        selected = phase_values == phase_number
        selected_count = int(selected.sum())
        if selected_count == 0:
            phases[str(name)] = {"decisions": 0}
            continue
        phases[str(name)] = {
            "decisions": selected_count,
            "mean_policy_entropy_nats": entropy[selected].mean(axis=0).tolist(),
            "mean_top_probability": top_probability[selected]
            .mean(axis=0)
            .tolist(),
            "mean_tv": [float(value) for value in tv[selected].mean(axis=0)],
            "top1_disagreement_rate": different[selected]
            .mean(axis=0)
            .astype(float)
            .tolist(),
        }
    cell_counts = np.unique(strata, return_counts=True)[1]
    return {
        "models": models,
        "pairs": pairs,
        "by_phase": phases,
        "actual": {
            "games": games,
            "decisions": rows,
            "cells": len(np.unique(strata)),
            "games_by_cell_min": int(cell_counts.min()),
            "games_by_cell_max": int(cell_counts.max()),
            "decisions_by_phase": {
                str(name): int((phase_values == number).sum())
                for number, name in enumerate(phase_names)
            },
        },
        "bootstrap": {
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "unit": "whole_game",
            "strata": "players_by_event_cell",
        },
    }
