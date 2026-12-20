"""Small, read-only measurements for the ADR-078 coevolution P0 prototype."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cell_ids(players: np.ndarray, event_index: np.ndarray) -> np.ndarray:
    """Returns stable player-count-by-event cell identifiers (2..8 x 0..8)."""
    player_array = np.asarray(players, dtype=np.int64)
    event_array = np.asarray(event_index, dtype=np.int64)
    if player_array.shape != event_array.shape:
        raise ValueError("players 与 event_index 长度必须一致")
    if np.any((player_array < 2) | (player_array > 8)):
        raise ValueError("players 必须位于 2..8")
    if np.any((event_array < 0) | (event_array > 8)):
        raise ValueError("event_index 必须位于 0..8")
    return (player_array - 2) * 9 + event_array


def cell_balanced_weights(cells: np.ndarray, expected_cells: int = 63) -> np.ndarray:
    """Gives every observed cell equal total weight, and rows within it equal weight."""
    ids = np.asarray(cells, dtype=np.int64)
    if ids.ndim != 1 or len(ids) == 0:
        raise ValueError("cells 必须是非空一维数组")
    unique, inverse, counts = np.unique(
        ids, return_inverse=True, return_counts=True
    )
    if len(unique) != expected_cells:
        raise ValueError(f"需要 {expected_cells} 个单元，实际为 {len(unique)}")
    weights = 1.0 / (len(unique) * counts.astype(np.float64))
    return weights[inverse]


def weighted_pair_means(pair_values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean over decision rows for each pair column."""
    values = np.asarray(pair_values, dtype=np.float64)
    row_weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or row_weights.ndim != 1 or len(values) != len(row_weights):
        raise ValueError("成对值与行权重维度不匹配")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(row_weights)):
        raise ValueError("成对值或权重出现非有限值")
    if np.any(row_weights < 0) or not np.isclose(row_weights.sum(), 1.0):
        raise ValueError("行权重必须非负且总和为1")
    return row_weights @ values


def sample_per_cell(
    cells: np.ndarray, per_cell: int, rng: np.random.Generator
) -> np.ndarray:
    """Samples the same number of decision rows from every cell, without replacement."""
    ids = np.asarray(cells, dtype=np.int64)
    if ids.ndim != 1 or per_cell < 1:
        raise ValueError("cells 必须一维且 per_cell 为正")
    chosen: list[np.ndarray] = []
    for cell in np.unique(ids):
        indices = np.flatnonzero(ids == cell)
        if per_cell > len(indices):
            raise ValueError(f"单元 {cell} 只有 {len(indices)} 行，不足以抽 {per_cell}")
        chosen.append(rng.choice(indices, size=per_cell, replace=False))
    return np.concatenate(chosen)


def average_ranks(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """One-based ranks with tied values receiving their average rank."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError("排名输入必须是一维有限数组")
    order = np.argsort(array, kind="stable")
    ordered = array[order]
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and ordered[end] == ordered[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Pearson correlation of average ranks; undefined constant vectors return NaN."""
    left_ranks = average_ranks(left)
    right_ranks = average_ranks(right)
    left_centered = left_ranks - left_ranks.mean()
    right_centered = right_ranks - right_ranks.mean()
    denominator = np.sqrt(
        np.dot(left_centered, left_centered) * np.dot(right_centered, right_centered)
    )
    if denominator == 0.0:
        return float("nan")
    return float(np.dot(left_centered, right_centered) / denominator)


def rank_metrics(
    reference: np.ndarray, estimate: np.ndarray
) -> dict[str, float]:
    """Compares two pair-distance vectors with rank correlation and absolute error."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if ref.shape != est.shape or ref.ndim != 1:
        raise ValueError("参考与估计必须是一维且长度一致")
    return {
        "spearman": spearman_correlation(ref, est),
        "mae": float(np.mean(np.abs(ref - est))),
    }
