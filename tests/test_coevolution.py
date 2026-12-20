"""Tests for ADR-079 read-only coevolution measurement helpers."""

from __future__ import annotations

import math
import unittest

import numpy as np

from ml.coevolution import (
    average_ranks,
    cell_balanced_weights,
    cell_ids,
    rank_metrics,
    sample_per_cell,
    spearman_correlation,
    weighted_pair_means,
)
from ml.mixed_league import mixed_seat_assignment


class CoevolutionMeasurementsTests(unittest.TestCase):
    def test_cells_and_balanced_weights_cover_all_units_once(self) -> None:
        players = np.repeat(np.arange(2, 9), 9)
        events = np.tile(np.arange(9), 7)
        cells = cell_ids(players, events)
        weights = cell_balanced_weights(cells)
        np.testing.assert_array_equal(np.unique(cells), np.arange(63))
        np.testing.assert_allclose(
            np.bincount(cells, weights=weights), 1.0 / 63
        )

    def test_cells_balanced_rows_have_equal_weight_within_cell(self) -> None:
        cells = np.repeat(np.arange(63), [2, 3] * 31 + [2])
        weights = cell_balanced_weights(cells)
        totals = np.bincount(cells, weights=weights)
        np.testing.assert_allclose(totals, 1.0 / 63)
        np.testing.assert_allclose(weights[cells == 0], 1.0 / (63 * 2))
        np.testing.assert_allclose(weights[cells == 1], 1.0 / (63 * 3))

    def test_sample_per_cell_is_deterministic_and_cell_balanced(self) -> None:
        cells = np.repeat(np.arange(63), 5)
        first = sample_per_cell(cells, 2, np.random.default_rng(7))
        second = sample_per_cell(cells, 2, np.random.default_rng(7))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 126)
        self.assertEqual(len(first), len(np.unique(first)))
        np.testing.assert_array_equal(
            np.bincount(cells[first], minlength=63), np.full(63, 2)
        )

    def test_sample_per_cell_rejects_insufficient_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "不足以抽"):
            sample_per_cell(np.arange(3), 2, np.random.default_rng(0))

    def test_average_ranks_and_spearman_handle_ties(self) -> None:
        ranks = average_ranks([10.0, 20.0, 20.0, 30.0])
        np.testing.assert_array_equal(ranks, [1.0, 2.5, 2.5, 4.0])
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(
            spearman_correlation([1, 2, 3], [30, 20, 10]), -1.0
        )
        self.assertTrue(
            math.isnan(spearman_correlation([1, 1, 1], [1, 2, 3]))
        )

    def test_weighted_pair_means_and_rank_metrics(self) -> None:
        values = np.asarray([[0.0, 1.0], [2.0, 3.0]])
        np.testing.assert_allclose(
            weighted_pair_means(values, [0.25, 0.75]), [1.5, 2.5]
        )
        metrics = rank_metrics(
            np.asarray([0.1, 0.2, 0.3]), np.asarray([0.2, 0.2, 0.4])
        )
        self.assertGreater(metrics["spearman"], 0.8)
        self.assertAlmostEqual(metrics["mae"], 0.2 / 3.0)

    def test_mixed_assignment_is_deterministic_and_heterogeneous(self) -> None:
        first = mixed_seat_assignment(8, 3, np.random.default_rng(11))
        second = mixed_seat_assignment(8, 3, np.random.default_rng(11))
        self.assertEqual(first, second)
        learner, opponents = first
        self.assertIn(learner, range(8))
        self.assertEqual(len(opponents), 7)
        self.assertEqual(set(opponents), {0, 1, 2})
        self.assertLessEqual(max(opponents.count(i) for i in range(3)), 3)

    def test_mixed_assignment_guarantees_distinct_three_player_opponents(self) -> None:
        for seed in range(20):
            _, opponents = mixed_seat_assignment(
                3, 3, np.random.default_rng(seed)
            )
            self.assertEqual(len(opponents), 2)
            self.assertEqual(len(set(opponents)), 2)
        with self.assertRaises(ValueError):
            mixed_seat_assignment(2, 0, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
