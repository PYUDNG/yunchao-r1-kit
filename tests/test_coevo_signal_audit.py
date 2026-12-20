from __future__ import annotations

import unittest

import numpy as np

from ml.coevo_signal_audit import (
    analyze_signal_records,
    player_game_groups,
    variance_decomposition,
)


def _records():
    # Two games: game 0 self-play has two seats, game 1 has one focal seat.
    return {
        "game_id": np.array([0, 0, 0, 0, 1, 1], dtype=np.int32),
        "controller": np.array(["selfplay", "selfplay", "selfplay", "selfplay", "greedy", "greedy"]),
        "players": np.array([2, 2, 2, 2, 2, 2], dtype=np.int16),
        "decision_index": np.array([0, 1, 0, 1, 0, 1], dtype=np.int16),
        "seat_decisions": np.array([2, 2, 2, 2, 2, 2], dtype=np.int16),
        "value": np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
        "return": np.array([2.0, 2.0, -2.0, -2.0, 0.0, 0.0]),
        "normalized_value": np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
        "normalized_return": np.array([1.0, 1.0, -1.0, -1.0, 0.0, 0.0]),
        "advantage": np.array([2.0, 1.0, -2.0, -3.0, 0.0, 0.0]),
        "normalized_advantage": np.array([1.0, 0.0, -1.0, -2.0, 0.0, 0.0]),
    }


class SignalAuditTests(unittest.TestCase):
    def test_boundaries_do_not_merge_equal_return_seats(self):
        records = _records()
        groups = player_game_groups(records)
        self.assertEqual(groups.tolist(), [0, 0, 1, 1, 2, 2])

    def test_rejects_broken_trajectory_length(self):
        records = _records()
        records["seat_decisions"][0] = 3
        with self.assertRaises(ValueError):
            player_game_groups(records)

    def test_variance_decomposition_matches_constant_and_within(self):
        values = np.array([1.0, 3.0, 6.0, 10.0])
        groups = np.array([0, 0, 1, 1])
        result = variance_decomposition(values, groups)
        self.assertAlmostEqual(result["total_variance"], 11.5)
        self.assertAlmostEqual(result["constant_within_player_game_variance"], 9.0)
        self.assertAlmostEqual(result["varies_within_player_game_variance"], 2.5)
        self.assertAlmostEqual(result["constant_within_player_game_share"], 9.0 / 11.5)

    def test_analyze_counts_and_shares(self):
        result = analyze_signal_records(_records())
        self.assertEqual(result["records"], 6)
        self.assertEqual(result["games"], 2)
        self.assertEqual(result["player_games"], 3)
        self.assertEqual(result["by_controller"]["selfplay"]["decisions"], 4)
        self.assertAlmostEqual(result["by_controller"]["selfplay"]["decision_share"], 4 / 6)
        self.assertEqual(result["by_controller"]["greedy"]["decisions"], 2)
        self.assertEqual(result["by_player_count"]["2"]["decisions"], 6)


if __name__ == "__main__":
    unittest.main()
