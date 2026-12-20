from __future__ import annotations

import unittest

import numpy as np

from ml.coevo_gae_replay import replay_gae_records


def fixture_records() -> dict[str, np.ndarray]:
    values = np.asarray([0.2, 0.4, -0.25, 70.0, 72.0, 65.0])
    returns = np.asarray([1.0, 1.0, -0.75, 80.0, 80.0, 80.0])
    return {
        "game_id": np.asarray([10, 10, 11, 12, 12, 12], dtype=np.int32),
        "decision_index": np.asarray([0, 1, 0, 0, 1, 2], dtype=np.int16),
        "seat_decisions": np.asarray([2, 2, 1, 3, 3, 3], dtype=np.int16),
        "value": values,
        "return": returns,
        "advantage": returns - values,
    }


class GaeReplayTests(unittest.TestCase):
    def test_replays_each_player_game_and_checks_legacy_identity(self) -> None:
        result = replay_gae_records(fixture_records(), lambdas=(1.0, 0.5))
        self.assertEqual(result["games"], 3)
        self.assertEqual(result["player_games"], 3)
        self.assertEqual(result["records"], 6)
        legacy = result["by_lambda"]["1.00"]
        self.assertEqual(
            legacy["legacy_identity_check"]["max_abs_target_error_vs_recorded_return"],
            0.0,
        )
        self.assertEqual(
            legacy["legacy_identity_check"][
                "max_abs_advantage_error_vs_recorded_legacy"
            ],
            0.0,
        )
        half = result["by_lambda"]["0.50"]
        self.assertAlmostEqual(
            half["raw_advantage"]["std"],
            float(np.std([0.5, 0.6, -0.5, 2.25, 0.5, 15.0])),
        )
        np.testing.assert_allclose(
            half["return_target"]["mean"],
            np.mean([0.7, 1.0, -0.75, 72.25, 72.5, 80.0]),
        )

    def test_rejects_reward_not_constant_within_a_player_game(self) -> None:
        records = fixture_records()
        records["return"] = records["return"].copy()
        records["return"][1] = 2.0
        with self.assertRaisesRegex(ValueError, "终局 return 不恒定"):
            replay_gae_records(records, lambdas=(1.0,))

    def test_rejects_inconsistent_recorded_legacy_advantage(self) -> None:
        records = fixture_records()
        records["advantage"] = records["advantage"].copy()
        records["advantage"][0] = 99.0
        with self.assertRaisesRegex(ValueError, "旧 advantage"):
            replay_gae_records(records, lambdas=(1.0,))


if __name__ == "__main__":
    unittest.main()
