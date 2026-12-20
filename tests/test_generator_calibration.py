from __future__ import annotations

import unittest

import numpy as np

from ml.generator_calibration import (
    calibration_metrics,
    critic_calibration_report,
    gae_targets,
)


def fixture_records() -> dict[str, np.ndarray]:
    players = np.asarray([2, 2, 3, 3, 3, 3], dtype=np.int16)
    return {
        "game_id": np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int32),
        "players": players,
        "phase": np.asarray(["normal", "normal", "initial", "normal", "selection", "normal"]),
        "round": np.asarray([1, 2, 0, 4, 0, 5], dtype=np.int16),
        "decision_index": np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int16),
        "seat_decisions": np.asarray([2, 2, 2, 2, 2, 2], dtype=np.int16),
        "value": np.asarray([0.0, 1.0, 0.5, 0.2, -0.3, 0.4]),
        "return": np.asarray([2.0, 2.0, -1.0, -1.0, 0.5, 0.5]),
        "controller": np.asarray(["selfplay", "selfplay", "mixed", "mixed", "mixed", "mixed"]),
    }


class CalibrationTests(unittest.TestCase):
    def test_metrics_match_hand_calculation(self) -> None:
        actual = np.asarray([1.0, 2.0, 3.0])
        prediction = np.asarray([1.0, 2.0, 2.0])
        result = calibration_metrics(actual, prediction)
        self.assertEqual(result["decisions"], 3)
        self.assertAlmostEqual(result["bias_prediction_minus_actual"], -1.0 / 3.0)
        self.assertAlmostEqual(result["rmse"], np.sqrt(1.0 / 3.0))
        variance = float(actual.var())
        self.assertAlmostEqual(
            result["explained_variance"], 1.0 - (1.0 / 3.0) / variance
        )

    def test_metrics_allow_constant_prediction(self) -> None:
        result = calibration_metrics([1.0, 2.0], [1.5, 1.5])
        self.assertIsNone(result["calibration_slope_actual_on_prediction"])
        self.assertIsNone(result["correlation"])

    def test_gae_targets_equal_terminal_return_at_lambda_one(self) -> None:
        records = fixture_records()
        targets, advantages = gae_targets(records, gae_lambda=1.0, gamma=1.0)
        np.testing.assert_allclose(targets, records["return"])
        np.testing.assert_allclose(advantages, records["return"] - records["value"])

    def test_gae_targets_isolate_player_games(self) -> None:
        records = fixture_records()
        targets, _ = gae_targets(records, gae_lambda=0.5, gamma=1.0)
        # game 0: terminal 2, values [0,1] -> last target 2, first target
        # 1 + 0.5 * (2 - 1) = 1.5
        self.assertAlmostEqual(targets[1], 2.0)
        self.assertAlmostEqual(targets[0], 1.5)
        # game 1: terminal -1, values [0.5,0.2] -> last -1, first
        # 0.2 + 0.5 * (-1 - 0.2) = -0.4
        self.assertAlmostEqual(targets[3], -1.0)
        self.assertAlmostEqual(targets[2], -0.4)
        # The final decision of the previous player must not leak into the next.
        self.assertAlmostEqual(targets[4], 0.4 + 0.5 * (0.5 - 0.4))

    def test_report_has_expected_slices(self) -> None:
        report = critic_calibration_report(fixture_records(), gae_lambda=0.95)
        self.assertEqual(report["decisions"], 6)
        self.assertEqual(report["player_games"], 3)
        old = report["predictors"]["old_value"]
        self.assertEqual(set(old["slices"]), {
            "player_count",
            "phase",
            "round_bucket",
            "relative_decision_position",
            "controller",
        })
        self.assertEqual(old["slices"]["player_count"]["2"]["decisions"], 2)
        self.assertEqual(old["slices"]["controller"]["mixed"]["decisions"], 4)

    def test_rejects_nonfinite_prediction(self) -> None:
        with self.assertRaisesRegex(ValueError, "非有限值"):
            calibration_metrics([1.0], [float("nan")])

    def test_rejects_inconsistent_player_game_length(self) -> None:
        records = fixture_records()
        records["seat_decisions"] = records["seat_decisions"].copy()
        records["seat_decisions"][0] = 3
        with self.assertRaises(ValueError):
            gae_targets(records)


if __name__ == "__main__":
    unittest.main()
