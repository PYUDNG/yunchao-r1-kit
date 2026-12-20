from __future__ import annotations

import copy
import unittest

import numpy as np

from ml.coevo_critic_analysis import (
    PREDICTORS,
    SLICE_LABELS,
    bootstrap_paired_block_differences,
    metrics_from_game_sums,
    paired_block_differences,
    summarize_block_differences,
    summarize_by_role,
    target_role,
)
from ml.generator_calibration import calibration_metrics


def _metrics(
    *,
    decisions: int,
    explained_variance: float,
    bias: float,
    rmse: float,
    slope: float,
) -> dict[str, float | int]:
    return {
        "decisions": decisions,
        "mean_actual": 0.5,
        "mean_prediction": 0.5 + bias,
        "bias_prediction_minus_actual": bias,
        "rmse": rmse,
        "mae": rmse * 0.8,
        "actual_std": 1.0,
        "prediction_std": 0.7,
        "correlation": 0.5,
        "calibration_slope_actual_on_prediction": slope,
        "calibration_intercept": 0.1,
        "explained_variance": explained_variance,
    }


def _calibration(
    *,
    decisions: int,
    explained_variance: float,
    bias: float,
    rmse: float,
    slope: float,
) -> dict[str, object]:
    base = _metrics(
        decisions=decisions,
        explained_variance=explained_variance,
        bias=bias,
        rmse=rmse,
        slope=slope,
    )
    predictors = {}
    for predictor in PREDICTORS:
        predictors[predictor] = {
            "overall": copy.deepcopy(base),
            "slices": {
                slice_name: {
                    label: copy.deepcopy(base) for label in labels
                }
                for slice_name, labels in SLICE_LABELS.items()
            },
        }
    return {"decisions": decisions, "player_games": decisions // 2, "predictors": predictors}


def _targets() -> list[dict[str, object]]:
    return [
        {"id": "parent", "role": "parent"},
        {"id": "b1-mc", "role": "child", "arm": "mc", "block": "b1"},
        {"id": "b1-gae", "role": "child", "arm": "gae", "block": "b1"},
        {"id": "b2-mc", "role": "child", "arm": "mc", "block": "b2"},
        {"id": "b2-gae", "role": "child", "arm": "gae", "block": "b2"},
    ]


def _bootstrap_records(offset: float) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261221)
    game_ids: list[int] = []
    players: list[int] = []
    phases: list[str] = []
    rounds: list[int] = []
    positions: list[int] = []
    controllers: list[str] = []
    returns: list[float] = []
    for game in range(21):
        actual = float((game - 10) / 5.0 + 0.3)
        phase = ("initial", "normal", "selection")[game % 3]
        round_number = (2, 5, 8, 12, 25)[game % 5]
        controller = ("selfplay", "mixed_population")[game % 2]
        for position in range(5):
            game_ids.append(game)
            players.append(2 + game % 7)
            phases.append(phase)
            rounds.append(round_number)
            positions.append(position)
            controllers.append(controller)
            returns.append(actual)
    actual_array = np.asarray(returns, dtype=np.float64)
    values = 0.4 * actual_array + rng.normal(scale=0.8, size=len(actual_array)) + offset
    return {
        "game_id": np.asarray(game_ids, dtype=np.int32),
        "players": np.asarray(players, dtype=np.int16),
        "phase": np.asarray(phases),
        "round": np.asarray(rounds, dtype=np.int16),
        "decision_index": np.tile(np.arange(5, dtype=np.int16), 21),
        "seat_decisions": np.full(len(actual_array), 5, dtype=np.int16),
        "value": values,
        "return": actual_array,
        "controller": np.asarray(controllers),
    }


class CriticAnalysisTests(unittest.TestCase):
    def test_metrics_from_game_sums_matches_calibration_metrics(self) -> None:
        rng = np.random.default_rng(20261220)
        actual = rng.normal(size=500)
        prediction = 0.3 * actual + rng.normal(scale=0.7, size=500)
        game_id = np.repeat(np.arange(25), 20)
        columns = (
            np.ones(len(actual)),
            actual,
            prediction,
            actual * actual,
            prediction * prediction,
            prediction * actual,
            (prediction - actual) ** 2,
        )
        sums = np.stack(
            [np.bincount(game_id, weights=column, minlength=25) for column in columns],
            axis=1,
        )
        got = metrics_from_game_sums(sums.sum(axis=0))
        expected = calibration_metrics(actual, prediction)
        np.testing.assert_allclose(
            got,
            [
                expected["explained_variance"],
                expected["bias_prediction_minus_actual"],
                expected["rmse"],
                expected["calibration_slope_actual_on_prediction"],
                abs(expected["bias_prediction_minus_actual"]),
                abs(expected["calibration_slope_actual_on_prediction"] - 1.0),
            ],
            rtol=1e-12,
            atol=1e-12,
        )

    def test_role_summary_is_equal_target_weight_not_decision_weighted(self) -> None:
        targets = _targets()
        calibrations = {
            "parent": _calibration(
                decisions=100,
                explained_variance=0.1,
                bias=-0.01,
                rmse=3.0,
                slope=0.8,
            ),
            "b1-mc": _calibration(
                decisions=100,
                explained_variance=0.1,
                bias=-0.2,
                rmse=2.0,
                slope=0.8,
            ),
            "b1-gae": _calibration(
                decisions=100,
                explained_variance=0.15,
                bias=-0.1,
                rmse=1.8,
                slope=0.9,
            ),
            "b2-mc": _calibration(
                decisions=10_000,
                explained_variance=0.3,
                bias=-0.4,
                rmse=1.0,
                slope=0.6,
            ),
            "b2-gae": _calibration(
                decisions=10_000,
                explained_variance=0.2,
                bias=-0.3,
                rmse=1.2,
                slope=0.7,
            ),
        }
        calibrations["b1-mc"]["predictors"]["old_value"]["slices"]["player_count"]["2"][
            "explained_variance"
        ] = 0.9
        summary = summarize_by_role(targets, calibrations)
        mc = summary["mc"]["predictors"]["old_value"]
        self.assertEqual(summary["mc"]["targets"], ["b1-mc", "b2-mc"])
        self.assertAlmostEqual(
            mc["overall"]["metrics"]["explained_variance"]["mean"], 0.2
        )
        self.assertEqual(mc["overall"]["decisions"]["total"], 10_100)
        self.assertAlmostEqual(
            mc["slices"]["player_count"]["2"]["metrics"]["explained_variance"]["mean"],
            0.6,
        )
        self.assertAlmostEqual(
            mc["overall"]["metrics"]["bias_prediction_minus_actual"]["mean"], -0.3
        )
        self.assertEqual(summary["gae"]["targets"], ["b1-gae", "b2-gae"])
        self.assertEqual(summary["parent"]["targets"], ["parent"])

    def test_block_differences_preserve_sign_and_derived_closeness(self) -> None:
        targets = _targets()
        calibrations = {
            "parent": _calibration(
                decisions=100, explained_variance=0.0, bias=0.0, rmse=3.0, slope=0.8
            ),
            "b1-mc": _calibration(
                decisions=100, explained_variance=0.10, bias=-0.2, rmse=2.0, slope=0.8
            ),
            "b1-gae": _calibration(
                decisions=100, explained_variance=0.15, bias=-0.1, rmse=1.8, slope=0.9
            ),
            "b2-mc": _calibration(
                decisions=10_000, explained_variance=0.30, bias=-0.4, rmse=1.0, slope=0.6
            ),
            "b2-gae": _calibration(
                decisions=10_000, explained_variance=0.20, bias=-0.3, rmse=1.2, slope=0.7
            ),
        }
        blocks = paired_block_differences(targets, calibrations)
        self.assertEqual([row["block"] for row in blocks], ["b1", "b2"])
        first = blocks[0]["predictors"]["old_value"]["overall"]
        forward = first["difference_gae_minus_mc"]
        self.assertAlmostEqual(forward["explained_variance"], 0.05)
        self.assertAlmostEqual(forward["bias_prediction_minus_actual"], 0.10)
        self.assertAlmostEqual(forward["rmse"], -0.20)
        self.assertAlmostEqual(forward["calibration_slope_actual_on_prediction"], 0.10)
        self.assertAlmostEqual(forward["abs_bias"], -0.10)
        self.assertAlmostEqual(forward["abs_slope_error"], -0.10)

        summary = summarize_block_differences(blocks)
        overall = summary["old_value"]["overall"]
        self.assertAlmostEqual(overall["explained_variance"]["mean"], -0.025)
        self.assertEqual(overall["explained_variance"]["positive_blocks"], 1)
        self.assertEqual(overall["explained_variance"]["negative_blocks"], 1)
        self.assertAlmostEqual(overall["abs_bias"]["mean"], -0.10)
        self.assertEqual(overall["abs_bias"]["negative_blocks"], 2)

    def test_target_role_rejects_unknown_role(self) -> None:
        with self.assertRaises(ValueError):
            target_role({"id": "x", "role": "child", "arm": "unknown"})

    def test_bootstrap_paired_blocks_returns_finite_intervals(self) -> None:
        targets = [
            {"id": "p", "role": "parent"},
            {"id": "b1-mc", "role": "child", "arm": "mc", "block": "b1"},
            {"id": "b1-gae", "role": "child", "arm": "gae", "block": "b1"},
            {"id": "b2-mc", "role": "child", "arm": "mc", "block": "b2"},
            {"id": "b2-gae", "role": "child", "arm": "gae", "block": "b2"},
        ]
        records = {
            "b1-mc": _bootstrap_records(0.0),
            "b1-gae": _bootstrap_records(0.1),
            "b2-mc": _bootstrap_records(0.0),
            "b2-gae": _bootstrap_records(0.1),
        }
        result = bootstrap_paired_block_differences(
            targets, records, replicates=20, seed=7
        )
        self.assertEqual(result["replicates"], 20)
        for predictor in PREDICTORS:
            overall = result["predictors"][predictor]["overall"]
            for metric in (
                "explained_variance",
                "bias_prediction_minus_actual",
                "rmse",
                "calibration_slope_actual_on_prediction",
            ):
                interval = overall[metric]
                self.assertLessEqual(interval["ci95_low"], interval["ci95_high"])
                self.assertTrue(np.isfinite(interval["ci95_low"]))
                self.assertTrue(np.isfinite(interval["ci95_high"]))
            self.assertEqual(
                set(result["predictors"][predictor]["slices"]),
                set(SLICE_LABELS),
            )


if __name__ == "__main__":
    unittest.main()
