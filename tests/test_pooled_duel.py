from __future__ import annotations

import unittest

from ml.games import ALL_EVENTS
from ml.pooled_duel import extract_games, pool_screen, validate_screen


def _screen(
    value: float,
    seed: str,
    *,
    games_per_cell: int = 60,
    none_value: float | None = None,
) -> dict:
    results = []
    for players in range(2, 9):
        for event in ALL_EVENTS:
            value_for_event = none_value if event == "none" and none_value is not None else value
            per_game = [
                {
                    "candidate_normalized_score": value_for_event,
                    "incumbent_normalized_score": -value / (players - 1),
                    "candidate_first": 0.5,
                    "candidate_place": 2.0,
                    "candidate_rank_score": value_for_event * (players - 1),
                }
                for _ in range(games_per_cell)
            ]
            results.append(
                {
                    "players": players,
                    "event": event,
                    "games": games_per_cell,
                    "per_game": per_game,
                }
            )
    return {
        "games_per_cell": games_per_cell,
        "candidate_seats": 1,
        "seed": seed,
        "results": results,
    }


class PooledDuelTests(unittest.TestCase):
    def test_extract_and_validate_two_full_screens(self) -> None:
        first = _screen(2.0, "eval-a")
        second = _screen(4.0, "eval-b")
        validate_screen(first)
        validate_screen(second)
        arrays = extract_games(first)
        self.assertEqual(len(arrays["candidate"]), 3780)
        self.assertAlmostEqual(float(arrays["candidate"].mean()), 2.0)
        self.assertEqual({int(value) for value in arrays["players"]}, set(range(2, 9)))
        result = pool_screen(
            [first, second],
            labels=["s1", "s2"],
            bootstrap_samples=20,
            bootstrap_seed=5,
        )
        aggregate = result["pooled"]["aggregate"]
        self.assertAlmostEqual(aggregate["candidate_mean_normalized_score"], 3.0)
        self.assertEqual(aggregate["games"], 7560)
        self.assertTrue(result["gate"]["passes"])
        self.assertEqual(len(result["pooled"]["by_players"]), 7)
        self.assertEqual(len(result["pooled"]["by_event"]), 9)
        self.assertEqual(len(result["per_seed"]), 2)

    def test_gate_rejects_a_negative_training_seed(self) -> None:
        result = pool_screen(
            [_screen(5.0, "eval-a"), _screen(-1.0, "eval-b")],
            bootstrap_samples=20,
            bootstrap_seed=5,
        )
        self.assertFalse(
            result["gate"]["checks"]["both_training_seed_point_means_positive"]
        )
        self.assertFalse(result["gate"]["passes"])

    def test_confirm_checks_pooled_none_and_events_aggregates(self) -> None:
        good = pool_screen(
            [
                _screen(4.0, "eval-a", games_per_cell=120),
                _screen(4.0, "eval-b", games_per_cell=120),
            ],
            bootstrap_samples=20,
            bootstrap_seed=5,
            confirm=True,
        )
        self.assertEqual(good["pooled"]["aggregate"]["games"], 15120)
        self.assertEqual(good["pooled"]["aggregate_none"]["games"], 1680)
        self.assertEqual(good["pooled"]["aggregate_events"]["games"], 13440)
        self.assertTrue(good["gate"]["passes"])

        bad_none = pool_screen(
            [
                _screen(4.0, "eval-a", games_per_cell=120, none_value=-5.0),
                _screen(4.0, "eval-b", games_per_cell=120, none_value=-5.0),
            ],
            bootstrap_samples=20,
            bootstrap_seed=5,
            confirm=True,
        )
        self.assertFalse(
            bad_none["gate"]["checks"]["pooled_none_ci_low_gt_zero"]
        )
        self.assertFalse(bad_none["gate"]["passes"])


if __name__ == "__main__":
    unittest.main()
