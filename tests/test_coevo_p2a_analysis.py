"""Tests for the fixed P2-A causal classification rule."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ml.coevo_p2a_analysis import analyze_confirmation, _mean_effect
from ml.coevo_p2a import load_protocol, paired_blocks

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "r1-coevolution-p2a.json"


def _summary(duel: list[float], mixed: list[float]) -> dict:
    protocol = load_protocol(PROTOCOL)
    comparisons = {}
    opponents = [row["id"] for row in protocol["confirmation"]["opponents"]]
    for index, block in enumerate(paired_blocks(protocol)):
        for role, short, sign in (("treatment", "T", 1.0), ("static", "S", -1.0)):
            du = 50.0 + sign * duel[index] / 2.0
            mi = 50.0 + sign * mixed[index] / 2.0
            comparisons[f"{short}-{block['id']}"] = {
                "duel": {
                    "overall": {"candidate_mean_normalized_score": du},
                    "by_opponent": [
                        {"opponent_id": name, "candidate_mean_normalized_score": du}
                        for name in opponents
                    ],
                },
                "mixed": {
                    "overall": {"candidate_mean_normalized_score": mi},
                    "by_players": [
                        {"players": players, "candidate_mean_normalized_score": mi}
                        for players in range(3, 9)
                    ],
                },
            }
    return {"comparisons": comparisons}


class CausalClassificationTests(unittest.TestCase):
    def test_mean_effect_is_fixed_t_interval_across_eight_blocks(self) -> None:
        result = _mean_effect([3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(result["n_blocks"], 8)
        self.assertAlmostEqual(result["mean"], 6.5)
        self.assertGreater(result["ci95_low"], 0)
        self.assertEqual(result["blocks_positive"], 8)

    def test_broad_requires_both_domains_ci_replicates_and_majorities(self) -> None:
        protocol = load_protocol(PROTOCOL)
        good_duel = [3, 4, 5, 6, 7, 8, 9, 10]
        good_mixed = [2, 3, 4, 5, 6, 7, 8, 9]
        result = analyze_confirmation(protocol, _summary(good_duel, good_mixed))
        self.assertEqual(result["classification"], "causal_broad_positive")
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["duel"]["positive_strata"], 6)
        self.assertEqual(result["mixed"]["positive_strata"], 6)
        self.assertTrue(all(result["criteria"].values()))

    def test_one_replicate_negative_prevents_broad(self) -> None:
        protocol = load_protocol(PROTOCOL)
        # Overall duel interval is positive, but replicate 1 has mean -1.
        result = analyze_confirmation(
            protocol,
            _summary([20, 20, 20, 20, -1, -1, -1, -1], [3, 4, 5, 6, 7, 8, 9, 10]),
        )
        self.assertGreater(result["duel"]["effect"]["ci95_low"], 0)
        self.assertLess(result["duel"]["replicate_means"]["1"], 0)
        self.assertEqual(result["classification"], "causal_partial_positive")

    def test_positive_points_with_ci_crossing_zero_are_only_partial(self) -> None:
        protocol = load_protocol(PROTOCOL)
        result = analyze_confirmation(
            protocol,
            _summary([5, 5, 5, 5, -4, -4, -4, -4], [5, 5, 5, 5, -4, -4, -4, -4]),
        )
        self.assertGreater(result["duel"]["effect"]["mean"], 0)
        self.assertGreater(result["mixed"]["effect"]["mean"], 0)
        self.assertLess(result["duel"]["effect"]["ci95_low"], 0)
        self.assertEqual(result["classification"], "causal_partial_positive")

    def test_no_positive_points_is_no_signal(self) -> None:
        protocol = load_protocol(PROTOCOL)
        result = analyze_confirmation(protocol, _summary([-1] * 8, [-1] * 8))
        self.assertEqual(result["classification"], "no_positive_signal")


if __name__ == "__main__":
    unittest.main()
