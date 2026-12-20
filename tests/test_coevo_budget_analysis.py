from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from ml.coevo_budget_analysis import analyze_budget_protocol
from ml.coevo_budget_pilot import BUDGET_PROTOCOL


def _protocol():
    candidates = []
    for block in ("s0-a", "s0-b", "s1-a", "s1-b"):
        for arm in ("baseline24", "wide24", "long96"):
            candidates.append(
                {
                    "id": f"{block}-{arm}",
                    "block": block,
                    "arm": arm,
                    "parent_ref": f"ref-{block}",
                }
            )
    return {
        "protocol": BUDGET_PROTOCOL,
        "budget_pilot": {"candidates": candidates},
    }


class BudgetAnalysisTests(unittest.TestCase):
    def test_contrasts_are_left_minus_right_and_use_preregistered_read(self):
        values = {
            "baseline24": {"duel": 0.0, "mixed": 0.0, "pooled": 0.0},
            "wide24": {"duel": 2.0, "mixed": 1.0, "pooled": 1.6},
            "long96": {"duel": 1.0, "mixed": 1.0, "pooled": 1.0},
        }

        def fake(_protocol, _out_dir, candidate, parent):
            arm = candidate.split("-")[-1]
            rows = values[arm]
            return {
                "duel": [rows["duel"]] * 2,
                "mixed": [rows["mixed"]] * 2,
                "pooled": [rows["pooled"]] * 4,
            }

        with patch("ml.coevo_budget_analysis._delta_rows", side_effect=fake):
            result = analyze_budget_protocol(_protocol(), Path("."))
        contrasts = result["contrasts"]
        self.assertAlmostEqual(
            contrasts["wide24_minus_base24"]["domains"]["pooled"]["mean"], 1.6
        )
        self.assertAlmostEqual(
            contrasts["wide24_minus_long96"]["domains"]["pooled"]["mean"], 0.6
        )
        self.assertEqual(
            contrasts["wide24_minus_base24"]["classification"],
            "replicated_positive_signal",
        )
        self.assertEqual(
            contrasts["wide24_minus_long96"]["classification"], "descriptive_only"
        )

    def test_noise_direction_cannot_be_called_positive(self):
        def fake(_protocol, _out_dir, candidate, parent):
            arm = candidate.split("-")[-1]
            value = {"baseline24": 0.0, "wide24": 1.0, "long96": -1.0}[arm]
            return {
                "duel": [value, -value],
                "mixed": [-value, value],
                "pooled": [value, -value, -value, value],
            }

        with patch("ml.coevo_budget_analysis._delta_rows", side_effect=fake):
            result = analyze_budget_protocol(_protocol(), Path("."))
        self.assertEqual(
            result["contrasts"]["wide24_minus_base24"]["classification"],
            "not_confirmed",
        )

    def test_bad_protocol_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_budget_protocol({"protocol": "wrong"}, Path("."))


if __name__ == "__main__":
    unittest.main()
