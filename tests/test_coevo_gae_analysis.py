from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from ml.coevo_gae_analysis import analyze_gae_protocol
from ml.coevo_gae_pilot import GAE_PROTOCOL


def _protocol():
    candidates = []
    for block in ("s0-a", "s0-b", "s1-a", "s1-b"):
        for arm in ("mc", "gae"):
            candidates.append(
                {
                    "id": f"{block}-{arm}",
                    "block": block,
                    "arm": arm,
                    "parent_ref": f"ref-{block}",
                }
            )
    return {"protocol": GAE_PROTOCOL, "gae_pilot": {"candidates": candidates}}


class GaeAnalysisTests(unittest.TestCase):
    def test_contrast_is_treatment_minus_control_relative_to_parent(self) -> None:
        def fake(_protocol, _out_dir, candidate, _parent):
            arm = candidate.split("-")[-1]
            value = {"mc": 0.25, "gae": 0.75}[arm]
            return {
                "duel": [value] * 2,
                "mixed": [value] * 2,
                "pooled": [value] * 4,
            }

        with patch("ml.coevo_gae_analysis._delta_rows", side_effect=fake):
            result = analyze_gae_protocol(_protocol(), Path("."))
        row = result["contrasts"]["gae_minus_mc"]
        self.assertAlmostEqual(row["domains"]["pooled"]["mean"], 0.5)
        self.assertAlmostEqual(row["domains"]["duel"]["mean"], 0.5)
        self.assertAlmostEqual(row["domains"]["mixed"]["mean"], 0.5)
        self.assertEqual(row["positive_blocks"], 4)
        self.assertEqual(row["classification"], "replicated_positive_signal")
        self.assertFalse(result["promotion_or_default_change"])
        self.assertFalse(result["generator_restored"])

    def test_noise_or_one_domain_negative_is_not_confirmed(self) -> None:
        def fake(_protocol, _out_dir, candidate, _parent):
            arm = candidate.split("-")[-1]
            if arm == "mc":
                return {"duel": [0.0] * 2, "mixed": [0.0] * 2, "pooled": [0.0] * 4}
            return {
                "duel": [-1.0, 1.0],
                "mixed": [-1.0, 1.0],
                "pooled": [-1.0, 1.0, -1.0, 1.0],
            }

        with patch("ml.coevo_gae_analysis._delta_rows", side_effect=fake):
            result = analyze_gae_protocol(_protocol(), Path("."))
        self.assertEqual(
            result["contrasts"]["gae_minus_mc"]["classification"], "not_confirmed"
        )

    def test_bad_protocol_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_gae_protocol({"protocol": "wrong"}, Path("."))


if __name__ == "__main__":
    unittest.main()
