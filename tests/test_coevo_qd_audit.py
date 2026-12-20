from __future__ import annotations

import math
import unittest

from ml.coevo_qd_audit import (
    behavior_diversity,
    group_profile_summary,
    quality_table,
    two_way_profiles,
)


class CevoQDAuditTests(unittest.TestCase):
    def test_two_way_profiles_removes_shared_difficulty_and_general_level(self):
        rows = {
            "A": {"easy": [10.0] * 9, "hard": [20.0] * 9},
            "B": {"easy": [30.0] * 9, "hard": [10.0] * 9},
        }
        out = two_way_profiles(rows, ["A", "B"], ["easy", "hard"])
        self.assertEqual(out["matrix"], {"A": [10.0, 20.0], "B": [30.0, 10.0]})
        self.assertAlmostEqual(out["interaction"]["A"][0], -7.5)
        self.assertAlmostEqual(out["interaction"]["B"][0], 7.5)
        self.assertAlmostEqual(out["per_target"]["A"]["interaction_rms"], 7.5)
        self.assertGreater(out["per_target"]["A"]["excess_interaction_rms"], 0)
        pair = out["pairs"][0]
        self.assertAlmostEqual(pair["correlation"], -1.0)
        self.assertEqual(len(out["strong_reversals"]), 1)
        group = group_profile_summary(out, ["A", "B"])
        self.assertAlmostEqual(group["mean_pair_centered_distance"], math.sqrt(450.0))

    def test_two_way_profiles_additive_shared_difficulty_has_no_excess(self):
        # Every target has the same +10 difficulty effect and identical
        # observations within cells: after double centering only zero remains.
        rows = {
            "A": {"easy": [0.0] * 5, "hard": [10.0] * 5},
            "B": {"easy": [100.0] * 5, "hard": [110.0] * 5},
        }
        out = two_way_profiles(rows, ["A", "B"], ["easy", "hard"])
        self.assertLess(abs(out["per_target"]["A"]["interaction_rms"]), 1e-12)
        self.assertEqual(out["per_target"]["A"]["excess_interaction_rms"], 0.0)

    def test_quality_table_pairs_default_with_same_opponent_not_same_seed_only(self):
        seed = "same-seed-for-every-opponent"

        def row(opponent: str, score: float, target: str = "candidate") -> dict:
            return {
                "seed": seed,
                "seat_model_ids": [opponent, target],
                "target_seat": 1,
                "target_normalized_score": score,
                "target_is_first": score > 0,
            }

        rows = {
            "default": [row("easy", 10.0, "default"), row("hard", -20.0, "default")],
            "candidate": [row("easy", 30.0), row("hard", 0.0)],
        }
        out = quality_table(rows, "default", ["candidate"], "duel")
        self.assertAlmostEqual(out["candidate"]["mean_score"], 15.0)
        self.assertAlmostEqual(out["candidate"]["mean_paired_gain_vs_default"], 20.0)
        self.assertAlmostEqual(
            out["candidate"]["by_stratum"]["easy"]["mean_paired_gain_vs_default"], 20.0
        )
        self.assertAlmostEqual(
            out["candidate"]["by_stratum"]["hard"]["mean_paired_gain_vs_default"], 20.0
        )

    def test_behavior_diversity_groups_and_movements(self):
        names = [f"G0-L{i}" for i in range(4)]
        for r in (0, 1):
            for kind in ("G1", "G2T", "G2S", "G3T", "G3S"):
                names.extend(f"{kind}-r{r}-L{l}" for l in range(4))
        n = len(names)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(4):
            for j in range(i + 1, 4):
                matrix[i][j] = matrix[j][i] = 1.0
        out = behavior_diversity({"names": names, "matrix_tv": matrix})
        self.assertAlmostEqual(out["groups"]["G0"]["summary"]["mean"], 1.0)
        self.assertEqual(out["groups"]["G1-r0"]["summary"]["mean"], 0.0)
        self.assertEqual(
            out["movement_comparisons"]["G1_to_G2"]["T_minus_S"]["mean"], 0.0
        )
        self.assertEqual(out["all_g3_pair_tv"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
