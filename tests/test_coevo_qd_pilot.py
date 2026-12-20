from __future__ import annotations

import unittest

from ml.coevo_qd_pilot import (
    decide_generation,
    farthest_opponents,
    initial_slots,
    target_to_behavior,
)


def toy_behavior():
    names = ["A", "B", "C", "D", "child1", "child2"]
    distances = {
        ("A", "B"): 0.20,
        ("A", "C"): 0.25,
        ("A", "D"): 0.30,
        ("B", "C"): 0.21,
        ("B", "D"): 0.22,
        ("C", "D"): 0.23,
        ("child1", "A"): 0.13,
        ("child1", "B"): 0.15,
        ("child1", "C"): 0.25,
        ("child1", "D"): 0.25,
        ("child2", "A"): 0.05,
        ("child2", "B"): 0.05,
        ("child2", "C"): 0.05,
        ("child2", "D"): 0.05,
    }
    matrix = [[0.0] * len(names) for _ in names]
    index = {name: i for i, name in enumerate(names)}
    for (a, b), value in distances.items():
        matrix[index[a]][index[b]] = matrix[index[b]][index[a]] = value
    return {"names": names, "matrix_tv": matrix}


class QDPilotTests(unittest.TestCase):
    def test_target_names_map_to_behavior_row(self):
        self.assertEqual(target_to_behavior("T-r0-L3"), "G3T-r0-L3")
        self.assertEqual(target_to_behavior("S-r1-L1"), "G3S-r1-L1")

    def test_farthest_opponents_are_deterministic_and_exclude_parent(self):
        behavior = toy_behavior()
        self.assertEqual(farthest_opponents(behavior, "A", ["A", "B", "C", "D"]), ["D", "C", "B"])

    def test_initial_slot_selection_is_by_observed_mean_gain_within_lineage(self):
        audit = {"quality": {"duel": {}, "mixed": {}}}
        names = []
        for l in range(4):
            names += [f"G3T-r0-L{l}", f"G3S-r0-L{l}"]
        for i, name in enumerate(names):
            audit["quality"]["duel"][name[2:]] = {"mean_paired_gain_vs_default": i + 1.0}
            audit["quality"]["mixed"][name[2:]] = {"mean_paired_gain_vs_default": i + 1.0}
        n = len(names)
        matrix = [[0.0] * n for _ in names]
        for i in range(n):
            for j in range(i + 1, n):
                matrix[i][j] = matrix[j][i] = 0.1 + 0.01 * ((i * 7 + j) % 11)
        behavior = {"names": names, "matrix_tv": matrix}
        slots = initial_slots(behavior, behavior["names"], audit)
        self.assertEqual(slots[0]["parent"], "G3S-r0-L0")
        self.assertEqual(len(slots), 4)
        self.assertTrue(all(len(slot["opponents"]) == 3 for slot in slots))
        self.assertTrue(all(slot["parent"] not in slot["opponents"] for slot in slots))

    def test_admission_needs_both_quality_and_novelty_and_keeps_elites(self):
        behavior = toy_behavior()
        archive = ["A", "B", "C", "D"]
        slots = [{"slot": 0, "parent": "A"}, {"slot": 1, "parent": "B"}]
        children = [
            {"id": "child1", "parent": "A", "duel_gain": 1.0, "mixed_gain": 1.0},
            {"id": "child2", "parent": "B", "duel_gain": 1.0, "mixed_gain": 1.0},
        ]
        out = decide_generation(behavior, archive, slots, children, novelty_tv=0.12)
        by_id = {d["id"]: d for d in out["decisions"]}
        self.assertTrue(by_id["child1"]["admitted"])
        self.assertAlmostEqual(by_id["child1"]["min_tv_to_archive_before"], 0.13)
        self.assertFalse(by_id["child2"]["passes_novelty"])
        self.assertFalse(by_id["child2"]["admitted"])
        self.assertEqual(out["archive_after"], archive + ["child1"])
        self.assertEqual(out["slots_after"][0]["parent"], "child1")
        self.assertEqual(out["slots_after"][1]["parent"], "B")
        self.assertNotIn("B", out["slots_after"][1]["opponents"])
        self.assertNotIn("child1", farthest_opponents(behavior, "A", archive))


if __name__ == "__main__":
    unittest.main()
