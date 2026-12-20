from __future__ import annotations

import unittest

from ml.coevo_qd_archive_v2 import (
    decide_generation,
    initial_state,
    novelty_tv_threshold,
    quality_gate_fields,
)


NAMES = [
    "A",
    "B",
    "C",
    "D",
    "t_replace",
    "t_add",
    "t_other",
    "t_novweak",
]


def behavior():
    matrix = [[0.0] * len(NAMES) for _ in NAMES]
    index = {name: i for i, name in enumerate(NAMES)}

    def put(left, right, value):
        matrix[index[left]][index[right]] = value
        matrix[index[right]][index[left]] = value

    for left, right in [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("C", "D")]:
        put(left, right, 0.20)
    for member, value in {"A": 0.05, "B": 0.30, "C": 0.31, "D": 0.32}.items():
        put("t_replace", member, value)
    for member, value in {"A": 0.15, "B": 0.25, "C": 0.27, "D": 0.30}.items():
        put("t_add", member, value)
    for member, value in {"A": 0.17, "B": 0.06, "C": 0.31, "D": 0.32}.items():
        put("t_other", member, value)
    for member, value in {"A": 0.14, "B": 0.29, "C": 0.30, "D": 0.33}.items():
        put("t_novweak", member, value)
    return {"names": NAMES, "matrix_tv": matrix}


def state():
    return {
        "protocol": "r1-coevolution-qd-archive-v2",
        "generation_completed": 0,
        "archive": ["A", "B", "C", "D"],
        "history": [],
        "slots": [
            {"slot": 0, "lineage": 0, "parent": "A", "parent_generation": 0},
            {"slot": 1, "lineage": 1, "parent": "B", "parent_generation": 0},
        ],
        "novelty_tv_threshold": 0.12,
    }


def contrast(
    duel_gain=1.0,
    mixed_gain=1.0,
    pooled_low=0.2,
    pooled_gain=1.0,
):
    return {
        "duel": {
            "overall": {
                "mean_paired_gain": duel_gain,
                "ci95_low": duel_gain - 0.5,
                "ci95_high": duel_gain + 0.5,
            }
        },
        "mixed": {
            "overall": {
                "mean_paired_gain": mixed_gain,
                "ci95_low": mixed_gain - 0.5,
                "ci95_high": mixed_gain + 0.5,
            }
        },
        "pooled": {
            "mean_paired_gain": pooled_gain,
            "ci95_low": pooled_low,
            "ci95_high": pooled_gain + 1.0,
        },
    }


def child(name, slot, parent, **quality):
    return {
        "id": name,
        "slot": slot,
        "parent": parent,
        "generation": 1,
        "incumbent_contrast": contrast(**quality),
    }


class QDArchiveV2Tests(unittest.TestCase):
    def test_initial_state_uses_same_archive_and_first_two_slots(self):
        old = {
            "initial_archive": ["A", "B", "C", "D"],
            "initial_slots": [
                {"slot": 0, "parent": "A", "opponents": ["B", "C", "D"]},
                {"slot": 1, "parent": "B", "opponents": ["A", "C", "D"]},
                {"slot": 2, "parent": "C", "opponents": ["A", "B", "D"]},
                {"slot": 3, "parent": "D", "opponents": ["A", "B", "C"]},
            ],
        }
        value = initial_state(old)
        self.assertEqual(value["archive"], ["A", "B", "C", "D"])
        self.assertEqual([s["slot"] for s in value["slots"]], [0, 1])
        self.assertEqual(value["slots"][1]["opponents"], ["A", "C", "D"])
        self.assertEqual(value["history"], [])

    def test_quality_gate_needs_both_domains_positive_and_pooled_ci_lower_positive(self):
        self.assertTrue(quality_gate_fields(contrast())["passes_quality_gate"])
        self.assertFalse(
            quality_gate_fields(contrast(pooled_low=-0.01))["passes_quality_gate"]
        )
        self.assertFalse(
            quality_gate_fields(contrast(duel_gain=0.0))["passes_quality_gate"]
        )
        self.assertFalse(
            quality_gate_fields(contrast(mixed_gain=-0.1))["passes_quality_gate"]
        )

    def test_near_quality_child_replaces_own_incumbent_and_old_elite_is_kept(self):
        out = decide_generation(
            behavior(),
            state(),
            [child("t_replace", 0, "A")],
        )
        decision = out["decisions"][0]
        self.assertEqual(decision["action"], "replace_elite")
        self.assertEqual(decision["nearest_active"], "A")
        self.assertAlmostEqual(decision["min_tv_to_active_before"], 0.05)
        self.assertEqual(out["archive_after"][0], "t_replace")
        self.assertNotIn("A", out["archive_after"])
        self.assertEqual(out["slots_after"][0]["parent"], "t_replace")
        self.assertEqual(out["slots_after"][1]["parent"], "B")
        self.assertEqual(out["history_after"][0]["id"], "A")
        self.assertEqual(out["history_after"][0]["replacement"], "t_replace")
        self.assertNotIn("A", out["slots_after"][0]["opponents"])

    def test_novel_quality_child_is_added_without_evicting_parent(self):
        out = decide_generation(
            behavior(),
            state(),
            [child("t_add", 1, "B")],
        )
        decision = out["decisions"][0]
        self.assertEqual(decision["action"], "add_niche")
        self.assertEqual(decision["nearest_active"], "A")
        self.assertAlmostEqual(decision["min_tv_to_active_before"], 0.15)
        self.assertEqual(out["archive_after"], ["A", "B", "C", "D", "t_add"])
        self.assertEqual(out["slots_after"][1]["parent"], "B")
        self.assertEqual(out["history_after"], [])
        self.assertNotIn("t_add", [s["parent"] for s in out["slots_after"]])

    def test_new_niche_does_not_replace_other_slot_or_become_a_slot(self):
        out = decide_generation(
            behavior(),
            state(),
            [child("t_replace", 0, "A"), child("t_add", 1, "B")],
        )
        by_id = {row["id"]: row for row in out["decisions"]}
        self.assertEqual(by_id["t_replace"]["action"], "replace_elite")
        self.assertEqual(by_id["t_add"]["action"], "add_niche")
        self.assertEqual(out["counts"]["replace_elite"], 1)
        self.assertEqual(out["counts"]["add_niche"], 1)
        self.assertEqual(out["archive_after"], ["t_replace", "B", "C", "D", "t_add"])
        self.assertEqual(out["slots_after"][1]["parent"], "B")
        self.assertEqual(len(out["slots_after"]), 2)
        self.assertEqual(out["history_after"][0]["id"], "A")

    def test_quality_child_near_another_representative_changes_nothing(self):
        out = decide_generation(
            behavior(),
            state(),
            [child("t_other", 0, "A")],
        )
        self.assertEqual(
            out["decisions"][0]["action"], "no_change_near_other_representative"
        )
        self.assertEqual(out["archive_after"], ["A", "B", "C", "D"])
        self.assertEqual(out["slots_after"][0]["parent"], "A")

    def test_novel_but_quality_failed_child_is_not_added(self):
        out = decide_generation(
            behavior(),
            state(),
            [child("t_novweak", 1, "B", pooled_low=-0.1)],
        )
        self.assertEqual(
            out["decisions"][0]["action"],
            "no_change_novel_but_quality_gate_failed",
        )
        self.assertTrue(out["decisions"][0]["passes_novelty"])
        self.assertFalse(out["decisions"][0]["passes_quality_gate"])
        self.assertEqual(out["archive_after"], ["A", "B", "C", "D"])
        self.assertEqual(out["history_after"], [])

    def test_threshold_attempt_to_change_is_rejected(self):
        changed = state()
        changed["novelty_tv_threshold"] = 0.10
        with self.assertRaises(ValueError):
            novelty_tv_threshold(changed)

    def test_child_id_and_parent_must_match_existing_state(self):
        with self.assertRaises(ValueError):
            decide_generation(
                behavior(),
                state(),
                [child("t_replace", 1, "A")],
            )
        with self.assertRaises(ValueError):
            decide_generation(
                behavior(),
                state(),
                [child("A", 0, "A")],
            )


if __name__ == "__main__":
    unittest.main()
