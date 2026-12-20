from __future__ import annotations

import copy
import unittest

from ml.games import ALL_EVENTS
from ml.r1k_analysis import (
    BLOCK_LABELS,
    EVALUATION_SEEDS,
    analyze_blocks,
    validate_block,
)


def synthetic_block(label: str, values: dict[str, float] | float) -> dict:
    seed_label = label.split("-", 1)[0]
    results = []
    cells = []
    for players in range(2, 9):
        for event in ALL_EVENTS:
            value = values[event] if isinstance(values, dict) else values
            incumbent = -value / (players - 1)
            per_game = [
                {
                    "candidate_normalized_score": float(value),
                    "incumbent_normalized_score": float(incumbent),
                    "candidate_first": float(value > 0),
                    "candidate_place": float(1 if value > 0 else players),
                    "candidate_rank_score": float(value * (players - 1)),
                }
                for _ in range(60)
            ]
            results.append(
                {
                    "players": players,
                    "event": event,
                    "candidate_seats": 1,
                    "games": 60,
                    # These summary fields are not used by the analysis, but
                    # keeping them plausible catches accidental key reliance.
                    "candidate_mean_normalized_score": float(value),
                    "per_game": per_game,
                }
            )
            cells.append([players, event])
    return {
        "seed": EVALUATION_SEEDS[label],
        "games_per_cell": 60,
        "candidate_seats": 1,
        "candidate": f"/root/autodl-tmp/r1k-runs/r1k-fromzero-v6-{seed_label}/latest.pt",
        "incumbent": f"/root/autodl-tmp/r1k-runs/r1k-fromzero-v5-{seed_label}/latest.pt",
        "cells": cells,
        "results": results,
    }


def synthetic_blocks(s1: float, s2: float) -> list[dict]:
    return [
        {
            "label": label,
            "training_seed": label.split("-", 1)[0],
            "eval_replicate": int(label.rsplit("eval", 1)[1]),
            "summary": synthetic_block(
                label, s1 if label.startswith("s1") else s2
            ),
        }
        for label in BLOCK_LABELS
    ]


class R1KAnalysisTests(unittest.TestCase):
    def test_supported_pooling_counts_and_determinism(self) -> None:
        blocks = synthetic_blocks(10.0, 2.0)
        first = analyze_blocks(blocks, bootstrap_samples=40)
        second = analyze_blocks(blocks, bootstrap_samples=40)
        self.assertEqual(first, second)
        self.assertEqual(first["pooled"]["games"], 15120)
        self.assertAlmostEqual(first["pooled"]["candidate_mean_normalized_score"], 6.0)
        self.assertEqual(first["per_training_seed"][0]["games"], 7560)
        self.assertEqual(first["per_training_seed"][1]["games"], 7560)
        self.assertTrue(
            all(row["games"] == 2160 for row in first["by_players"])
        )
        self.assertEqual(len(first["by_event"]), 9)
        self.assertTrue(all(row["games"] == 1680 for row in first["by_event"]))
        self.assertEqual(first["decision"], "supported")
        self.assertTrue(first["gate"]["all_pass"])
        self.assertEqual(len(first["blocks"]), 4)

    def test_mixed_evidence_when_pooled_positive_but_seed_negative(self) -> None:
        result = analyze_blocks(
            synthetic_blocks(10.0, -5.0), bootstrap_samples=20
        )
        self.assertGreater(result["pooled"]["candidate_normalized_ci95_low"], 0)
        self.assertFalse(
            result["gate"]["checks"]["both_training_seed_point_means_positive"]
        )
        self.assertEqual(result["decision"], "mixed_evidence")

    def test_uncertain_at_zero_and_worse_when_entirely_negative(self) -> None:
        zero = analyze_blocks(synthetic_blocks(0.0, 0.0), bootstrap_samples=20)
        self.assertEqual(zero["decision"], "uncertain")
        negative = analyze_blocks(
            synthetic_blocks(-10.0, -10.0), bootstrap_samples=20
        )
        self.assertEqual(negative["decision"], "v6_worse")
        self.assertFalse(
            negative["gate"]["checks"]["all_16_marginal_ci95_high_ge_minus5"]
        )

    def test_marginal_gate_uses_all_players_and_events(self) -> None:
        values = {event: 10.0 for event in ALL_EVENTS}
        values["april_fool"] = -10.0
        blocks = [
            {
                **block,
                "summary": synthetic_block(
                    block["label"],
                    values,
                ),
            }
            for block in synthetic_blocks(10.0, 10.0)
        ]
        result = analyze_blocks(blocks, bootstrap_samples=20)
        self.assertFalse(
            result["gate"]["checks"]["all_16_marginal_ci95_high_ge_minus5"]
        )
        self.assertEqual(result["decision"], "mixed_evidence")
        april = next(row for row in result["by_event"] if row["event"] == "april_fool")
        self.assertAlmostEqual(april["candidate_mean_normalized_score"], -10.0)

    def test_validation_rejects_wrong_seed_path_or_missing_cell(self) -> None:
        block = synthetic_block(BLOCK_LABELS[0], 1.0)
        validate_block(block, BLOCK_LABELS[0])
        wrong_seed = copy.deepcopy(block)
        wrong_seed["seed"] = "wrong"
        with self.assertRaises(ValueError):
            validate_block(wrong_seed, BLOCK_LABELS[0])
        wrong_path = copy.deepcopy(block)
        wrong_path["candidate"] = wrong_path["candidate"].replace("v6-s1", "v5-s1")
        with self.assertRaises(ValueError):
            validate_block(wrong_path, BLOCK_LABELS[0])
        missing = copy.deepcopy(block)
        missing["results"].pop()
        missing["cells"].pop()
        with self.assertRaises(ValueError):
            validate_block(missing, BLOCK_LABELS[0])


if __name__ == "__main__":
    unittest.main()
