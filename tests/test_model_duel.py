from __future__ import annotations

import unittest

try:
    import torch

    from ml.duel import (
        evaluate_duel_cell,
        play_duel_game,
        summarize_duel_cells,
    )
    from ml.engine import EngineClient
    from ml.model import ModelConfig, PolicyValueNet

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class ModelDuelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = EngineClient()
        torch.manual_seed(23)
        cls.candidate = PolicyValueNet(ModelConfig(hidden_dim=8))
        cls.incumbent = PolicyValueNet(ModelConfig(hidden_dim=8))
        cls.candidate.eval()
        cls.incumbent.eval()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()

    def test_duel_game_records_both_models_and_normalized_scores(self) -> None:
        result = play_duel_game(
            self.client,
            self.candidate,
            self.incumbent,
            ["candidate", "incumbent"],
            seed="duel-smoke",
            event="none",
        )
        self.assertEqual(result["seat_controllers"], ["candidate", "incumbent"])
        self.assertEqual(len(result["rank_scores"]), 2)
        self.assertEqual(len(result["normalized_rank_scores"]), 2)
        for raw, normalized in zip(
            result["rank_scores"], result["normalized_rank_scores"]
        ):
            self.assertAlmostEqual(normalized, raw / 1.0)

    def test_duel_cell_has_per_game_records_and_summary_partitions(self) -> None:
        none_cell = evaluate_duel_cell(
            self.client,
            self.candidate,
            self.incumbent,
            players=2,
            event="none",
            games=2,
            seed_base="duel-test-a",
        )
        event_cell = evaluate_duel_cell(
            self.client,
            self.candidate,
            self.incumbent,
            players=3,
            event="valuable_one",
            games=1,
            seed_base="duel-test-b",
        )
        self.assertEqual(none_cell["games"], 2)
        self.assertEqual(len(none_cell["per_game"]), 2)
        self.assertEqual(none_cell["event"], "none")
        summary = summarize_duel_cells([none_cell, event_cell])
        self.assertEqual(summary["aggregate"]["games"], 3)
        self.assertEqual(summary["aggregate_none"]["games"], 2)
        self.assertEqual(summary["aggregate_events"]["games"], 1)
        self.assertEqual(
            [row["players"] for row in summary["by_players"]], [2, 3]
        )
        self.assertEqual(
            {row["event"] for row in summary["by_event"]},
            {"none", "valuable_one"},
        )
        self.assertGreaterEqual(
            summary["aggregate"]["candidate_normalized_ci95_low"],
            -100.0,
        )
        self.assertLessEqual(
            summary["aggregate"]["candidate_normalized_ci95_high"],
            100.0,
        )
        self.assertAlmostEqual(
            summary["aggregate"]["mean_normalized_gap"],
            summary["aggregate"]["candidate_mean_normalized_score"]
            - summary["aggregate"]["incumbent_mean_normalized_score"],
        )


if __name__ == "__main__":
    unittest.main()
