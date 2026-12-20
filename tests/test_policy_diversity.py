from __future__ import annotations

import unittest

try:
    import numpy as np
    import torch

    from ml.policy_diversity import (
        pair_indices,
        policy_row_diagnostics,
        summarize_records,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class PolicyDiversityTests(unittest.TestCase):
    def test_policy_row_metrics_match_hand_calculation(self) -> None:
        probabilities = np.asarray(
            [
                [[0.7, 0.2, 0.1, 0.0], [0.5, 0.5, 0.0, 0.0]],
                [[0.2, 0.7, 0.1, 0.0], [0.4, 0.4, 0.2, 0.0]],
                [[0.7, 0.2, 0.1, 0.0], [0.5, 0.5, 0.0, 0.0]],
            ],
            dtype=np.float32,
        )
        logits = np.where(
            probabilities > 0,
            np.log(np.where(probabilities > 0, probabilities, 1.0)),
            -1.0e9,
        )
        log_probabilities = torch.log_softmax(torch.from_numpy(logits), dim=-1)
        pairs = torch.tensor(pair_indices(3), dtype=torch.long)
        result = policy_row_diagnostics(log_probabilities, pairs)
        self.assertEqual(result["top_index"].tolist(), [[0, 1, 0], [0, 0, 0]])
        np.testing.assert_allclose(result["top_probability"][:, 0], [0.7, 0.5])
        np.testing.assert_allclose(result["tv"][0], [0.5, 0.0, 0.5])
        self.assertEqual(result["different"][0].tolist(), [True, False, True])
        expected_entropy = -np.sum(
            probabilities * np.log(np.where(probabilities > 0, probabilities, 1.0)),
            axis=-1,
        ).T
        np.testing.assert_allclose(result["entropy"], expected_entropy, atol=1e-6)

    def test_summary_preserves_rows_and_reports_simple_means(self) -> None:
        rows = 8
        game_id = np.asarray([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
        players = np.asarray([2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int8)
        event_index = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
        phase = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
        entropy = np.column_stack(
            [np.linspace(0.1, 0.8, rows), np.linspace(0.8, 0.1, rows)]
        ).astype(np.float32)
        top_probability = np.column_stack(
            [np.linspace(0.5, 0.9, rows), np.linspace(0.9, 0.5, rows)]
        ).astype(np.float32)
        top_index = np.asarray([[0, 1]] * rows, dtype=np.int16)
        tv = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]
        different = np.asarray([False] * rows)[:, None]
        summary = summarize_records(
            game_id=game_id,
            players=players,
            event_index=event_index,
            phase=phase,
            entropy=entropy,
            top_probability=top_probability,
            top_index=top_index,
            tv=tv,
            different=different,
            model_names=["a", "b"],
            pair_names=["a | b"],
            phase_names=["initial", "normal", "selection"],
            bootstrap_samples=20,
            bootstrap_seed=5,
        )
        self.assertEqual(summary["actual"]["games"], 4)
        self.assertEqual(summary["actual"]["decisions"], rows)
        self.assertEqual(summary["actual"]["cells"], 2)
        self.assertEqual(summary["actual"]["games_by_cell_min"], 2)
        self.assertEqual(summary["actual"]["decisions_by_phase"]["initial"], 4)
        self.assertAlmostEqual(
            summary["models"][0]["mean_policy_entropy_nats"]["estimate"],
            float(entropy[:, 0].mean()),
        )
        self.assertAlmostEqual(
            summary["pairs"][0]["mean_tv"]["estimate"], float(tv[:, 0].mean())
        )
        self.assertEqual(
            summary["pairs"][0]["top1_disagreement_rate"]["estimate"], 0.0
        )
        self.assertEqual(summary["by_phase"]["selection"]["decisions"], 0)
        for value in summary["models"][0]["mean_policy_entropy_nats"].values():
            self.assertTrue(np.isfinite(value))
        again = summarize_records(
            game_id=game_id,
            players=players,
            event_index=event_index,
            phase=phase,
            entropy=entropy,
            top_probability=top_probability,
            top_index=top_index,
            tv=tv,
            different=different,
            model_names=["a", "b"],
            pair_names=["a | b"],
            phase_names=["initial", "normal", "selection"],
            bootstrap_samples=20,
            bootstrap_seed=5,
        )
        self.assertEqual(summary, again)

    def test_invalid_perfectly_identical_is_allowed_but_out_of_range_tv_fails(self) -> None:
        rows = 2
        with self.assertRaises(ValueError):
            summarize_records(
                game_id=np.asarray([0, 1], dtype=np.int32),
                players=np.asarray([2, 2], dtype=np.int8),
                event_index=np.asarray([0, 0], dtype=np.int8),
                phase=np.asarray([0, 0], dtype=np.int8),
                entropy=np.zeros((rows, 2), dtype=np.float32),
                top_probability=np.ones((rows, 2), dtype=np.float32),
                top_index=np.zeros((rows, 2), dtype=np.int16),
                tv=np.asarray([[1.1], [0.0]], dtype=np.float32),
                different=np.zeros((rows, 1), dtype=bool),
                model_names=["a", "b"],
                pair_names=["a | b"],
                phase_names=["initial", "normal", "selection"],
                bootstrap_samples=5,
                bootstrap_seed=1,
            )


if __name__ == "__main__":
    unittest.main()
