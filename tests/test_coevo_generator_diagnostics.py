from __future__ import annotations

import sys
import unittest

import numpy as np

try:
    import torch

    from ml.engine import EngineClient
    from ml.mixed_league import collect_mixed_league
    from ml.model import ModelConfig, PolicyValueNet
    from ml.signal_diagnostics import SignalDiagnosticPool
    from ml.signal_statistics import flatten_records

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class MixedLeagueDiagnosticRecordTests(unittest.TestCase):
    def test_diagnostic_records_do_not_change_rollout_and_cover_learner(self) -> None:
        torch.manual_seed(1801)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(1802)
        opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        client = EngineClient()
        try:
            common = dict(
                games=1,
                player_choices=(4,),
                temperature=1.0,
                seed_prefix="mixed-diagnostic-parity",
                event_choices=("none",),
            )
            torch.manual_seed(1804)
            baseline, baseline_stats = collect_mixed_league(
                client,
                model,
                [opponent],
                np.random.default_rng(1803),
                **common,
            )
            records: list[dict[str, object]] = []
            torch.manual_seed(1804)
            instrumented, stats = collect_mixed_league(
                client,
                model,
                [opponent],
                np.random.default_rng(1803),
                diagnostic_records=records,
                **common,
            )
        finally:
            client.close()
        for field in (
            "observations",
            "action_features",
            "actions",
            "action_counts",
            "old_log_probs",
            "old_values",
            "returns",
            "advantages",
            "trajectory_lengths",
        ):
            np.testing.assert_array_equal(
                getattr(instrumented, field),
                getattr(baseline, field),
                err_msg=f"诊断记录不应改变 {field}",
            )
        self.assertEqual(stats, baseline_stats)
        self.assertEqual(len(records), len(baseline.actions))
        self.assertGreater(len(records), 0)
        np.testing.assert_allclose(
            np.asarray([float(record["value"]) for record in records]),
            baseline.old_values,
            rtol=0.0,
            atol=0.0,
        )
        self.assertEqual(
            {int(record["players"]) for record in records},
            {4},
        )
        self.assertEqual(
            {str(record["event"]) for record in records},
            {"none"},
        )
        for record in records:
            self.assertIn("phase", record)
            self.assertIn("round", record)
            self.assertIn("alive", record)
            self.assertIn("decision_index", record)
            self.assertIn("seat_decisions", record)
            self.assertIn("return", record)
        # Every focal learner seat has one contiguous player-game record block.
        first = records[0]
        count = int(first["seat_decisions"])
        self.assertEqual(len(records), count)
        self.assertEqual(
            [int(record["decision_index"]) for record in records],
            list(range(count)),
        )
        # The standalone collector returns game-local diagnostics.  The pool
        # adds these provenance fields; add them here to exercise flattening.
        for record in records:
            record.update(
                {
                    "game_id": 0,
                    "batch": 0,
                    "task_index": 0,
                    "controller": "mixed_population",
                    "opponent_index": -1,
                }
            )
        flattened = flatten_records(records)
        self.assertEqual(len(flattened["value"]), len(records))
        np.testing.assert_allclose(
            flattened["value"], baseline.old_values.astype(np.float64)
        )
        self.assertEqual(float(flattened["return"][0]), float(baseline.returns[0]))


@unittest.skipUnless(
    TORCH_AVAILABLE and sys.platform == "linux",
    "fork 诊断池只在 Linux CPU 上测试",
)
class SignalDiagnosticEvolutionPoolTests(unittest.TestCase):
    def test_collect_evolution_returns_selfplay_and_mixed_scalar_records(self) -> None:
        torch.manual_seed(1811)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(1812)
        opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        with SignalDiagnosticPool(
            model, checkpoint_opponents=[opponent], workers=2
        ) as pool:
            records = pool.collect_evolution(
                np.random.default_rng(1813),
                iteration=0,
                games=4,
                selfplay_fraction=0.5,
                player_choices=(4,),
                event_choices=("none",),
                temperature=1.0,
            )
        self.assertGreater(len(records), 0)
        controllers = {str(record["controller"]) for record in records}
        self.assertEqual(controllers, {"selfplay", "mixed_population"})
        self.assertEqual(
            {int(record["opponent_index"]) for record in records if record["controller"] == "mixed_population"},
            {-1},
        )
        arrays = flatten_records(records)
        self.assertEqual(len(arrays["value"]), len(records))
        self.assertTrue(np.isfinite(arrays["value"]).all())
        self.assertTrue(np.isfinite(arrays["return"]).all())
        # Self-play records all seats; mixed-population records only the focal
        # learner seat.  Both should be present after this balanced split.
        self.assertGreater(int((arrays["controller"] == "selfplay").sum()), 0)
        self.assertGreater(
            int((arrays["controller"] == "mixed_population").sum()), 0
        )


if __name__ == "__main__":
    unittest.main()
