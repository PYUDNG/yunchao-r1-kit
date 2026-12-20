from __future__ import annotations

import sys
import unittest

import numpy as np

from ml.credit_assignment import (
    advantage_summary,
    trajectory_targets,
    validate_gae_options,
)

try:
    import torch

    from ml.engine import EngineClient
    from ml.league import collect_checkpoint_league, collect_league
    from ml.mixed_league import collect_mixed_league
    from ml.model import ModelConfig, PolicyValueNet
    from ml.parallel import PersistentRolloutPool, plan_rollout_tasks
    from ml.ppo import ppo_update
    from ml.rollout import RolloutBatch, collect_selfplay, merge_batches

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class GaeMathTests(unittest.TestCase):
    def test_hand_computed_example_with_terminal_anchor(self) -> None:
        values = np.asarray([70.0, 72.0, 65.0])
        returns, advantages = trajectory_targets(
            values,
            80.0,
            gae_lambda=0.5,
            gamma=1.0,
            dtype=np.float64,
        )
        np.testing.assert_allclose(advantages, [2.25, 0.5, 15.0])
        np.testing.assert_allclose(returns, [72.25, 72.5, 80.0])
        np.testing.assert_allclose(returns - values, advantages)

    def test_lambda_one_and_gamma_one_recovers_terminal_return_exactly(self) -> None:
        values = np.asarray([0.2, 0.4, -0.1], dtype=np.float32)
        returns, advantages = trajectory_targets(
            values, np.float32(1.0), gae_lambda=1.0, gamma=1.0
        )
        np.testing.assert_array_equal(returns, np.ones(3, dtype=np.float32))
        np.testing.assert_array_equal(
            advantages, np.ones(3, dtype=np.float32) - values
        )

    def test_lambda_zero_is_one_step_prediction_change(self) -> None:
        values = np.asarray([0.2, 0.4, -0.1], dtype=np.float64)
        returns, advantages = trajectory_targets(
            values, 1.0, gae_lambda=0.0, gamma=1.0, dtype=np.float64
        )
        np.testing.assert_allclose(advantages, [0.2, -0.5, 1.1])
        np.testing.assert_allclose(returns, [0.4, -0.1, 1.0])

    def test_discount_applies_to_bootstraps_and_terminal_reward(self) -> None:
        values = np.asarray([1.0, 2.0], dtype=np.float64)
        returns, advantages = trajectory_targets(
            values, 3.0, gae_lambda=1.0, gamma=0.9, dtype=np.float64
        )
        np.testing.assert_allclose(returns, [2.7, 3.0])
        np.testing.assert_allclose(advantages, [1.7, 1.0])

    def test_single_decision_always_gets_actual_terminal_target(self) -> None:
        for gae_lambda in (0.0, 0.5, 1.0):
            returns, advantages = trajectory_targets(
                np.asarray([-0.25], dtype=np.float32),
                0.75,
                gae_lambda=gae_lambda,
                gamma=1.0,
            )
            np.testing.assert_allclose(returns, [0.75])
            np.testing.assert_allclose(advantages, [1.0])

    def test_invalid_inputs_fail_closed(self) -> None:
        for kwargs in (
            {"gae_lambda": -0.01},
            {"gae_lambda": 1.01},
            {"gae_lambda": float("nan")},
            {"gae_lambda": 0.95, "gamma": -0.1},
            {"gae_lambda": 0.95, "gamma": 1.1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_gae_options(
                    gae_lambda=kwargs["gae_lambda"], gamma=kwargs.get("gamma", 1.0)
                )
        with self.assertRaises(ValueError):
            trajectory_targets(np.asarray([]), 1.0, gae_lambda=0.95)
        with self.assertRaises(ValueError):
            trajectory_targets(np.asarray([np.nan]), 1.0, gae_lambda=0.95)
        with self.assertRaises(ValueError):
            trajectory_targets(np.asarray([0.0]), np.inf, gae_lambda=0.95)

    def test_advantage_summary_keeps_player_game_boundaries(self) -> None:
        returns = np.asarray([0.8, 1.0, 0.9], dtype=np.float32)
        advantages = np.asarray([1.0, 1.0, -1.0], dtype=np.float32)
        summary = advantage_summary(returns, advantages, np.asarray([2, 1]))
        self.assertEqual(summary["player_games"], 2)
        self.assertEqual(summary["decisions"], 3)
        self.assertAlmostEqual(summary["raw_advantage_std"], np.std(advantages))
        # All variance in this example is between the two player-game groups.
        self.assertAlmostEqual(
            summary["raw_advantage_squared_within_player_game_share"], 0.0
        )
        with self.assertRaises(ValueError):
            advantage_summary(returns, advantages, np.asarray([1, 1]))


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class RolloutGaeIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(71)
        self.model = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(72)
        self.opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        self.client = EngineClient()

    def tearDown(self) -> None:
        self.client.close()

    def _collect(self, kind: str, gae_lambda: float | None):
        torch.manual_seed(1701)
        rng = np.random.default_rng(1702)
        if kind == "selfplay":
            return collect_selfplay(
                self.client,
                self.model,
                rng,
                games=1,
                player_choices=(4,),
                temperature=1.0,
                seed_prefix="gae-selfplay",
                event_choices=("none",),
                gae_lambda=gae_lambda,
            )
        if kind == "league":
            return collect_league(
                self.client,
                self.model,
                rng,
                games=1,
                player_choices=(4,),
                opponents=("greedy",),
                temperature=1.0,
                seed_prefix="gae-league",
                event_choices=("none",),
                gae_lambda=gae_lambda,
            )
        if kind == "checkpoint":
            return collect_checkpoint_league(
                self.client,
                self.model,
                self.opponent,
                rng,
                games=1,
                player_choices=(4,),
                temperature=1.0,
                seed_prefix="gae-checkpoint",
                event_choices=("none",),
                gae_lambda=gae_lambda,
            )
        if kind == "mixed":
            return collect_mixed_league(
                self.client,
                self.model,
                [self.opponent],
                rng,
                games=1,
                player_choices=(4,),
                temperature=1.0,
                seed_prefix="gae-mixed",
                event_choices=("none",),
                gae_lambda=gae_lambda,
            )
        raise AssertionError(kind)

    def test_all_four_collectors_apply_gae_only_to_the_flattened_targets(self) -> None:
        for kind in ("selfplay", "league", "checkpoint", "mixed"):
            with self.subTest(kind=kind):
                legacy, legacy_stats = self._collect(kind, None)
                candidate, candidate_stats = self._collect(kind, 0.95)
                for field in (
                    "observations",
                    "action_features",
                    "actions",
                    "action_counts",
                    "old_log_probs",
                    "old_values",
                    "trajectory_lengths",
                ):
                    np.testing.assert_array_equal(
                        getattr(candidate, field),
                        getattr(legacy, field),
                        err_msg=f"{kind}: {field} 不应被 GAE 改变",
                    )
                lengths = candidate.trajectory_lengths
                self.assertIsNotNone(lengths)
                self.assertEqual(int(lengths.sum()), len(candidate.actions))
                self.assertGreater(len(lengths), 0)
                offset = 0
                for length in lengths:
                    length = int(length)
                    if length > 1:
                        reward = candidate.returns[offset + length - 1]
                        expected_returns, expected_advantages = trajectory_targets(
                            candidate.old_values[offset : offset + length],
                            reward,
                            gae_lambda=0.95,
                            gamma=1.0,
                        )
                        np.testing.assert_allclose(
                            candidate.returns[offset : offset + length],
                            expected_returns,
                            rtol=0.0,
                            atol=1.0e-6,
                        )
                        np.testing.assert_allclose(
                            candidate.advantages[offset : offset + length],
                            expected_advantages,
                            rtol=0.0,
                            atol=1.0e-6,
                        )
                        self.assertGreater(
                            float(np.max(np.abs(expected_advantages))), 0.0
                        )
                    offset += length
                self.assertEqual(offset, len(candidate.actions))
                self.assertGreater(
                    float(np.max(np.abs(candidate.returns - legacy.returns))), 0.0
                )
                # The reported terminal-return statistic remains comparable to
                # the control even though PPO now consumes a blended target.
                self.assertAlmostEqual(
                    candidate_stats["mean_return"], legacy_stats["mean_return"], places=7
                )
                self.assertAlmostEqual(
                    candidate_stats["mean_return"],
                    float(np.mean(legacy.returns)),
                    places=6,
                )

    def test_lambda_one_collector_output_matches_legacy_numerically(self) -> None:
        legacy, _ = self._collect("selfplay", None)
        parity, _ = self._collect("selfplay", 1.0)
        np.testing.assert_array_equal(parity.returns, legacy.returns)
        np.testing.assert_array_equal(parity.advantages, legacy.advantages)

    def test_gae_batch_runs_through_the_actual_ppo_update(self) -> None:
        batch, _ = self._collect("selfplay", 0.95)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1.0e-4)
        before = [parameter.detach().clone() for parameter in self.model.parameters()]
        metrics = ppo_update(
            self.model,
            optimizer,
            batch,
            epochs=1,
            minibatch_size=16,
            rng=np.random.default_rng(1703),
        )
        for field in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
            self.assertTrue(np.isfinite(metrics[field]), field)
        self.assertTrue(
            any(
                not torch.equal(old, parameter.detach())
                for old, parameter in zip(before, self.model.parameters())
            )
        )

    def test_task_plan_carries_gae_without_consuming_extra_randomness(self) -> None:
        kwargs = {
            "games": 8,
            "league_fraction": 0.5,
            "player_choices": (4,),
            "event_choices": ("none",),
            "opponents": ("greedy",),
            "model_seats": 1,
            "temperature": 1.0,
            "max_steps": 5000,
            "iteration": 5,
            "checkpoint_opponent_probability": 1.0,
            "checkpoint_opponent_count": 2,
        }
        legacy = plan_rollout_tasks(np.random.default_rng(904), **kwargs)
        gae = plan_rollout_tasks(
            np.random.default_rng(904),
            gae_lambda=0.95,
            gae_gamma=1.0,
            **kwargs,
        )
        self.assertEqual(len(legacy), len(gae))
        for old_task, new_task in zip(legacy, gae):
            self.assertIsNone(old_task["gae_lambda"])
            self.assertEqual(old_task["gae_gamma"], 1.0)
            self.assertEqual(new_task["gae_lambda"], 0.95)
            self.assertEqual(new_task["gae_gamma"], 1.0)
            self.assertEqual(
                {key: value for key, value in old_task.items() if not key.startswith("gae_")},
                {key: value for key, value in new_task.items() if not key.startswith("gae_")},
            )
        with self.assertRaises(ValueError):
            plan_rollout_tasks(
                np.random.default_rng(1), gae_lambda=1.5, **kwargs
            )

    @unittest.skipUnless(TORCH_AVAILABLE, "需要 PyTorch")
    def test_merge_keeps_gae_advantages_and_boundaries(self) -> None:
        def batch(old_values, returns, advantages, lengths):
            count = len(old_values)
            return RolloutBatch(
                observations=np.zeros((count, 1), dtype=np.float32),
                action_features=np.zeros((count, 1, 1), dtype=np.float32),
                actions=np.zeros(count, dtype=np.int64),
                action_counts=np.ones(count, dtype=np.int64),
                old_log_probs=np.zeros(count, dtype=np.float32),
                old_values=np.asarray(old_values, dtype=np.float32),
                returns=np.asarray(returns, dtype=np.float32),
                advantages=np.asarray(advantages, dtype=np.float32),
                trajectory_lengths=np.asarray(lengths, dtype=np.int64),
            )

        first = batch([0.0, 0.0], [0.2, 0.3], [0.25, 0.3], [2])
        second = batch([0.5], [1.0], [0.6], [1])
        merged = merge_batches([first, second])
        np.testing.assert_array_equal(
            merged.returns, np.asarray([0.2, 0.3, 1.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            merged.advantages, np.asarray([0.25, 0.3, 0.6], dtype=np.float32)
        )
        np.testing.assert_array_equal(merged.trajectory_lengths, [2, 1])
        self.assertFalse(
            np.array_equal(merged.advantages, merged.returns - merged.old_values)
        )


@unittest.skipUnless(
    TORCH_AVAILABLE and sys.platform == "linux",
    "fork 并行 GAE 传递只在 Linux CPU 上测试",
)
class ParallelGaeTests(unittest.TestCase):
    def test_persistent_evolution_workers_carry_gae_per_player_game(self) -> None:
        torch.manual_seed(1704)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(1705)
        opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        with PersistentRolloutPool(
            model, workers=2, checkpoint_opponents=[opponent]
        ) as pool:
            pool.sync_model(model)
            batch, stats = pool.collect_evolution(
                np.random.default_rng(1706),
                games=2,
                selfplay_fraction=0.5,
                player_choices=(4,),
                event_choices=("none",),
                temperature=1.0,
                iteration=1,
                gae_lambda=0.95,
                gae_gamma=1.0,
            )
        self.assertGreater(stats["selfplay_games"], 0)
        self.assertGreater(stats["mixed_population_games"], 0)
        self.assertEqual(int(batch.trajectory_lengths.sum()), len(batch.actions))
        offset = 0
        for length in batch.trajectory_lengths:
            length = int(length)
            reward = batch.returns[offset + length - 1]
            expected_returns, expected_advantages = trajectory_targets(
                batch.old_values[offset : offset + length],
                reward,
                gae_lambda=0.95,
                gamma=1.0,
            )
            np.testing.assert_allclose(
                batch.returns[offset : offset + length],
                expected_returns,
                rtol=0.0,
                atol=1.0e-6,
            )
            np.testing.assert_allclose(
                batch.advantages[offset : offset + length],
                expected_advantages,
                rtol=0.0,
                atol=1.0e-6,
            )
            offset += length
        self.assertEqual(offset, len(batch.actions))


if __name__ == "__main__":
    unittest.main()
