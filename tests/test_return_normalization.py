from __future__ import annotations

import sys
import unittest

import numpy as np

try:
    import torch

    from ml.engine import EngineClient
    from ml.league import collect_checkpoint_league, collect_league
    from ml.model import ModelConfig, PolicyValueNet
    from ml.parallel import (
        PersistentRolloutPool,
        collect_parallel_iteration,
        plan_rollout_tasks,
    )
    from ml.rollout import collect_selfplay, terminal_rank_rewards

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class TerminalRewardScaleTests(unittest.TestCase):
    def test_legacy_and_per_player_return_definitions(self) -> None:
        view = {
            "players": [
                {"id": 7, "rank_score": 300},
                {"id": 3, "rank_score": 100},
                {"id": 5, "rank_score": -100},
                {"id": 1, "rank_score": -300},
            ]
        }
        legacy = terminal_rank_rewards(view)
        normalized = terminal_rank_rewards(
            view, normalize_by_player_count=True
        )
        self.assertEqual(legacy, {7: 3.0, 3: 1.0, 5: -1.0, 1: -3.0})
        self.assertEqual(normalized, {7: 1.0, 3: 1.0 / 3.0, 5: -1.0 / 3.0, 1: -1.0})
        for player_id, value in legacy.items():
            self.assertAlmostEqual(normalized[player_id], value / 3.0)

    def test_per_player_definition_rejects_invalid_player_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "至少需要 2 名玩家"):
            terminal_rank_rewards(
                {"players": [{"id": 0, "rank_score": 0}]},
                normalize_by_player_count=True,
            )


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class ReturnNormalizationCollectorTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(71)
        self.model = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(72)
        self.opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        self.client = EngineClient()

    def tearDown(self) -> None:
        self.client.close()

    @staticmethod
    def assert_same_trajectory(first, second) -> None:
        for field in (
            "observations",
            "action_features",
            "actions",
            "action_counts",
            "old_log_probs",
            "old_values",
        ):
            np.testing.assert_array_equal(
                getattr(first, field),
                getattr(second, field),
                err_msg=f"{field} 不应被回报尺度改变",
            )

    def test_selfplay_only_rescales_terminal_returns(self) -> None:
        def collect(normalize: bool):
            torch.manual_seed(801)
            return collect_selfplay(
                self.client,
                self.model,
                np.random.default_rng(901),
                games=1,
                player_choices=(4,),
                temperature=1.0,
                seed_prefix="returnnorm-selfplay",
                event_choices=("valuable_one",),
                normalize_returns_by_player_count=normalize,
            )

        legacy, legacy_stats = collect(False)
        normalized, normalized_stats = collect(True)
        self.assert_same_trajectory(legacy, normalized)
        np.testing.assert_allclose(
            normalized.returns, legacy.returns / 3.0, rtol=0.0, atol=1.0e-7
        )
        self.assertAlmostEqual(
            normalized_stats["mean_return"],
            legacy_stats["mean_return"] / 3.0,
            places=7,
        )
        self.assertEqual(normalized_stats["games"], legacy_stats["games"])
        self.assertEqual(normalized_stats["samples"], legacy_stats["samples"])

    def test_greedy_league_only_rescales_terminal_returns(self) -> None:
        def collect(normalize: bool):
            torch.manual_seed(802)
            return collect_league(
                self.client,
                self.model,
                np.random.default_rng(902),
                games=1,
                player_choices=(4,),
                opponents=("greedy",),
                temperature=1.0,
                seed_prefix="returnnorm-greedy",
                event_choices=("valuable_one",),
                normalize_returns_by_player_count=normalize,
            )

        legacy, legacy_stats = collect(False)
        normalized, normalized_stats = collect(True)
        self.assert_same_trajectory(legacy, normalized)
        np.testing.assert_allclose(
            normalized.returns, legacy.returns / 3.0, rtol=0.0, atol=1.0e-7
        )
        self.assertAlmostEqual(
            normalized_stats["mean_return"],
            legacy_stats["mean_return"] / 3.0,
            places=7,
        )
        self.assertEqual(normalized_stats["games"], legacy_stats["games"])
        self.assertEqual(normalized_stats["samples"], legacy_stats["samples"])

    def test_checkpoint_league_only_rescales_terminal_returns(self) -> None:
        def collect(normalize: bool):
            torch.manual_seed(803)
            return collect_checkpoint_league(
                self.client,
                self.model,
                self.opponent,
                np.random.default_rng(903),
                games=1,
                player_choices=(4,),
                temperature=1.0,
                seed_prefix="returnnorm-checkpoint",
                event_choices=("valuable_one",),
                normalize_returns_by_player_count=normalize,
            )

        legacy, legacy_stats = collect(False)
        normalized, normalized_stats = collect(True)
        self.assert_same_trajectory(legacy, normalized)
        np.testing.assert_allclose(
            normalized.returns, legacy.returns / 3.0, rtol=0.0, atol=1.0e-7
        )
        self.assertAlmostEqual(
            normalized_stats["mean_return"],
            legacy_stats["mean_return"] / 3.0,
            places=7,
        )
        self.assertEqual(normalized_stats["games"], legacy_stats["games"])
        self.assertEqual(normalized_stats["samples"], legacy_stats["samples"])

    def test_task_plan_carries_mode_without_changing_randomness(self) -> None:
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
        normalized = plan_rollout_tasks(
            np.random.default_rng(904),
            normalize_returns_by_player_count=True,
            **kwargs,
        )
        self.assertTrue(all(not task["normalize_returns_by_player_count"] for task in legacy))
        self.assertTrue(all(task["normalize_returns_by_player_count"] for task in normalized))
        for old_task, new_task in zip(legacy, normalized):
            self.assertEqual(
                {key: value for key, value in new_task.items() if key != "normalize_returns_by_player_count"},
                {key: value for key, value in old_task.items() if key != "normalize_returns_by_player_count"},
            )


@unittest.skipUnless(
    TORCH_AVAILABLE and sys.platform == "linux",
    "并行回报传递链只在 Linux CPU 上测试",
)
class ParallelReturnNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(81)
        self.model = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(82)
        self.opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        self.model.eval()
        self.opponent.eval()

    def collect(self, normalize: bool, *, persistent: bool):
        options = {
            "games": 2,
            "league_fraction": 0.5,
            "player_choices": (4,),
            "event_choices": ("valuable_one",),
            "opponents": ("greedy",),
            "model_seats": 1,
            "temperature": 1.0,
            "iteration": 3,
            "checkpoint_opponent_probability": 1.0,
            "normalize_returns_by_player_count": normalize,
        }
        rng = np.random.default_rng(905)
        if persistent:
            with PersistentRolloutPool(
                self.model, workers=2, checkpoint_opponents=[self.opponent]
            ) as pool:
                pool.sync_model(self.model)
                return pool.collect(rng, **options)
        return collect_parallel_iteration(
            self.model,
            rng,
            workers=2,
            checkpoint_opponents=[self.opponent],
            **options,
        )

    def test_rebuilt_and_persistent_workers_both_apply_normalization(self) -> None:
        legacy, legacy_stats = self.collect(False, persistent=False)
        rebuilt, rebuilt_stats = self.collect(True, persistent=False)
        persistent, persistent_stats = self.collect(True, persistent=True)
        self.assertGreater(len(legacy.actions), 0)
        np.testing.assert_allclose(
            rebuilt.returns, legacy.returns / 3.0, rtol=0.0, atol=1.0e-7
        )
        for field in (
            "observations",
            "action_features",
            "actions",
            "action_counts",
            "old_log_probs",
            "old_values",
            "returns",
            "advantages",
        ):
            np.testing.assert_array_equal(
                getattr(persistent, field),
                getattr(rebuilt, field),
                err_msg=f"持久池与逐轮重建的 {field} 不一致",
            )
        for key, value in legacy_stats.items():
            if key != "mean_return":
                self.assertEqual(rebuilt_stats[key], value)
        for key, value in rebuilt_stats.items():
            self.assertEqual(persistent_stats[key], value)
        self.assertAlmostEqual(
            rebuilt_stats["mean_return"],
            legacy_stats["mean_return"] / 3.0,
            places=7,
        )


if __name__ == "__main__":
    unittest.main()
