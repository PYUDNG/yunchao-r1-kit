from __future__ import annotations

import copy
import sys
import unittest

try:
    import numpy as np
    import torch

    from ml.engine import EngineClient
    from ml.league import collect_checkpoint_league
    from ml.model import ModelConfig, PolicyValueNet
    from ml.parallel import (
        PersistentRolloutPool,
        collect_parallel_iteration,
        plan_rollout_tasks,
    )
    from ml.ppo import ppo_update

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class ParallelRolloutPlanTests(unittest.TestCase):
    def test_persistent_pool_requires_at_least_two_workers(self) -> None:
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        with self.assertRaisesRegex(ValueError, "至少 2 个 worker"):
            PersistentRolloutPool(model, workers=1)

    def test_plan_splits_games_and_keeps_unique_seeds(self) -> None:
        rng = np.random.default_rng(17)
        tasks = plan_rollout_tasks(
            rng,
            games=10,
            league_fraction=0.6,
            player_choices=(2, 3, 4),
            event_choices=("none", "valuable_one"),
            opponents=("greedy",),
            model_seats=1,
            temperature=1.0,
            max_steps=5000,
            iteration=7,
        )
        self.assertEqual(len(tasks), 10)
        self.assertEqual(sum(task["kind"] == "selfplay" for task in tasks), 4)
        self.assertEqual(sum(task["kind"] == "league" for task in tasks), 6)
        seeds = [task["rng_seed"] for task in tasks]
        self.assertEqual(len(set(seeds)), len(seeds))
        for task in tasks:
            self.assertEqual(task["player_choices"], (2, 3, 4))
            self.assertEqual(task["event_choices"], ("none", "valuable_one"))
            if task["kind"] == "league":
                self.assertEqual(task["opponents"], ("greedy",))
            else:
                self.assertNotIn("opponents", task)

    def test_plan_has_deterministic_seed_material(self) -> None:
        kwargs = {
            "games": 8,
            "league_fraction": 0.5,
            "player_choices": (2, 4),
            "event_choices": ("none",),
            "opponents": ("greedy",),
            "model_seats": 1,
            "temperature": 1.0,
            "max_steps": 5000,
            "iteration": 3,
        }
        first = plan_rollout_tasks(np.random.default_rng(99), **kwargs)
        second = plan_rollout_tasks(np.random.default_rng(99), **kwargs)
        self.assertEqual(first, second)

    def test_plan_assigns_checkpoint_opponents_when_enabled(self) -> None:
        tasks = plan_rollout_tasks(
            np.random.default_rng(41),
            games=8,
            league_fraction=0.5,
            player_choices=(2,),
            event_choices=("none",),
            opponents=("greedy",),
            model_seats=1,
            temperature=1.0,
            max_steps=5000,
            iteration=2,
            checkpoint_opponent_probability=1.0,
            checkpoint_opponent_count=2,
        )
        checkpoint_tasks = [
            task for task in tasks if task["kind"] == "checkpoint_league"
        ]
        self.assertEqual(len(checkpoint_tasks), 4)
        self.assertEqual(
            {task["opponent_index"] for task in checkpoint_tasks}, {0, 1}
        )
        self.assertEqual(
            sum(task["kind"] == "selfplay" for task in tasks), 4
        )


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class CheckpointLeagueTests(unittest.TestCase):
    def test_serial_checkpoint_league_smoke(self) -> None:
        torch.manual_seed(31)
        learner = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(32)
        opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        client = EngineClient()
        try:
            batch, stats = collect_checkpoint_league(
                client,
                learner,
                opponent,
                np.random.default_rng(7),
                games=1,
                player_choices=(2,),
                model_seats=1,
                temperature=1.0,
                seed_prefix="checkpoint-league-smoke",
                event_choices=("none",),
            )
        finally:
            client.close()
        self.assertGreater(len(batch.actions), 0)
        self.assertEqual(stats["games"], 1)
        self.assertGreater(stats["average_steps"], 0)
        self.assertEqual(sum(stats["events"].values()), 1)


@unittest.skipUnless(
    TORCH_AVAILABLE and sys.platform == "linux",
    "并行对局采集只在 Linux CPU 上测试",
)
class ParallelRolloutLinuxTests(unittest.TestCase):
    def test_parallel_iteration_smoke(self) -> None:
        torch.manual_seed(5)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        model.eval()
        batch, stats = collect_parallel_iteration(
            model,
            np.random.default_rng(11),
            games=2,
            league_fraction=0.5,
            player_choices=(2,),
            event_choices=("none",),
            opponents=("greedy",),
            model_seats=1,
            temperature=1.0,
            workers=2,
            iteration=1,
        )
        self.assertGreater(len(batch.actions), 0)
        self.assertEqual(stats["games"], 2)
        self.assertEqual(stats["selfplay_games"], 1)
        self.assertEqual(stats["league_games"], 1)
        self.assertEqual(stats["workers"], 2)
        self.assertEqual(sum(stats["events"].values()), 2)

    def test_parallel_iteration_with_checkpoint_opponent_smoke(self) -> None:
        torch.manual_seed(41)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        torch.manual_seed(42)
        opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        model.eval()
        opponent.eval()
        batch, stats = collect_parallel_iteration(
            model,
            np.random.default_rng(12),
            games=2,
            league_fraction=0.5,
            player_choices=(2,),
            event_choices=("none",),
            opponents=("greedy",),
            model_seats=1,
            temperature=1.0,
            workers=2,
            iteration=2,
            checkpoint_opponents=[opponent],
            checkpoint_opponent_probability=1.0,
        )
        self.assertGreater(len(batch.actions), 0)
        self.assertEqual(stats["checkpoint_league_games"], 1)
        self.assertEqual(stats["greedy_league_games"], 0)
        self.assertEqual(stats["selfplay_games"], 1)

    def test_persistent_pool_sees_updates_and_matches_rebuilt_pool(self) -> None:
        torch.manual_seed(51)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        control = copy.deepcopy(model)
        torch.manual_seed(52)
        opponent = PolicyValueNet(ModelConfig(hidden_dim=8))
        model.eval()
        control.eval()
        opponent.eval()
        initial_state = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
        control_optimizer = torch.optim.Adam(control.parameters(), lr=1.0e-3)
        rng = np.random.default_rng(21)
        control_rng = np.random.default_rng(21)
        fields = (
            "observations",
            "action_features",
            "actions",
            "action_counts",
            "old_log_probs",
            "old_values",
            "returns",
            "advantages",
        )
        with PersistentRolloutPool(
            model,
            workers=2,
            checkpoint_opponents=[opponent],
        ) as pool:
            for iteration in (1, 2):
                pool.sync_model(model)
                batch, stats = pool.collect(
                    rng,
                    games=2,
                    league_fraction=0.5,
                    player_choices=(2,),
                    event_choices=("none",),
                    opponents=("greedy",),
                    model_seats=1,
                    temperature=1.0,
                    iteration=iteration,
                    checkpoint_opponent_probability=1.0,
                )
                control_batch, control_stats = collect_parallel_iteration(
                    control,
                    control_rng,
                    games=2,
                    league_fraction=0.5,
                    player_choices=(2,),
                    event_choices=("none",),
                    opponents=("greedy",),
                    model_seats=1,
                    temperature=1.0,
                    workers=2,
                    iteration=iteration,
                    checkpoint_opponents=[opponent],
                    checkpoint_opponent_probability=1.0,
                )
                for field in fields:
                    self.assertTrue(
                        np.array_equal(getattr(batch, field), getattr(control_batch, field)),
                        f"第 {iteration} 轮 {field} 不一致",
                    )
                self.assertEqual(stats, control_stats)
                metrics = ppo_update(
                    model,
                    optimizer,
                    batch,
                    epochs=1,
                    minibatch_size=64,
                    rng=rng,
                )
                control_metrics = ppo_update(
                    control,
                    control_optimizer,
                    control_batch,
                    epochs=1,
                    minibatch_size=64,
                    rng=control_rng,
                )
                self.assertEqual(metrics, control_metrics)
                for name, value in model.state_dict().items():
                    self.assertTrue(
                        torch.equal(value, control.state_dict()[name]),
                        f"第 {iteration} 轮参数 {name} 不一致",
                    )
                if iteration == 1:
                    self.assertTrue(
                        any(
                            not torch.equal(value, initial_state[name])
                            for name, value in model.state_dict().items()
                        ),
                        "第一次 PPO 更新没有改变参数，无法验证下一轮权重同步",
                    )
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            pool.sync_model(model)


if __name__ == "__main__":
    unittest.main()
