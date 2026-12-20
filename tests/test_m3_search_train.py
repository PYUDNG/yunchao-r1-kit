from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    from ml.analysis import ModelAnalyzer
    from ml.engine import EngineClient
    from ml.features import (
        ACTION_DIM,
        ACTION_FEATURE_DIM,
        FEATURE_DIM,
    )
    from ml.model import ModelConfig, PolicyValueNet, save_checkpoint
    from ml.search_train import (
        BranchDataConfig,
        DATA_KEYS,
        collect_branch_group,
        load_branch_directory,
        normalized_value_predictions,
        save_branch_dataset,
        train_value_head,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class M3SearchTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = EngineClient()
        cls.temp = tempfile.TemporaryDirectory()
        cls.model_path = Path(cls.temp.name) / "tiny-search-train.pt"
        torch.manual_seed(23)
        cls.model = PolicyValueNet(ModelConfig(hidden_dim=16))
        save_checkpoint(
            cls.model_path,
            cls.model,
            metadata={"name": "tiny-search-train", "iteration": 1},
        )
        cls.analyzer = ModelAnalyzer(cls.model_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()
        cls.temp.cleanup()

    def test_branch_dataset_shapes_and_leaf_labels(self) -> None:
        config = BranchDataConfig(
            players=2,
            event="none",
            games=1,
            roots_per_game=2,
            candidates_per_root=2,
            seed_base="m3-train-unit",
            initial_hp=50,
            max_steps=2000,
        )
        data, stats = collect_branch_group(self.client, self.analyzer, config)
        self.assertEqual(set(data), set(DATA_KEYS))
        self.assertGreater(stats["roots_used"], 0)
        self.assertGreater(stats["branches"], 0)
        self.assertGreater(stats["leaves"], 0)
        self.assertEqual(data["observations"].shape[1], FEATURE_DIM)
        self.assertEqual(len(data["observations"]), stats["samples"])
        self.assertEqual(len(data["returns"]), stats["samples"])
        self.assertTrue(np.isfinite(data["returns"]).all())
        self.assertTrue(np.isfinite(data["observations"]).all())
        self.assertTrue(
            np.all(np.isin(data["candidate_slots"], (0, 1)))
        )
        self.assertTrue(np.all(data["players"] == 2))
        self.assertTrue(np.all(data["events"] == "none"))
        for leaf_id in np.unique(data["leaf_ids"]):
            mask = data["leaf_ids"] == leaf_id
            self.assertEqual(
                len(np.unique(data["dead_totals"][mask])),
                1,
            )
        self.assertEqual(
            int(len(np.unique(data["leaf_ids"]))),
            stats["leaves"],
        )

    def test_normalized_predictions_use_dead_total(self) -> None:
        normalized = normalized_value_predictions(
            np.asarray([10.0, -5.0, 30.0, 20.0]),
            np.asarray([0, 0, 1, 1], dtype=np.int64),
            np.asarray([-10.0, -10.0, 0.0, 0.0]),
        )
        self.assertAlmostEqual(float(normalized[:2].sum()), 10.0)
        self.assertAlmostEqual(float(normalized[2:].sum()), 0.0)
        self.assertAlmostEqual(float(normalized[0]), 12.5)
        self.assertAlmostEqual(float(normalized[2]), 5.0)
        single = normalized_value_predictions(
            np.asarray([5.0]),
            np.asarray([7], dtype=np.int64),
            np.asarray([-30.0]),
        )
        self.assertAlmostEqual(float(single[0]), 30.0)

    def _synthetic_data(self, samples: int = 64) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(101)
        leaves = np.repeat(np.arange(samples // 2, dtype=np.int64), 2)
        return {
            "observations": rng.normal(size=(samples, FEATURE_DIM)).astype(
                np.float32
            ),
            "returns": rng.normal(scale=0.5, size=samples).astype(np.float32),
            "leaf_ids": leaves,
            "dead_totals": np.zeros(samples, dtype=np.float32),
            "players": np.full(samples, 2, dtype=np.int32),
            "events": np.full(samples, "none", dtype=np.str_),
            "phases": np.full(samples, "normal", dtype=np.str_),
            "candidate_slots": (np.arange(samples) % 2).astype(np.int8),
        }

    def test_value_head_training_preserves_policy(self) -> None:
        torch.manual_seed(31)
        model = PolicyValueNet(ModelConfig(hidden_dim=16))
        observations = torch.randn(4, FEATURE_DIM)
        action_features = torch.randn(4, ACTION_DIM, ACTION_FEATURE_DIM)
        with torch.no_grad():
            logits_before, _ = model(observations, action_features)
        value_weight_before = model.value.weight.detach().clone()
        report = train_value_head(
            model,
            self._synthetic_data(64),
            self._synthetic_data(32),
            epochs=2,
            batch_size=16,
            seed=7,
            early_stopping_patience=2,
        )
        self.assertTrue(report["policy_unchanged"])
        self.assertEqual(report["trained_parameters"], "value.weight,value.bias")
        with torch.no_grad():
            logits_after, _ = model(observations, action_features)
        self.assertTrue(torch.equal(logits_before, logits_after))
        self.assertFalse(
            torch.equal(value_weight_before, model.value.weight.detach())
        )
        self.assertTrue(
            np.isfinite(
                [
                    report["baseline"]["normalized"]["mae"],
                    report["final"]["normalized"]["mae"],
                ]
            ).all()
        )

    def test_dataset_files_keep_leaf_ids_unique(self) -> None:
        data = self._synthetic_data(8)
        with tempfile.TemporaryDirectory() as directory:
            first = dict(data)
            first["leaf_ids"] = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
            second = dict(data)
            second["leaf_ids"] = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
            save_branch_dataset(Path(directory) / "a.npz", first)
            save_branch_dataset(Path(directory) / "b.npz", second)
            merged, files = load_branch_directory(directory)
        self.assertEqual(len(files), 2)
        self.assertEqual(len(np.unique(merged["leaf_ids"])), 8)


if __name__ == "__main__":
    unittest.main()
