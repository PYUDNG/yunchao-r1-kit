from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    from ml.analysis import ModelAnalyzer
    from ml.engine import EngineClient
    from ml.features import action_count, actors_for
    from ml.model import ModelConfig, PolicyValueNet, save_checkpoint
    from ml.search import (
        DEFAULT_CANDIDATES_BY_PHASE,
        SEARCH_BUDGETS_MS,
        SearchConfig,
        _top_candidates,
        search_decision,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class M3SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = EngineClient()
        cls.temp = tempfile.TemporaryDirectory()
        cls.model_path = Path(cls.temp.name) / "tiny-search.pt"
        torch.manual_seed(17)
        model = PolicyValueNet(ModelConfig(hidden_dim=16))
        save_checkpoint(
            cls.model_path,
            model,
            metadata={"name": "tiny-search", "iteration": 1},
        )
        cls.analyzer = ModelAnalyzer(cls.model_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()
        cls.temp.cleanup()

    def _new_game(self, **options) -> tuple[str, dict, dict]:
        parameters = {
            "players": 2,
            "event": "none",
            "initial_hp": 150,
            "select_order": "random",
            "score_mode": "rank",
            "seed": "m3-search-unit",
        }
        parameters.update(options)
        response = self.client.call("new_game", **parameters)
        return response["state"], response["view"], response

    def test_initial_search_returns_legal_recommendation(self) -> None:
        state, view, _ = self._new_game()
        result = search_decision(
            self.analyzer,
            self.client,
            state,
            0,
            config=SearchConfig(
                budget_ms=30000,
                max_candidates=4,
                max_samples=2,
                min_probability=0.01,
                min_switch_gain=5.0,
                seed=1234,
            ),
            limit=3,
        )
        self.assertIn(result["analyzer"], {"model", "search"})
        self.assertEqual(result["state"], state)
        self.assertLessEqual(len(result["candidates"]), 3)
        self.assertTrue(result["candidates"])
        self.assertTrue(any(item["recommended"] for item in result["candidates"]))
        self.assertGreater(result["search"]["candidates_evaluated"], 0)
        if result["search"]["fallback"]:
            self.assertIn("回退", result["note"])
        else:
            self.assertGreaterEqual(result["search"]["samples"], 1)
        analysis = self.client.call("analyze", state=state, player=0, limit=180)
        legal = {
            (int(item.get("card_id", 0)), int(item["position"]))
            for item in analysis["candidates"]
        }
        for candidate in result["candidates"]:
            self.assertIn(
                (int(candidate.get("card_id", 0)), int(candidate["position"])),
                legal,
            )
            self.assertIn("model_probability", candidate)
            self.assertIn("search_samples", candidate)
        self.assertEqual(action_count(view), 20)

    def test_search_is_reproducible_with_fixed_samples(self) -> None:
        state, _, _ = self._new_game(seed="m3-search-repro")
        config = SearchConfig(
            budget_ms=30000,
            max_candidates=4,
            max_samples=2,
            min_probability=0.0,
            min_switch_gain=15.0,
            seed=77,
        )
        first = search_decision(self.analyzer, self.client, state, 0, config=config, limit=3)
        second = search_decision(self.analyzer, self.client, state, 0, config=config, limit=3)
        self.assertEqual(first["search"]["seed"], second["search"]["seed"])
        self.assertEqual(first["search"]["samples"], second["search"]["samples"])
        self.assertEqual(first["search"]["fallback"], second["search"]["fallback"])
        self.assertEqual(
            [
                (item.get("card_id", 0), item["position"], item["search_value"])
                for item in first["candidates"]
            ],
            [
                (item.get("card_id", 0), item["position"], item["search_value"])
                for item in second["candidates"]
            ],
        )

    def test_search_budget_falls_back_cleanly(self) -> None:
        state, _, _ = self._new_game(seed="m3-search-budget")
        result = search_decision(
            self.analyzer,
            self.client,
            state,
            0,
            config=SearchConfig(
                budget_ms=1,
                max_candidates=4,
                min_probability=0.0,
                max_samples=2,
            ),
            limit=3,
        )
        self.assertTrue(result["search"]["fallback"])
        self.assertEqual(result["search"]["samples"], 0)
        self.assertEqual(result["analyzer"], "model")
        self.assertIn("回退", result["note"])
        self.assertEqual(len(result["candidates"]), 3)
        self.assertTrue(result["candidates"][0]["recommended"])

    def test_selection_search_continues_the_selection_round(self) -> None:
        state, view, _ = self._new_game(select_order="sequential", seed="m3-search-selection")
        for _ in range(7):
            response = self.client.call(
                "auto_step", state=state, bots=["greedy", "greedy"]
            )
            state = response["state"]
            view = response["view"]
            if view["phase"] == "selection":
                break
        self.assertEqual(view["phase"], "selection")
        player = int(view["selection_current"])
        result = search_decision(
            self.analyzer,
            self.client,
            state,
            player,
            config=SearchConfig(
                budget_ms=30000,
                max_candidates=4,
                max_samples=1,
                min_probability=0.01,
                seed=99,
            ),
            limit=3,
        )
        self.assertEqual(result["phase"], "selection")
        self.assertTrue(result["candidates"])
        self.assertEqual(
            result["search"]["method"],
            "selection_round_continuation",
        )
        self.assertIn(result["search"]["fallback"], {True, False})
        recommendation = result["recommendation"]
        self.assertIn(
            int(recommendation["position"]),
            set(range(20)),
        )
        self.assertGreaterEqual(int(recommendation["card_id"]), 1)

    def test_zero_sum_normalization_uses_exact_dead_scores(self) -> None:
        found = None
        for seed in ("m3-zero-sum-a", "m3-zero-sum-b", "m3-zero-sum-c"):
            state, view, _ = self._new_game(
                players=3,
                initial_hp=50,
                seed=seed,
            )
            for _ in range(80):
                response = self.client.call(
                    "auto_step",
                    state=state,
                    bots=["greedy", "greedy", "greedy"],
                )
                state = response["state"]
                view = response["view"]
                if view["game_over"]:
                    break
                if any(not player["alive"] for player in view["players"]):
                    found = view
                    break
            if found is not None:
                break
        if found is None:
            self.skipTest("无法生成含已淘汰玩家的非终局局面")
        details = self.analyzer.normalized_value_map(found)
        total = sum(float(item["value"]) for item in details.values())
        self.assertAlmostEqual(total, 0.0, places=6)
        for player in found["players"]:
            if not player["alive"]:
                self.assertEqual(
                    details[int(player["id"])]["value"],
                    float(player["rank_score"]),
                )
                self.assertEqual(details[int(player["id"])]["source"], "exact")

    def test_phase_defaults_and_budgets_are_declared(self) -> None:
        self.assertEqual(SEARCH_BUDGETS_MS, (1000, 3000, 5000, 30000))
        self.assertEqual(DEFAULT_CANDIDATES_BY_PHASE["selection"], 8)
        self.assertIn("normal", DEFAULT_CANDIDATES_BY_PHASE)

    def test_relative_probability_trust_region(self) -> None:
        state, view, response = self._new_game()
        analysis = self.client.call(
            "analyze", state=response["state"], player=0, limit=180
        )
        candidates = analysis["candidates"]
        probabilities = np.zeros(180, dtype=np.float32)
        probabilities[0] = 0.79
        probabilities[1] = 0.19
        probabilities[2] = 0.02
        selected = _top_candidates(
            view,
            candidates,
            probabilities,
            limit=4,
            min_probability=0.01,
            min_relative_probability=0.25,
        )
        self.assertEqual([int(item["position"]) for item in selected], [0])
        loose = _top_candidates(
            view,
            candidates,
            probabilities,
            limit=4,
            min_probability=0.01,
            min_relative_probability=0.0,
        )
        self.assertEqual(
            [int(item["position"]) for item in loose],
            [0, 1, 2],
        )
        self.assertEqual(state, response["state"])

    def test_calibration_metrics_and_paired_difference_stats(self) -> None:
        from ml.calibration import calibration_metrics
        from ml.search_eval import _paired_difference_stats

        pairs = [(float(value), float(value)) for value in range(10)]
        metrics = calibration_metrics(pairs)
        self.assertEqual(metrics["n"], 10)
        self.assertAlmostEqual(metrics["mean_bias"], 0.0, places=9)
        self.assertAlmostEqual(metrics["mae"], 0.0, places=9)
        self.assertAlmostEqual(metrics["slope"], 1.0, places=6)
        self.assertAlmostEqual(metrics["intercept"], 0.0, places=6)
        self.assertEqual(len(metrics["reliability_bins"]), 5)

        stats = _paired_difference_stats([10, 20, 30], [0, 10, 20])
        self.assertEqual(stats["pairs"], 3)
        self.assertAlmostEqual(stats["mean_diff"], 10.0)
        self.assertAlmostEqual(stats["diff_ci95_low"], 10.0)
        self.assertAlmostEqual(stats["diff_ci95_high"], 10.0)


if __name__ == "__main__":
    unittest.main()
