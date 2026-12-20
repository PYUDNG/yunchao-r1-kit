from __future__ import annotations

import unittest

try:
    import numpy as np
    import torch

    from ml.counterfactual_diagnostics import (
        COUNTERFACTUALS,
        WILD_TYPE,
        effect_label,
        event_pool_capacities,
        card_type_index,
        first_layer_tail_audit,
        policy_value_changes,
        pool_counterfactual_view,
        selection_tie_counterfactual,
        summarize_rows,
    )
    from ml.engine import EngineClient
    from ml.features import (
        FEATURE_DIM_V5,
        FEATURE_VERSION,
        NORMAL_CARD_TYPES,
        encode_view,
    )
    from ml.games import ALL_EVENTS
    from ml.model import ModelConfig, PolicyValueNet

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _pool_view(
    event_key: str,
    pool1: list[int],
    pool2: list[int],
    next_card: tuple[int, int, int] | None = None,
) -> dict[str, object]:
    return {
        "event": {"key": event_key},
        "phase": "normal",
        "players": [{"id": 0}, {"id": 1}],
        "pool1_remaining_counts": pool1,
        "pool2_remaining_counts": pool2,
        "pool1_remaining": sum(pool1),
        "pool2_remaining": sum(pool2),
        "next_card": next_card,
    }


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class CounterfactualPoolTests(unittest.TestCase):
    def test_capacities_match_rule_pool_sizes(self) -> None:
        for event_key in ALL_EVENTS:
            caps = event_pool_capacities(event_key)
            if event_key in ("big_coming", "polarization", "big_gone"):
                self.assertEqual(int(caps[0].sum()), 38)
                self.assertEqual(int(caps[1].sum()), 36)
            elif event_key in ("palette", "april_fool"):
                self.assertEqual(int(caps[0].sum()), 59)
                self.assertEqual(int(caps[1].sum()), 57)
            else:
                self.assertEqual(int(caps[0].sum()), 56)
                self.assertEqual(int(caps[1].sum()), 54)
        self.assertEqual(
            [(int(event_pool_capacities(key)[0, WILD_TYPE])) for key in ("none", "palette")],
            [2, 5],
        )
        self.assertEqual(
            [(int(event_pool_capacities(key)[1, WILD_TYPE])) for key in ("none", "palette")],
            [0, 3],
        )

    def test_permutation_and_stress_keep_physical_constraints(self) -> None:
        for event_key in ALL_EVENTS:
            caps = event_pool_capacities(event_key)
            for pool in (1, 2):
                rng = np.random.default_rng(100 + pool + ALL_EVENTS.index(event_key))
                capacities = caps[pool - 1]
                # A nontrivial remaining multiset including a known next card
                # (when this is pool 1) for the foresight event family.
                counts = np.minimum(capacities, rng.integers(0, 3, size=28))
                next_target = next(
                    index
                    for index in range(WILD_TYPE)
                    if int(capacities[index]) > 0
                )
                if pool == 1:
                    counts[next_target] = max(int(counts[next_target]), 1)
                view = _pool_view(
                    event_key,
                    counts.tolist() if pool == 1 else caps[0].tolist(),
                    counts.tolist() if pool == 2 else caps[1].tolist(),
                    NORMAL_CARD_TYPES[next_target] if pool == 1 else None,
                )
                for stress in ((False, True) if pool == 1 else (False,)):
                    alternative = pool_counterfactual_view(
                        view, pool, stress=stress, rng=rng
                    )
                    values = np.asarray(
                        alternative[f"pool{pool}_remaining_counts"], dtype=np.int64
                    )
                    self.assertTrue(np.all(values >= 0))
                    self.assertTrue(np.all(values <= capacities))
                    self.assertEqual(int(values.sum()), int(counts.sum()))
                    self.assertEqual(
                        int(values[WILD_TYPE]), int(counts[WILD_TYPE])
                    )
                    if pool == 1:
                        self.assertGreaterEqual(int(values[next_target]), 1)
                        original = np.asarray(
                            view["pool1_remaining_counts"], dtype=np.int64
                        )
                        if not stress:
                            self.assertEqual(
                                sorted(values[:WILD_TYPE].tolist()),
                                sorted(original[:WILD_TYPE].tolist()),
                            )

    def test_pool2_reinserted_counts_can_exceed_initial_capacities(self) -> None:
        caps = event_pool_capacities("none")
        counts = caps[1].copy()
        counts[0] = 4
        counts[1] = 0
        counts[2] = 0
        view = _pool_view("none", caps[0].tolist(), counts.tolist())
        rng = np.random.default_rng(23)
        for _ in range(5):
            alternative = pool_counterfactual_view(
                view, 2, stress=False, rng=rng
            )
            values = np.asarray(alternative["pool2_remaining_counts"])
            self.assertEqual(int(values.sum()), int(counts.sum()))
            self.assertEqual(int(values[WILD_TYPE]), int(counts[WILD_TYPE]))
            self.assertEqual(
                sorted(values[:WILD_TYPE].tolist()),
                sorted(counts[:WILD_TYPE].tolist()),
            )

    def test_real_engine_v6_tail_is_the_only_changed_feature_prefix(self) -> None:
        with EngineClient() as client:
            response = client.call(
                "new_game",
                players=4,
                event="foresee",
                initial_hp=150,
                select_order="random",
                score_mode="rank",
                seed="counterfactual-unit",
            )
            view = response["view"]
            original = encode_view(view, 0, feature_version=FEATURE_VERSION)
            rng = np.random.default_rng(41)
            for pool in (1, 2):
                for stress in ((False, True) if pool == 1 else (False,)):
                    alternative = pool_counterfactual_view(
                        view, pool, stress=stress, rng=rng
                    )
                    changed = encode_view(
                        alternative, 0, feature_version=FEATURE_VERSION
                    )
                    np.testing.assert_array_equal(
                        changed[:FEATURE_DIM_V5], original[:FEATURE_DIM_V5]
                    )
                    if pool == 1:
                        next_card = view.get("next_card")
                        if next_card is not None:
                            self.assertGreaterEqual(
                                int(
                                    alternative["pool1_remaining_counts"][
                                        card_type_index(next_card)
                                    ]
                                ),
                                1,
                            )

    def test_public_wild_next_card_remains_present_in_pool_one(self) -> None:
        caps = event_pool_capacities("palette")
        pool1 = caps[0].copy()
        view = _pool_view(
            "palette", pool1.tolist(), caps[1].tolist(), (10, 10, 10)
        )
        rng = np.random.default_rng(17)
        for stress in (False, True):
            alternative = pool_counterfactual_view(
                view, 1, stress=stress, rng=rng
            )
            values = alternative["pool1_remaining_counts"]
            self.assertEqual(int(values[WILD_TYPE]), int(pool1[WILD_TYPE]))
            self.assertGreater(int(values[WILD_TYPE]), 0)


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class SelectionTieTests(unittest.TestCase):
    def _view(self, hps: list[int], scores: list[int]) -> dict[str, object]:
        return {
            "phase": "selection",
            "players": [
                {"id": index, "hp": hp, "total_score": score}
                for index, (hp, score) in enumerate(zip(hps, scores))
            ],
            "selection_order": [0, 1, 2, 3],
            "selection_remaining": [0, 1, 2, 3],
            "selection_current": 0,
        }

    def test_only_equal_hp_and_score_future_players_swap(self) -> None:
        view = self._view([100, 100, 100, 90], [10, 20, 20, 99])
        alternative, eligible = selection_tie_counterfactual(
            view, np.random.default_rng(7)
        )
        self.assertTrue(eligible)
        self.assertIsNotNone(alternative)
        assert alternative is not None
        self.assertEqual(alternative["selection_current"], 0)
        self.assertEqual(alternative["selection_remaining"][0], 0)
        self.assertEqual(
            alternative["selection_remaining"][3], 3
        )  # different stats, never moved
        self.assertNotEqual(alternative["selection_order"], view["selection_order"])
        self.assertEqual(
            sorted(alternative["selection_order"]),
            sorted(view["selection_order"]),
        )

    def test_no_tie_or_non_selection_returns_no_alternative(self) -> None:
        view = self._view([100, 99, 98, 97], [10, 20, 30, 40])
        alternative, eligible = selection_tie_counterfactual(
            view, np.random.default_rng(7)
        )
        self.assertFalse(eligible)
        self.assertIsNone(alternative)

    def test_only_current_excluded_from_permutation(self) -> None:
        view = self._view([100, 100, 100, 100], [10, 10, 10, 10])
        for seed in range(20):
            alternative, eligible = selection_tie_counterfactual(
                view, np.random.default_rng(seed)
            )
            self.assertTrue(eligible)
            assert alternative is not None
            self.assertEqual(alternative["selection_remaining"][0], 0)
            self.assertNotEqual(
                alternative["selection_remaining"], view["selection_remaining"]
            )


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class CounterfactualMetricTests(unittest.TestCase):
    def test_tv_kl_argmax_and_value_delta(self) -> None:
        original = torch.log(
            torch.tensor([[0.8, 0.2], [0.4, 0.6]], dtype=torch.float64)
        )
        alternative = torch.log(
            torch.tensor([[0.2, 0.8], [0.3, 0.7]], dtype=torch.float64)
        )
        metrics = policy_value_changes(
            original,
            torch.tensor([1.0, 2.0]),
            alternative,
            torch.tensor([1.5, 1.0]),
        )
        self.assertAlmostEqual(float(metrics["tv"][0]), 0.6)
        self.assertTrue(bool(metrics["argmax_changed"][0]))
        self.assertFalse(bool(metrics["argmax_changed"][1]))
        self.assertGreater(float(metrics["kl"][0]), 0.0)
        self.assertAlmostEqual(float(metrics["value_delta"][0]), 0.5)
        self.assertAlmostEqual(float(metrics["abs_value_delta"][1]), 1.0)

    def test_summary_and_labels(self) -> None:
        n = 4
        rows = {
            "game_id": np.asarray([0, 0, 1, 1], dtype=np.int32),
            "players": np.asarray([2, 2, 4, 4], dtype=np.int8),
            "original_value": np.asarray([1.0, 2.0, 3.0, 4.0]),
            "value_delta": np.asarray([0.1, -0.1, 0.2, 0.0]),
            "abs_value_delta": np.asarray([0.1, 0.1, 0.2, 0.0]),
            "tv": np.asarray([0.0, 0.001, 0.003, 0.0]),
            "kl": np.asarray([0.0, 0.0, 0.001, 0.0]),
            "argmax_changed": np.asarray([False, False, True, False]),
            "original_entropy": np.ones(n),
        }
        summary = summarize_rows(rows, bootstrap_samples=20, bootstrap_seed=5)
        self.assertEqual(summary["decisions"], n)
        self.assertEqual(summary["games"], 2)
        self.assertAlmostEqual(summary["mean_tv"], 0.001)
        self.assertAlmostEqual(summary["argmax_changed_rate"], 0.25)
        self.assertIsNotNone(summary["mean_tv_ci95"])
        self.assertEqual(effect_label({"decisions": 1, "mean_tv": 0.001, "argmax_changed_rate": 0.0}), "很小")
        self.assertEqual(effect_label({"decisions": 1, "mean_tv": 0.02, "argmax_changed_rate": 0.0}), "清楚响应")
        self.assertEqual(
            effect_label(
                {"decisions": 4, "mean_tv": 0.003, "argmax_changed_rate": 0.005}
            ),
            "弱/不确定",
        )

    def test_tail_weight_audit_sees_nonzero_appended_columns(self) -> None:
        model = PolicyValueNet(
            ModelConfig(
                feature_version=FEATURE_VERSION,
                input_dim=FEATURE_DIM_V5 + 88,
                hidden_dim=8,
            )
        )
        audit = first_layer_tail_audit(model)
        self.assertEqual(audit["pool1_counts"]["shape"], [8, 28])
        self.assertEqual(audit["selection_order"]["shape"], [8, 32])
        self.assertGreater(audit["pool1_counts"]["non_zero_count"], 0)


if __name__ == "__main__":
    unittest.main()
