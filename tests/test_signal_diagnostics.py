from __future__ import annotations

import math
import unittest

try:
    import numpy as np
    import torch

    from ml.engine import EngineClient
    from ml.league import collect_league
    from ml.model import ModelConfig, PolicyValueNet, masked_log_softmax
    from ml.rollout import RolloutBatch, collect_selfplay
    from ml.signal_gradient import (
        compute_shared_trunk_gradients,
        run_counterfactual_probes,
    )
    from ml.signal_statistics import (
        describe_group,
        flatten_records,
        json_safe,
        standardized_advantage_shares,
        summarize,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _minimal_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    game_id = 0
    for players in (2, 4):
        for repeat in range(2):
            game_id += 1
            for index in range(4):
                seat = index % 2
                outcome = 1.0 if (index + repeat) % 2 == 0 else -1.0
                raw_return = outcome * (players - 1)
                records.append(
                    {
                        "game_id": game_id,
                        "batch": 0,
                        "task_index": game_id,
                        "players": players,
                        "event": "none" if players == 2 else "valuable_one",
                        "controller": "selfplay" if repeat == 0 else "greedy",
                        "phase": "normal",
                        "round": 3 + index,
                        "alive": players,
                        "decision_index": index,
                        "seat_decisions": 4,
                        "opponent_index": -1,
                        "steps": 10,
                        "seat": seat,
                        "value": raw_return / 2.0,
                        "return": raw_return,
                    }
                )
    return records


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class SignalStatisticsTests(unittest.TestCase):
    def test_flatten_uses_player_count_normalization(self) -> None:
        arrays = flatten_records(_minimal_records())
        for players, raw, normalized in zip(
            arrays["players"], arrays["return"], arrays["normalized_return"]
        ):
            self.assertAlmostEqual(normalized, raw / (int(players) - 1))
        self.assertTrue(np.all(np.abs(arrays["normalized_return"]) <= 1.0))

    def test_per_player_mode_interprets_native_output_without_extra_division(
        self,
    ) -> None:
        records = _minimal_records()
        for record in records:
            players = int(record["players"])
            record["value"] = float(record["return"]) / (players - 1) / 2.0
        arrays = flatten_records(
            records, training_return_scale="per-player"
        )
        scale = arrays["players"].astype(np.float64) - 1.0
        np.testing.assert_allclose(
            arrays["normalized_value"], [float(record["value"]) for record in records]
        )
        np.testing.assert_allclose(
            arrays["normalized_return"], arrays["return"] / scale
        )
        np.testing.assert_allclose(
            arrays["raw_prediction"], arrays["value"] * scale
        )
        np.testing.assert_allclose(
            arrays["advantage"], arrays["normalized_advantage"] * scale
        )
        np.testing.assert_array_equal(
            arrays["ppo_advantage"], arrays["normalized_advantage"]
        )
        result = summarize(arrays, target_scale="per-player")
        self.assertEqual(result["target_scale"], "per-player")
        self.assertAlmostEqual(
            result["overall"]["normalized_predicted_std"],
            result["overall"]["normalized_actual_std"] / 2.0,
        )
        self.assertGreater(
            result["overall"]["normalized_explained_variance"], 0.0
        )
        self.assertAlmostEqual(
            result["overall"]["training_advantage_std"],
            result["overall"]["normalized_advantage_std"],
        )
        shares = standardized_advantage_shares(arrays)["groups"]["players"]
        for row in shares.values():
            self.assertAlmostEqual(
                row["training_advantage_square_share"],
                row["normalized_advantage_square_share"],
            )
            self.assertAlmostEqual(
                row["raw_advantage_square_share"],
                row["training_advantage_square_share"],
            )
        self.assertIn("normalized_explained_variance_by_batch", result)
        self.assertEqual(result["normalized_explained_variance_by_batch"]["batches"], 1)

    def test_unknown_training_return_scale_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "未知训练回报尺度"):
            flatten_records(_minimal_records(), training_return_scale="double")

    def test_perfect_prediction_has_positive_explained_variance(self) -> None:
        arrays = flatten_records(_minimal_records())
        result = describe_group(arrays, label="synthetic")
        # Prediction is deliberately only half the target, so it is not perfect:
        # EV = 1 - SSE/SST can still be positive, and predicted std is half actual.
        self.assertGreater(result["raw_explained_variance"], 0.0)
        self.assertAlmostEqual(
            result["raw_predicted_std"], result["raw_actual_std"] / 2.0
        )
        self.assertGreater(result["raw_calibration_slope"], 0.0)
        self.assertLessEqual(
            result["raw_explained_variance_ci95_low"],
            result["raw_explained_variance"],
        )
        self.assertGreaterEqual(
            result["raw_explained_variance_ci95_high"],
            result["raw_explained_variance"],
        )

    def test_wrong_sign_prediction_has_negative_ev_and_global_normalization(self) -> None:
        records = _minimal_records()
        for record in records:
            record["value"] = -float(record["value"])
        arrays = flatten_records(records)
        result = describe_group(arrays, label="synthetic-wrong")
        self.assertLess(result["raw_explained_variance"], 0.0)
        shares = standardized_advantage_shares(arrays)["groups"]["players"]
        self.assertAlmostEqual(
            sum(row["decision_share"] for row in shares.values()), 1.0
        )
        self.assertAlmostEqual(
            sum(row["raw_advantage_square_share"] for row in shares.values()), 1.0
        )
        self.assertAlmostEqual(
            sum(row["standardized_advantage_square_share"] for row in shares.values()),
            1.0,
        )
        self.assertAlmostEqual(
            sum(
                row["standardized_advantage_mean"] * row["decision_share"]
                for row in shares.values()
            ),
            0.0,
        )

    def test_json_safe_maps_non_finite_to_null(self) -> None:
        self.assertIsNone(json_safe(float("nan")))
        self.assertIsNone(json_safe(math.inf))
        self.assertEqual(json_safe({"a": [np.float32(1.5)]}), {"a": [1.5]})


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class SignalTraceTests(unittest.TestCase):
    def test_selfplay_diagnostic_records_match_training_tensors(self) -> None:
        torch.manual_seed(17)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        records: list[dict[str, object]] = []
        client = EngineClient()
        try:
            batch, stats = collect_selfplay(
                client,
                model,
                np.random.default_rng(5),
                games=1,
                player_choices=(2,),
                event_choices=("none",),
                seed_prefix="signal-selfplay-test",
                diagnostic_records=records,
            )
        finally:
            client.close()
        self.assertEqual(len(records), len(batch.actions))
        self.assertEqual(len(records), stats["samples"])
        np.testing.assert_allclose(
            [float(record["value"]) for record in records],
            batch.old_values.astype(np.float64),
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            [float(record["return"]) for record in records],
            batch.returns.astype(np.float64),
            rtol=0.0,
            atol=1e-6,
        )
        self.assertTrue(
            {record["phase"] for record in records}
            <= {"initial", "normal", "selection"}
        )
        self.assertTrue(all(record["players"] == 2 for record in records))

    def test_league_diagnostic_records_only_learner_decisions(self) -> None:
        torch.manual_seed(23)
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        records: list[dict[str, object]] = []
        client = EngineClient()
        try:
            batch, stats = collect_league(
                client,
                model,
                np.random.default_rng(9),
                games=1,
                player_choices=(3,),
                opponents=("greedy",),
                model_seats=1,
                event_choices=("none",),
                seed_prefix="signal-league-test",
                diagnostic_records=records,
            )
        finally:
            client.close()
        self.assertEqual(len(records), len(batch.actions))
        self.assertEqual(len(records), stats["samples"])
        seats = {int(record["seat"]) for record in records}
        self.assertEqual(len(seats), 1)
        learner_seat = next(iter(seats))
        indexed = sorted(
            (record for record in records if int(record["seat"]) == learner_seat),
            key=lambda record: int(record["decision_index"]),
        )
        self.assertEqual(
            [int(record["decision_index"]) for record in indexed],
            list(range(len(indexed))),
        )


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class SignalGradientTests(unittest.TestCase):
    @staticmethod
    def _batch(model: PolicyValueNet, seed: int) -> RolloutBatch:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        size = 8
        observations = torch.randn(
            size, model.config.input_dim, generator=generator
        ).numpy().astype(np.float32)
        action_features = torch.randn(
            size,
            model.config.action_dim,
            model.config.action_feature_dim,
            generator=generator,
        ).numpy().astype(np.float32)
        action_counts = np.full(size, model.config.action_dim, dtype=np.int64)
        actions = torch.randint(
            0, model.config.action_dim, (size,), generator=generator
        ).numpy().astype(np.int64)
        with torch.no_grad():
            logits, values = model(
                torch.from_numpy(observations), torch.from_numpy(action_features)
            )
            log_probs = masked_log_softmax(logits, torch.from_numpy(action_counts))
            old_log_probs = log_probs.gather(
                1, torch.from_numpy(actions).unsqueeze(1)
            ).squeeze(1).numpy().astype(np.float32)
        returns = torch.randn(size, generator=generator).numpy().astype(np.float32)
        return RolloutBatch(
            observations=observations,
            action_features=action_features,
            actions=actions,
            action_counts=action_counts,
            old_log_probs=old_log_probs,
            old_values=values.numpy().astype(np.float32),
            returns=returns,
            advantages=returns - values.numpy().astype(np.float32),
        )

    def test_gradient_geometry_and_counterfactual_are_read_only(self) -> None:
        torch.manual_seed(3)
        model = PolicyValueNet(ModelConfig(hidden_dim=8)).eval()
        train_batch = self._batch(model, 10)
        evaluation_batch = self._batch(model, 11)
        before = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        geometry = compute_shared_trunk_gradients(model, train_batch)
        self.assertTrue(math.isfinite(geometry["actor_gradient_l2"]))
        self.assertTrue(math.isfinite(geometry["weighted_value_gradient_l2"]))
        self.assertTrue(geometry["per_parameter"])
        probe = run_counterfactual_probes(
            model,
            train_batch,
            evaluation_batch,
            seed=21,
            epochs=1,
            minibatch_size=4,
        )
        self.assertTrue(probe["original_model_unchanged"])
        self.assertGreaterEqual(
            probe["value_only"]["policy_drift_from_original"]["mean_total_variation"],
            0.0,
        )
        self.assertIn("argmax_change_fraction", probe["full_ppo_reference_fresh_adam"]["policy_drift_from_original"])
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_full_summary_is_json_ready(self) -> None:
        arrays = flatten_records(_minimal_records())
        result = summarize(arrays)
        safe = json_safe(result)
        self.assertIn("overall", safe)
        self.assertEqual(safe["composition"]["total_decisions"], 16)
        self.assertAlmostEqual(safe["overall"]["raw_return_mean"], 0.0)

    def test_constant_target_returns_null_ev_instead_of_failing(self) -> None:
        records = _minimal_records()
        for record in records:
            record["return"] = 0.0
            record["value"] = 0.0
        arrays = flatten_records(records)
        result = describe_group(arrays, np.flatnonzero(arrays["players"] == 2), label="constant")
        self.assertIsNone(result["raw_explained_variance"])
        self.assertIsNone(result["raw_explained_variance_ci95_low"])
        safe = json_safe(summarize(arrays))
        self.assertIsNone(safe["raw_explained_variance_by_batch"]["mean"])


if __name__ == "__main__":
    unittest.main()
