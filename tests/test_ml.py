from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ml.engine import EngineClient
from ml.features import (
    ACTION_DIM,
    ACTION_FEATURE_DIM,
    EVENT_EFFECTS,
    EVENT_FEATURES,
    EVENT_KEYS,
    EVENT_TAIL_FEATURES,
    FEATURE_DIM,
    FEATURE_DIM_V4,
    FEATURE_DIM_V5,
    FEATURE_DIM_V6,
    POOL_CARD_TYPE_COUNT,
    SELECTION_FEATURE_COUNT,
    V6_TAIL_FEATURES,
    action_count,
    action_from_index,
    actors_for,
    build_action_features,
    encode_view,
    feature_dim,
)
from ml.games import ALL_EVENTS, parse_event_choices

try:
    import torch

    from ml.analysis import ModelAnalyzer, analyze_candidates
    from ml.compare import paired_gate_failures, compare_models
    from ml.evaluate import play_game
    from ml.imitation import collect_imitation, imitation_update
    from ml.league import collect_league
    from ml.model import (
        ModelConfig,
        PolicyValueNet,
        load_checkpoint,
        load_model,
        restore_optimizer_state,
        save_checkpoint,
        upgrade_model_to_current,
    )
    from ml.ppo import ppo_update
    from ml.rollout import RolloutBatch, collect_selfplay

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class MlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = EngineClient()
        torch.manual_seed(7)
        cls.model = PolicyValueNet(ModelConfig(hidden_dim=16))
        cls.model.eval()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()

    def test_feature_layout_and_action_space(self) -> None:
        response = self.client.call(
            "new_game", players=4, event="none", seed="ml-features", select_order="random"
        )
        view = response["view"]
        self.assertEqual(actors_for(view), [0, 1, 2, 3])
        self.assertEqual(action_count(view), 20)
        for player in view["players"]:
            self.assertEqual(len(player["line_counts"]), 15)
            self.assertEqual(len(player["line_details"]), 15)
            for detail, counts in zip(player["line_details"], player["line_counts"]):
                self.assertEqual(len(counts), 4)
                self.assertEqual(sum(counts), detail["filled"])
        for player in actors_for(view):
            features = encode_view(view, player)
            self.assertEqual(features.shape, (FEATURE_DIM,))
            self.assertTrue(np.isfinite(features).all())
        normal_analysis = self.client.call(
            "analyze", state=response["state"], player=0, limit=180
        )
        normal_actions = build_action_features(view, normal_analysis["candidates"])
        self.assertEqual(normal_actions.shape, (ACTION_DIM, ACTION_FEATURE_DIM))
        self.assertTrue(np.isfinite(normal_actions).all())
        for _ in range(7):
            actions = [
                {"player": player, "position": 0} for player in actors_for(view)
            ]
            response = self.client.call("step", state=response["state"], actions=actions)
            view = response["view"]
        self.assertEqual(view["phase"], "selection")
        self.assertEqual(action_count(view), len(view["selection_cards"]) * 20)
        card_id, position = action_from_index(view, 2 * 20 + 5)
        self.assertEqual((card_id, position), (3, 5))
        selection_analysis = self.client.call(
            "analyze",
            state=response["state"],
            player=view["selection_current"],
            limit=180,
        )
        selection_actions = build_action_features(
            view, selection_analysis["candidates"]
        )
        self.assertEqual(selection_actions.shape, (ACTION_DIM, ACTION_FEATURE_DIM))
        with torch.no_grad():
            logits, values = self.model(
                torch.from_numpy(encode_view(view, view["selection_current"])).unsqueeze(0),
                torch.from_numpy(selection_actions).unsqueeze(0),
            )
        self.assertEqual(tuple(logits.shape), (1, ACTION_DIM))
        self.assertEqual(tuple(values.shape), (1,))
        self.assertLessEqual(action_count(view), ACTION_DIM)

    def test_event_feature_layout(self) -> None:
        self.assertEqual(feature_dim(4), FEATURE_DIM_V4)
        self.assertEqual(feature_dim(5), FEATURE_DIM_V5)
        self.assertEqual(FEATURE_DIM_V5, FEATURE_DIM_V4 + EVENT_TAIL_FEATURES)
        self.assertEqual(feature_dim(6), FEATURE_DIM_V6)
        self.assertEqual(FEATURE_DIM, FEATURE_DIM_V6)
        self.assertEqual(FEATURE_DIM_V6, FEATURE_DIM_V5 + V6_TAIL_FEATURES)
        self.assertEqual(V6_TAIL_FEATURES, 2 * POOL_CARD_TYPE_COUNT + SELECTION_FEATURE_COUNT)
        for key in EVENT_KEYS:
            response = self.client.call(
                "new_game",
                players=2,
                event=key,
                seed=f"ml-event-{key}",
                select_order="random",
            )
            view = response["view"]
            self.assertEqual(view["event"]["key"], key)
            features = encode_view(view, 0, feature_version=5)
            event_block = features[-EVENT_TAIL_FEATURES:]
            one_hot = event_block[:EVENT_FEATURES]
            self.assertEqual(int(one_hot[EVENT_KEYS.index(key)]), 1)
            self.assertEqual(int(one_hot.sum()), 1)
            effect = event_block[EVENT_FEATURES : EVENT_FEATURES + 4]
            self.assertEqual(tuple(int(value) for value in effect), EVENT_EFFECTS[key])
        self.assertEqual(parse_event_choices("all"), ALL_EVENTS)
        self.assertEqual(parse_event_choices("none"), ("none",))

        response = self.client.call(
            "new_game",
            players=2,
            event="foresee",
            seed="ml-event-foresee-card",
            select_order="random",
        )
        state = response["state"]
        view = response["view"]
        actions = [
            {"player": player["id"], "position": 0}
            for player in view["players"]
            if player["alive"]
        ]
        response = self.client.call("step", state=state, actions=actions)
        state = response["state"]
        view = response["view"]
        self.assertEqual(view["phase"], "normal")
        self.assertIsNotNone(view["next_card"])
        features = encode_view(view, 0, feature_version=5)
        next_block = features[-10:]
        self.assertGreater(float(next_block.sum()), 0.0)

        v5_view = response["view"]
        v5_reference = encode_view(v5_view, 0, feature_version=5)
        v6_features = encode_view(v5_view, 0)
        self.assertTrue(np.array_equal(v6_features[:FEATURE_DIM_V5], v5_reference))
        self.assertAlmostEqual(
            float(v6_features[FEATURE_DIM_V5:FEATURE_DIM_V5 + POOL_CARD_TYPE_COUNT].sum()),
            float(sum(v5_view["pool1_remaining_counts"])) / 5.0,
            places=5,
        )
        self.assertAlmostEqual(
            float(
                v6_features[
                    FEATURE_DIM_V5 + POOL_CARD_TYPE_COUNT:FEATURE_DIM_V5 + 2 * POOL_CARD_TYPE_COUNT
                ].sum()
            ),
            float(sum(v5_view["pool2_remaining_counts"])) / 5.0,
            places=5,
        )

    def test_v6_input_exposes_pool_counts_and_selection_order(self) -> None:
        for key in EVENT_KEYS:
            response = self.client.call(
                "new_game",
                players=4,
                event=key,
                seed=f"ml-v6-pools-{key}",
                select_order="random",
            )
            view = response["view"]
            for pool in ("pool1", "pool2"):
                counts = view[f"{pool}_remaining_counts"]
                self.assertEqual(len(counts), POOL_CARD_TYPE_COUNT)
                self.assertTrue(all(isinstance(value, int) and value >= 0 for value in counts))
                self.assertEqual(sum(counts), view[f"{pool}_remaining"])
            for player in actors_for(view):
                features = encode_view(view, player)
                self.assertEqual(features.shape, (FEATURE_DIM,))
                self.assertTrue(np.isfinite(features).all())

        response = self.client.call(
            "new_game",
            players=4,
            event="none",
            seed="ml-v6-selection-order",
            select_order="random",
        )
        for _ in range(7):
            view = response["view"]
            actions = [
                {"player": player["id"], "position": 0}
                for player in view["players"]
                if player["alive"]
            ]
            response = self.client.call("step", state=response["state"], actions=actions)
        view = response["view"]
        self.assertEqual(view["phase"], "selection")
        encoder = view["selection_current"]
        encoded = encode_view(view, encoder)
        selection_block = encoded[-SELECTION_FEATURE_COUNT:].reshape(8, 4)
        order = view["selection_order"]
        remaining = view["selection_remaining"]
        players_by_id = {int(player["id"]): player for player in view["players"]}
        ordered_ids = [encoder] + sorted(
            (player_id for player_id in players_by_id if player_id != encoder),
            key=lambda value: (
                0 if players_by_id[value]["alive"] else 1,
                -float(players_by_id[value]["total_score"]),
                -float(players_by_id[value]["hp"]),
                int(players_by_id[value]["out_round"]),
                value,
            ),
        )
        for slot, player_id in enumerate(ordered_ids):
            if not players_by_id[player_id]["alive"]:
                continue
            self.assertAlmostEqual(
                float(selection_block[slot, 0]), (order.index(player_id) + 1) / 8.0
            )
            self.assertEqual(bool(selection_block[slot, 1]), player_id == encoder)
            self.assertEqual(bool(selection_block[slot, 2]), player_id not in remaining)
            self.assertEqual(
                bool(selection_block[slot, 3]),
                player_id in remaining and player_id != encoder,
            )

        response = self.client.call(
            "new_game",
            players=2,
            event="palette",
            seed="ml-v6-palette-wilds",
            select_order="random",
        )
        counts = response["view"]["pool1_remaining_counts"]
        self.assertEqual(counts[27], 5)
        self.assertEqual(sum(counts), response["view"]["pool1_remaining"])

    def test_older_input_upgrades_preserve_old_output(self) -> None:
        torch.manual_seed(23)
        old_config = ModelConfig(
            input_dim=FEATURE_DIM_V4,
            hidden_dim=16,
            feature_version=4,
        )
        old_model = PolicyValueNet(old_config)
        upgraded, upgraded_config, changed = upgrade_model_to_current(old_model, old_config)
        self.assertTrue(changed)
        self.assertEqual(upgraded_config.feature_version, 6)
        self.assertEqual(upgraded_config.input_dim, FEATURE_DIM)
        response = self.client.call(
            "new_game",
            players=2,
            event="none",
            seed="ml-v4-upgrade",
            select_order="random",
        )
        view = response["view"]
        analysis = self.client.call(
            "analyze", state=response["state"], player=0, limit=180
        )
        action_features = torch.from_numpy(
            build_action_features(view, analysis["candidates"])
        ).unsqueeze(0)
        v4_input = torch.from_numpy(encode_view(view, 0, feature_version=4)).unsqueeze(0)
        current_input = torch.from_numpy(encode_view(view, 0)).unsqueeze(0)
        with torch.no_grad():
            old_logits, old_values = old_model(v4_input, action_features)
            new_logits, new_values = upgraded(current_input, action_features)
        self.assertTrue(torch.allclose(old_logits, new_logits))
        self.assertTrue(torch.allclose(old_values, new_values))

        old_v5_config = ModelConfig(
            input_dim=FEATURE_DIM_V5,
            hidden_dim=16,
            feature_version=5,
        )
        old_v5_model = PolicyValueNet(old_v5_config)
        upgraded_v5, upgraded_v5_config, changed_v5 = upgrade_model_to_current(
            old_v5_model, old_v5_config
        )
        self.assertTrue(changed_v5)
        self.assertEqual(upgraded_v5_config.feature_version, 6)
        self.assertEqual(upgraded_v5_config.input_dim, FEATURE_DIM_V6)
        v5_input = torch.from_numpy(encode_view(view, 0, feature_version=5)).unsqueeze(0)
        with torch.no_grad():
            old_v5_logits, old_v5_values = old_v5_model(v5_input, action_features)
            new_v5_logits, new_v5_values = upgraded_v5(current_input, action_features)
        self.assertTrue(torch.allclose(old_v5_logits, new_v5_logits))
        self.assertTrue(torch.allclose(old_v5_values, new_v5_values))

    def test_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, self.model, metadata={"name": "test", "iteration": 3})
            loaded, metadata = load_model(path)
            self.assertEqual(metadata["name"], "test")
            sample = torch.randn(2, FEATURE_DIM)
            sample_actions = torch.randn(2, ACTION_DIM, ACTION_FEATURE_DIM)
            with torch.no_grad():
                baseline_logits, baseline_values = self.model(sample, sample_actions)
                loaded_logits, loaded_values = loaded(sample, sample_actions)
            self.assertTrue(torch.allclose(baseline_logits, loaded_logits))
            self.assertTrue(torch.allclose(baseline_values, loaded_values))

    def test_restore_optimizer_uses_requested_learning_rate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1.0e-3)
            save_checkpoint(
                path,
                self.model,
                metadata={"name": "optimizer-test"},
                optimizer=optimizer,
            )
            payload = load_checkpoint(path)
            resumed = torch.optim.Adam(self.model.parameters(), lr=1.0e-4)
            restore_optimizer_state(
                resumed,
                payload,
                learning_rate=1.0e-4,
                device=torch.device("cpu"),
            )
            self.assertEqual(resumed.param_groups[0]["lr"], 1.0e-4)

    def test_ppo_update_and_selfplay_smoke(self) -> None:
        rng = np.random.default_rng(11)
        batch, stats = collect_selfplay(
            self.client,
            self.model,
            rng,
            games=1,
            player_choices=(2,),
        )
        self.assertGreater(batch.observations.shape[0], 0)
        self.assertEqual(batch.observations.shape[1], FEATURE_DIM)
        self.assertGreater(stats["average_steps"], 0.0)
        self.assertEqual(stats["events"], {"none": 1})
        self.assertTrue(np.isfinite(batch.advantages).all())
        model = PolicyValueNet(ModelConfig(hidden_dim=16))
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
        metrics = ppo_update(
            model,
            optimizer,
            batch,
            epochs=1,
            minibatch_size=64,
            rng=rng,
        )
        self.assertTrue(np.isfinite(metrics["policy_loss"]))
        self.assertTrue(np.isfinite(metrics["value_loss"]))

        observations = torch.randn(8, FEATURE_DIM)
        action_features = torch.randn(8, ACTION_DIM, ACTION_FEATURE_DIM)
        counts = torch.full((8,), 20, dtype=torch.long)
        with torch.no_grad():
            logits, values = model(observations, action_features)
            from ml.model import masked_log_softmax

            log_probs = masked_log_softmax(logits, counts)
            actions = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
            old_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1).numpy()
        synthetic = RolloutBatch(
            observations=observations.numpy(),
            action_features=action_features.numpy(),
            actions=actions.numpy(),
            action_counts=counts.numpy(),
            old_log_probs=old_log_probs.astype(np.float32),
            old_values=values.numpy(),
            returns=np.linspace(-3.0, 3.0, 8).astype(np.float32),
            advantages=np.linspace(-1.0, 1.0, 8).astype(np.float32),
        )
        metrics = ppo_update(model, optimizer, synthetic, epochs=1, minibatch_size=4, rng=rng)
        self.assertTrue(np.isfinite(metrics["policy_loss"]))

    def test_model_analysis_and_evaluation(self) -> None:
        response = self.client.call(
            "new_game", players=2, event="none", seed="ml-analysis", select_order="random"
        )
        state = response["state"]
        view = response["view"]
        analysis = self.client.call("analyze", state=state, player=0, limit=180)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, self.model, metadata={"name": "tiny-test"})
            analyzer = ModelAnalyzer(path)
            result = analyze_candidates(
                analyzer,
                view,
                player=0,
                candidates=analysis["candidates"],
                limit=5,
            )
            self.assertEqual(result["analyzer"], "model")
            self.assertEqual(len(result["candidates"]), 5)
            self.assertTrue(result["candidates"][0]["recommended"])
            probabilities = [candidate["model_probability"] for candidate in result["candidates"]]
            self.assertEqual(probabilities, sorted(probabilities, reverse=True))
            self.assertTrue(all(0.0 <= probability <= 1.0 for probability in probabilities))
            self.assertIn("预计终局名次分", result["note"])

        game = play_game(
            self.client,
            self.model,
            ["model", "greedy"],
            seed="ml-eval-smoke",
            event="valuable_one",
        )
        self.assertEqual(len(game["rank_scores"]), 2)
        self.assertEqual(game["event"], "valuable_one")
        self.assertGreater(game["steps"], 0)

    def test_paired_model_comparison(self) -> None:
        client = self.client
        comparison = compare_models(
            client,
            self.model,
            self.model,
            players_list=(2,),
            events=("none", "valuable_one"),
            opponent="greedy",
            games=1,
            seed_base="ml-compare",
        )
        self.assertEqual(len(comparison["results"]), 2)
        self.assertEqual(comparison["aggregate_none"]["pairs"], 1)
        self.assertEqual(comparison["aggregate_events"]["pairs"], 1)
        self.assertEqual(comparison["aggregate_events"]["mean_diff"], 0.0)
        self.assertTrue(paired_gate_failures(comparison))

    def test_archive_code_version_fallback(self) -> None:
        from scripts import m1_train

        with mock.patch.dict(
            os.environ,
            {"YUNCHAO_CODE_COMMIT": "abc123", "YUNCHAO_CODE_DIRTY": "true"},
        ):
            self.assertEqual(m1_train.code_commit(), "abc123")
            self.assertTrue(m1_train.code_dirty())

    def test_training_can_keep_feature_v5_for_v5_continuation(self) -> None:
        from scripts import m1_train

        config = m1_train.training_model_config(
            hidden_dim=256, feature_version=5
        )
        self.assertEqual(config.feature_version, 5)
        self.assertEqual(config.input_dim, FEATURE_DIM_V5)
        config_v6 = m1_train.training_model_config(
            hidden_dim=256, feature_version=6
        )
        self.assertEqual(config_v6.feature_version, 6)
        self.assertEqual(config_v6.input_dim, FEATURE_DIM_V6)

    def test_imitation_and_league_smoke(self) -> None:
        rng = np.random.default_rng(19)
        imitation_batch, imitation_stats = collect_imitation(
            self.client,
            rng,
            games=1,
            player_choices=(2,),
            event_choices=("big_coming",),
        )
        self.assertGreater(imitation_stats["samples"], 0)
        self.assertEqual(imitation_stats["events"], {"big_coming": 1})
        self.assertEqual(imitation_batch.observations.shape[1], FEATURE_DIM)
        model = PolicyValueNet(ModelConfig(hidden_dim=16))
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
        metrics = imitation_update(
            model, optimizer, imitation_batch, epochs=1, minibatch_size=64, rng=rng
        )
        self.assertTrue(np.isfinite(metrics["cross_entropy"]))
        self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)

        league_batch, league_stats = collect_league(
            self.client,
            model,
            rng,
            games=1,
            player_choices=(2,),
            opponents=("greedy",),
            event_choices=("valuable_one",),
        )
        self.assertGreater(league_stats["samples"], 0)
        self.assertEqual(league_stats["events"], {"valuable_one": 1})
        self.assertEqual(league_batch.observations.shape[1], FEATURE_DIM)
        ppo_metrics = ppo_update(
            model, optimizer, league_batch, epochs=1, minibatch_size=64, rng=rng
        )
        self.assertTrue(np.isfinite(ppo_metrics["policy_loss"]))

    def test_imitation_uses_requested_feature_version(self) -> None:
        """From-scratch v5 training must not feed the default v6 observations."""
        rng = np.random.default_rng(19)
        batch, stats = collect_imitation(
            self.client,
            rng,
            games=1,
            player_choices=(2,),
            event_choices=("big_coming",),
            feature_version=5,
        )
        self.assertGreater(stats["samples"], 0)
        self.assertEqual(batch.observations.shape[1], FEATURE_DIM_V5)
        model = PolicyValueNet(
            ModelConfig(hidden_dim=16, input_dim=FEATURE_DIM_V5, feature_version=5)
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
        metrics = imitation_update(
            model, optimizer, batch, epochs=1, minibatch_size=64, rng=rng
        )
        self.assertTrue(np.isfinite(metrics["cross_entropy"]))


if __name__ == "__main__":
    unittest.main()
