from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    from ml.features import ACTION_DIM, ACTION_FEATURE_DIM, FEATURE_DIM
    from ml.model import (
        ModelConfig,
        PolicyValueNet,
        load_checkpoint,
        load_model,
        model_from_checkpoint,
        restore_appended_parameter_optimizer_state,
        save_checkpoint,
        upgrade_model_to_action_scoring,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class ActionScoringTests(unittest.TestCase):
    def test_default_layout_and_variant_parameter_budget(self) -> None:
        base = PolicyValueNet(ModelConfig(hidden_dim=256, input_dim=2365, feature_version=5))
        self.assertEqual(sum(p.numel() for p in base.parameters()), 682_305)
        self.assertFalse(any("interaction_mlp" in k or "extra_action" in k for k in base.state_dict()))
        upgraded = {}
        for mode in ("interaction_mlp", "rank_control"):
            model, config, changed = upgrade_model_to_action_scoring(
                base, base.config, action_scoring=mode
            )
            self.assertTrue(changed)
            self.assertEqual(config.action_scoring, mode)
            upgraded[mode] = sum(p.numel() for p in model.parameters())
        self.assertEqual(upgraded["interaction_mlp"], 690_754)
        self.assertEqual(upgraded["rank_control"], 690_729)
        self.assertLessEqual(
            abs(upgraded["interaction_mlp"] - upgraded["rank_control"]), 25
        )

    def test_upgrade_preserves_logits_values_and_rng_state(self) -> None:
        torch.manual_seed(53)
        base = PolicyValueNet(ModelConfig(hidden_dim=8))
        base_state = {name: value.clone() for name, value in base.state_dict().items()}
        observations = torch.randn(4, FEATURE_DIM)
        actions = torch.randn(4, ACTION_DIM, ACTION_FEATURE_DIM)
        with torch.no_grad():
            base_logits, base_values = base(observations, actions)
        for mode in ("interaction_mlp", "rank_control"):
            before = torch.get_rng_state()
            model, config, changed = upgrade_model_to_action_scoring(
                base, base.config, action_scoring=mode
            )
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(changed)
            for name, value in base_state.items():
                self.assertTrue(torch.equal(model.state_dict()[name], value))
            with torch.no_grad():
                logits, values = model(observations, actions)
                state_values = model.state_value(observations)
            self.assertTrue(torch.equal(logits, base_logits))
            self.assertTrue(torch.equal(values, base_values))
            self.assertTrue(torch.equal(state_values, base_values))
            self.assertEqual(list(model.state_dict())[: len(base_state)], list(base_state))

    def test_checkpoint_roundtrip_keeps_scoring_mode(self) -> None:
        torch.manual_seed(59)
        base = PolicyValueNet(ModelConfig(hidden_dim=8))
        for mode in ("interaction_mlp", "rank_control"):
            model, _, _ = upgrade_model_to_action_scoring(
                base, base.config, action_scoring=mode
            )
            observations = torch.randn(3, FEATURE_DIM)
            actions = torch.randn(3, ACTION_DIM, ACTION_FEATURE_DIM)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / f"{mode}.pt"
                save_checkpoint(path, model, metadata={"name": mode})
                loaded, metadata = load_model(path)
            self.assertEqual(metadata["name"], mode)
            self.assertEqual(loaded.config.action_scoring, mode)
            with torch.no_grad():
                expected = model(observations, actions)
                actual = loaded(observations, actions)
            self.assertTrue(torch.equal(expected[0], actual[0]))
            self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_old_config_without_new_fields_loads_as_bilinear(self) -> None:
        base = PolicyValueNet(ModelConfig(hidden_dim=8))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            save_checkpoint(path, base, metadata={"name": "old-format"})
            payload = load_checkpoint(path)
            for field in ("action_scoring", "interaction_hidden", "capacity_rank"):
                payload["model_config"].pop(field)
            loaded, config = model_from_checkpoint(payload)
        self.assertEqual(config.action_scoring, "bilinear")
        self.assertEqual(config.interaction_hidden, 128)
        self.assertEqual(config.capacity_rank, 26)
        self.assertEqual(
            set(loaded.state_dict()),
            set(base.state_dict()),
        )

    def test_optimizer_restores_parent_moments_and_trains_new_parameters(self) -> None:
        for mode in ("interaction_mlp", "rank_control"):
            torch.manual_seed(61)
            base = PolicyValueNet(ModelConfig(hidden_dim=8))
            optimizer = torch.optim.Adam(base.parameters(), lr=1.0e-3)
            loss = sum(p.square().mean() for p in base.parameters())
            loss.backward()
            optimizer.step()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "parent.pt"
                save_checkpoint(
                    path, base, metadata={"name": mode}, optimizer=optimizer
                )
                payload = load_checkpoint(path)
                model, config, changed = upgrade_model_to_action_scoring(
                    base, base.config, action_scoring=mode
                )
                self.assertTrue(changed)
                added_tensors = sum(
                    1
                    for name, parameter in model.named_parameters()
                    if name.startswith("interaction_mlp.")
                    or name.startswith("extra_action_trunk.")
                    or name.startswith("extra_action_weights.")
                )
                resumed = torch.optim.Adam(model.parameters(), lr=1.0e-4)
                restore_appended_parameter_optimizer_state(
                    resumed,
                    payload,
                    added_parameter_tensors=added_tensors,
                    learning_rate=1.0e-4,
                    device=torch.device("cpu"),
                )
            self.assertEqual(resumed.param_groups[0]["lr"], 1.0e-4)
            for name, parameter in model.named_parameters():
                if name.startswith("interaction_mlp.") or name.startswith("extra_action"):
                    self.assertNotIn(parameter, resumed.state)
                else:
                    original = base.state_dict()[name]
                    self.assertTrue(
                        torch.equal(original, model.state_dict()[name])
                    )
                    parent_state = optimizer.state[dict(base.named_parameters())[name]]
                    for key in ("step", "exp_avg", "exp_avg_sq"):
                        self.assertTrue(
                            torch.equal(
                                parent_state[key],
                                resumed.state[parameter][key],
                            )
                        )
            observations = torch.randn(2, FEATURE_DIM)
            actions = torch.randn(2, ACTION_DIM, ACTION_FEATURE_DIM)
            for _ in range(2):
                resumed.zero_grad()
                logits, values = model(observations, actions)
                (logits.square().mean() + values.square().mean()).backward()
                resumed.step()
            new_parameters = [
                parameter
                for name, parameter in model.named_parameters()
                if name.startswith("interaction_mlp.") or name.startswith("extra_action")
            ]
            self.assertTrue(all(p.grad is not None for p in new_parameters))
            self.assertTrue(any(p.abs().sum().item() > 0 for p in new_parameters))


if __name__ == "__main__":
    unittest.main()
