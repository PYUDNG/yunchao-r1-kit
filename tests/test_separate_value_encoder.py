from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    from ml.features import (
        ACTION_DIM,
        ACTION_FEATURE_DIM,
        FEATURE_DIM,
        FEATURE_VERSION,
    )
    from ml.model import (
        ModelConfig,
        PolicyValueNet,
        load_checkpoint,
        load_model,
        masked_log_softmax,
        restore_separated_value_encoder_optimizer_state,
        save_checkpoint,
        upgrade_model_to_separate_value_encoder,
    )
    from ml.ppo import ppo_update
    from ml.rollout import RolloutBatch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def make_separated_model(seed: int = 37) -> PolicyValueNet:
    torch.manual_seed(seed)
    shared = PolicyValueNet(ModelConfig(hidden_dim=8))
    separated, _, changed = upgrade_model_to_separate_value_encoder(
        shared, shared.config
    )
    if not changed:
        raise AssertionError("共享编码器模型应当可以迁移")
    return separated


def make_batch(seed: int = 97):
    rng = np.random.default_rng(seed)
    observations = torch.randn(12, FEATURE_DIM)
    action_features = torch.randn(12, ACTION_DIM, ACTION_FEATURE_DIM)
    counts = torch.full((12,), 20, dtype=torch.long)
    actions = torch.from_numpy(rng.integers(0, 20, size=12))
    model = make_separated_model()
    with torch.no_grad():
        logits, values = model(observations, action_features)
        log_probs = masked_log_softmax(logits, counts)
        old_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    return RolloutBatch(
        observations=observations.numpy(),
        action_features=action_features.numpy(),
        actions=actions.numpy(),
        action_counts=counts.numpy(),
        old_log_probs=old_log_probs.numpy().astype(np.float32),
        old_values=values.numpy().astype(np.float32),
        returns=np.linspace(-1.0, 1.0, 12).astype(np.float32),
        advantages=np.linspace(-1.0, 1.0, 12).astype(np.float32),
    )


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class SeparateValueEncoderTests(unittest.TestCase):
    def test_default_config_and_state_layout_stay_unchanged(self) -> None:
        model = PolicyValueNet(ModelConfig(hidden_dim=8))
        self.assertFalse(model.config.separate_value_encoder)
        self.assertIsNone(model.value_trunk)
        self.assertFalse(any(key.startswith("value_trunk.") for key in model.state_dict()))
        old_config = ModelConfig(
            input_dim=FEATURE_DIM,
            action_feature_dim=ACTION_FEATURE_DIM,
            hidden_dim=8,
            action_dim=ACTION_DIM,
            feature_version=FEATURE_VERSION,
        )
        self.assertFalse(old_config.separate_value_encoder)

    def test_upgrade_copies_weights_and_preserves_both_outputs(self) -> None:
        torch.manual_seed(41)
        shared = PolicyValueNet(ModelConfig(hidden_dim=8))
        shared.eval()
        rng_state = torch.get_rng_state()
        separated, config, changed = upgrade_model_to_separate_value_encoder(
            shared, shared.config
        )
        self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
        separated.eval()
        self.assertTrue(changed)
        self.assertTrue(config.separate_value_encoder)
        self.assertEqual(
            list(separated.state_dict())[: len(shared.state_dict())],
            list(shared.state_dict()),
        )
        for name, tensor in shared.state_dict().items():
            self.assertTrue(torch.equal(tensor, separated.state_dict()[name]))
        for suffix in ("0.weight", "0.bias", "2.weight", "2.bias"):
            self.assertTrue(
                torch.equal(
                    shared.state_dict()[f"trunk.{suffix}"],
                    separated.state_dict()[f"value_trunk.{suffix}"],
                )
            )
        observations = torch.randn(5, FEATURE_DIM)
        action_features = torch.randn(5, ACTION_DIM, ACTION_FEATURE_DIM)
        with torch.no_grad():
            shared_logits, shared_values = shared(observations, action_features)
            separated_logits, separated_values = separated(
                observations, action_features
            )
            shared_state_values = shared.state_value(observations)
            separated_state_values = separated.state_value(observations)
        self.assertTrue(torch.equal(shared_logits, separated_logits))
        self.assertTrue(torch.equal(shared_values, separated_values))
        self.assertTrue(torch.equal(shared_state_values, separated_state_values))

    def test_separated_checkpoint_roundtrip(self) -> None:
        model = make_separated_model(43)
        observations = torch.randn(3, FEATURE_DIM)
        action_features = torch.randn(3, ACTION_DIM, ACTION_FEATURE_DIM)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "separated.pt"
            save_checkpoint(path, model, metadata={"name": "separated-test"})
            loaded, metadata = load_model(path)
        self.assertEqual(metadata["name"], "separated-test")
        self.assertTrue(loaded.config.separate_value_encoder)
        with torch.no_grad():
            expected = model(observations, action_features)
            actual = loaded(observations, action_features)
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_optimizer_state_continues_and_seeds_value_encoder_moments(self) -> None:
        torch.manual_seed(47)
        shared = PolicyValueNet(ModelConfig(hidden_dim=8))
        optimizer = torch.optim.Adam(shared.parameters(), lr=1.0e-3)
        loss = sum((parameter.square().mean() for parameter in shared.parameters()))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared.pt"
            save_checkpoint(
                path,
                shared,
                metadata={"name": "optimizer-parent"},
                optimizer=optimizer,
            )
            payload = load_checkpoint(path)
            separated, config, changed = upgrade_model_to_separate_value_encoder(
                shared, shared.config
            )
            self.assertTrue(changed)
            resumed = torch.optim.Adam(separated.parameters(), lr=1.0e-4)
            restore_separated_value_encoder_optimizer_state(
                resumed,
                separated,
                payload,
                learning_rate=1.0e-4,
                device=torch.device("cpu"),
            )
        self.assertTrue(config.separate_value_encoder)
        self.assertEqual(resumed.param_groups[0]["lr"], 1.0e-4)
        self.assertEqual(len(resumed.state), len(list(separated.parameters())))
        for suffix in ("0.weight", "0.bias", "2.weight", "2.bias"):
            source = dict(shared.named_parameters())[f"trunk.{suffix}"]
            target = dict(separated.named_parameters())[f"value_trunk.{suffix}"]
            for key in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(optimizer.state[source][key], resumed.state[target][key])
                )
                self.assertIsNot(
                    optimizer.state[source][key], resumed.state[target][key]
                )

    def test_value_coefficient_cannot_change_policy_update_when_separated(self) -> None:
        batch = make_batch()
        base = make_separated_model()
        results = []
        for value_coef in (0.0, 1.0):
            model = copy.deepcopy(base)
            optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
            metrics = ppo_update(
                model,
                optimizer,
                batch,
                epochs=1,
                minibatch_size=4,
                value_coef=value_coef,
                rng=np.random.default_rng(101),
            )
            results.append((model, metrics))
        first, second = results[0][0], results[1][0]
        value_names = {
            name for name, _ in first.named_parameters() if name.startswith("value")
        }
        for (name, first_parameter), (_, second_parameter) in zip(
            first.named_parameters(), second.named_parameters()
        ):
            if name in value_names:
                continue
            self.assertTrue(
                torch.equal(first_parameter, second_parameter),
                msg=f"策略侧参数 {name} 不应受价值系数影响",
            )
        self.assertFalse(
            all(
                torch.equal(first.state_dict()[name], second.state_dict()[name])
                for name in first.state_dict()
                if name.startswith("value")
            )
        )
        for metrics in (results[0][1], results[1][1]):
            self.assertIn("policy_grad_norm", metrics)
            self.assertIn("value_grad_norm", metrics)
            self.assertTrue(np.isfinite(metrics["policy_grad_norm"]))
            self.assertTrue(np.isfinite(metrics["value_grad_norm"]))
        self.assertEqual(results[0][1]["policy_grad_norm"], results[1][1]["policy_grad_norm"])


if __name__ == "__main__":
    unittest.main()
