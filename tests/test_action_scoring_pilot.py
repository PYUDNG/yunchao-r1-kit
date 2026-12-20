from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ml.coevo_action_scoring import (
    ACTION_PROTOCOL,
    build_evaluation_protocol,
    load_preregistration,
    validate_preregistration,
)
from ml.coevo_stress import load_protocol

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "experiments" / "r1-action-scoring-pilot-v1.json"


class ActionScoringPilotProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = load_preregistration(PROTOCOL_PATH)

    def test_real_preregistration_has_matched_arms_and_new_blocks(self) -> None:
        arms: dict[str, int] = {}
        for run in self.protocol["runs"]:
            arms[run["arm"]] = arms.get(run["arm"], 0) + 1
            self.assertEqual(run["iterations"] * run["games_per_iteration"], 4608)
        self.assertEqual(arms, {"mlp": 4, "capacity": 4})
        self.assertEqual(self.protocol["training_totals"]["total_training_games"], 36864)
        self.assertEqual(self.protocol["evaluation"]["total_games"], 47520)
        self.assertEqual(
            [row["seed"] for row in self.protocol["blocks"]],
            [20264001, 20264002, 20264003, 20264004],
        )
        candidates = {row["id"] for row in self.protocol["candidates"]}
        self.assertEqual(candidates, {run["id"] for run in self.protocol["runs"]})

    def test_validation_rejects_architecture_budget_or_eval_drift(self) -> None:
        mutations = (
            lambda p: p["variants"]["mlp"].__setitem__("interaction_hidden", 64),
            lambda p: p["variants"]["capacity"].__setitem__("capacity_rank", 32),
            lambda p: p["training"].__setitem__("learning_rate", 3e-4),
            lambda p: p["runs"][0].__setitem__("iterations", 48),
            lambda p: p["candidates"].pop(),
            lambda p: p["evaluation"].__setitem__("total_games", 64800),
            lambda p: p["analysis_plan"].__setitem__("primary_contrast", "gae_minus_mc"),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                broken = copy.deepcopy(self.protocol)
                mutate(broken)
                with self.assertRaises(ValueError):
                    validate_preregistration(broken)

    def test_validation_rejects_wrong_seed_parent_or_opponent(self) -> None:
        mutations = (
            lambda p: p["blocks"][1].__setitem__("seed", 20264001),
            lambda p: p["blocks"][0]["opponents"].pop(),
            lambda p: p["blocks"][2].__setitem__("parent", "G3S-r0-L0"),
        )
        for mutate in mutations:
            broken = copy.deepcopy(self.protocol)
            mutate(broken)
            with self.assertRaises(ValueError):
                validate_preregistration(broken)

    def test_build_evaluation_protocol_resolves_ten_children(self) -> None:
        trained = {
            row["id"]: {
                "local_path": f"unused/{row['id']}.pt",
                "sha256": f"{index + 1:064x}",
            }
            for index, row in enumerate(self.protocol["candidates"])
        }
        resolved = build_evaluation_protocol(self.protocol, trained, root=ROOT)
        self.assertEqual(resolved["protocol"], ACTION_PROTOCOL)
        self.assertEqual(resolved["baseline"]["id"], "default")
        self.assertEqual(len(resolved["candidates"]), 10)
        self.assertEqual(len(resolved["opponents"]), 6)
        self.assertEqual(
            sum(
                row["action_scoring_pilot"]["arm"] == "mlp"
                for row in resolved["candidates"]
                if row.get("action_scoring_pilot", {}).get("role")
                == "action_scoring_candidate"
            ),
            4,
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps(resolved), encoding="utf-8")
            loaded = load_protocol(path)
        self.assertEqual(loaded["protocol"], ACTION_PROTOCOL)

    def test_frozen_weights_if_present_match_hashes(self) -> None:
        missing = [
            name
            for name, row in self.protocol["weights"].items()
            if not (ROOT / row["local_path"]).is_file()
        ]
        if missing:
            self.skipTest(f"当前检出不含冻结权重：{', '.join(missing[:3])}")
        for name, row in self.protocol["weights"].items():
            with self.subTest(weight=name):
                self.assertEqual(
                    hashlib.sha256((ROOT / row["local_path"]).read_bytes()).hexdigest(),
                    row["sha256"],
                )


if __name__ == "__main__":
    unittest.main()
