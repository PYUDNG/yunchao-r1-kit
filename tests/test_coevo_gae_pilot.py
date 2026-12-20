from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ml.coevo_gae_pilot import (
    GAE_PROTOCOL,
    build_evaluation_protocol,
    load_preregistration,
    validate_preregistration,
)
from ml.coevo_stress import load_protocol

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "experiments" / "r1-coevolution-gae-pilot-v1.json"


class GaePilotProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_preregistration(PROTOCOL_PATH)

    def test_real_preregistration_is_paired_and_new_controls_are_planned(self):
        arms = {}
        for run in self.protocol["runs"]:
            arms[run["arm"]] = arms.get(run["arm"], 0) + 1
            self.assertEqual(run["iterations"] * run["games_per_iteration"], 4608)
        self.assertEqual(arms, {"mc": 4, "gae": 4})
        self.assertEqual(self.protocol["gae"]["lambda"], 0.95)
        self.assertEqual(self.protocol["gae"]["gamma"], 1.0)
        self.assertEqual(self.protocol["training_totals"]["total_training_games"], 36864)
        self.assertEqual(self.protocol["evaluation"]["total_games"], 47520)
        candidates = {candidate["id"] for candidate in self.protocol["candidates"]}
        self.assertEqual(candidates, {run["id"] for run in self.protocol["runs"]})

    def test_protocol_validation_rejects_lambda_budget_or_weight_change(self):
        changes = (
            lambda p: p["gae"].__setitem__("lambda", 0.9),
            lambda p: p["runs"][0].__setitem__("iterations", 48),
            lambda p: p["candidates"].pop(),
            lambda p: p["training"].__setitem__("value_coef", 0.25),
            lambda p: p["evaluation"].__setitem__("total_games", 64800),
        )
        for change in changes:
            with self.subTest(change=change):
                broken = copy.deepcopy(self.protocol)
                change(broken)
                with self.assertRaises(ValueError):
                    validate_preregistration(broken)

    def test_protocol_validation_rejects_same_parent_wrong_seed_or_opponents(self):
        for mutate in (
            lambda p: p["blocks"][1].__setitem__("seed", 20263001),
            lambda p: p["blocks"][0]["opponents"].pop(),
            lambda p: p["blocks"][2].__setitem__("parent", "G3S-r0-L0"),
        ):
            broken = copy.deepcopy(self.protocol)
            mutate(broken)
            with self.assertRaises(ValueError):
                validate_preregistration(broken)

    def test_build_evaluation_protocol_resolves_eight_candidates(self):
        trained = {
            row["id"]: {
                "local_path": f"unused/{row['id']}.pt",
                "sha256": f"{index + 1:064x}",
            }
            for index, row in enumerate(self.protocol["candidates"])
        }
        resolved = build_evaluation_protocol(self.protocol, trained, root=ROOT)
        self.assertEqual(resolved["protocol"], GAE_PROTOCOL)
        self.assertEqual(resolved["baseline"]["id"], "default")
        # Two parent references plus eight fresh children.
        self.assertEqual(len(resolved["candidates"]), 10)
        self.assertEqual(len(resolved["opponents"]), 6)
        self.assertEqual(
            sum(
                row["gae_pilot"]["arm"] == "gae"
                for row in resolved["candidates"]
                if row["gae_pilot"].get("role") == "gae_mechanism_candidate"
            ),
            4,
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps(resolved), encoding="utf-8")
            loaded = load_protocol(path)
        self.assertEqual(loaded["protocol"], GAE_PROTOCOL)

    def test_build_evaluation_protocol_rejects_bad_hash_or_missing_arm(self):
        trained = {
            row["id"]: {
                "local_path": f"unused/{row['id']}.pt",
                "sha256": "bad",
            }
            for row in self.protocol["candidates"]
        }
        with self.assertRaises(ValueError):
            build_evaluation_protocol(self.protocol, trained, root=ROOT)
        trained = {
            row["id"]: {
                "local_path": f"unused/{row['id']}.pt",
                "sha256": f"{index + 1:064x}",
            }
            for index, row in enumerate(self.protocol["candidates"])
        }
        trained.pop("gae-s0-a-gae")
        with self.assertRaises(ValueError):
            build_evaluation_protocol(self.protocol, trained, root=ROOT)

    def test_frozen_weights_if_present_match_their_hashes(self):
        # Weights are Git-ignored; a clean source-only checkout skips this check.
        missing = [
            name
            for name, row in self.protocol["weights"].items()
            if not (ROOT / row["local_path"]).is_file()
        ]
        if missing:
            self.skipTest(f"当前检出不含冻结权重：{', '.join(missing[:3])}")
        for name, row in self.protocol["weights"].items():
            with self.subTest(weight=name):
                digest = hashlib.sha256((ROOT / row["local_path"]).read_bytes()).hexdigest()
                self.assertEqual(digest, row["sha256"])


if __name__ == "__main__":
    unittest.main()
