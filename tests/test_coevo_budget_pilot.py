from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from ml.coevo_budget_pilot import (
    BUDGET_PROTOCOL,
    build_evaluation_protocol,
    load_preregistration,
    validate_preregistration,
)
from ml.coevo_stress import load_protocol

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "experiments" / "r1-coevolution-budget-pilot-v1.json"


class BudgetPilotTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_preregistration(PROTOCOL_PATH)

    def test_real_preregistration_has_frozen_doses_and_counts(self):
        counts = {}
        for candidate in self.protocol["candidates"]:
            counts[candidate["arm"]] = counts.get(candidate["arm"], 0) + 1
        self.assertEqual(counts, {"baseline24": 4, "wide24": 4, "long96": 4})
        self.assertEqual(self.protocol["evaluation"]["total_games"], 64800)
        self.assertEqual(self.protocol["training_totals"]["total_training_games"], 36864)

    def test_protocol_validation_rejects_dose_change(self):
        broken = copy.deepcopy(self.protocol)
        broken["runs"][0]["iterations"] = 48
        with self.assertRaises(ValueError):
            validate_preregistration(broken)

    def test_protocol_validation_rejects_missing_candidate(self):
        broken = copy.deepcopy(self.protocol)
        broken["candidates"].pop()
        with self.assertRaises(ValueError):
            validate_preregistration(broken)

    def test_build_evaluation_protocol_resolves_all_hashes(self):
        trained = {
            row["id"]: {
                "local_path": f"unused/{row['id']}.pt",
                "sha256": f"{index + 1:064x}",
            }
            for index, row in enumerate(self.protocol["candidates"])
        }
        resolved = build_evaluation_protocol(self.protocol, trained, root=ROOT)
        self.assertEqual(resolved["protocol"], BUDGET_PROTOCOL)
        self.assertEqual(resolved["baseline"]["id"], "default")
        self.assertEqual(len(resolved["candidates"]), 14)
        self.assertEqual(len(resolved["opponents"]), 6)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps(resolved), encoding="utf-8")
            loaded = load_protocol(path)
        self.assertEqual(loaded["protocol"], BUDGET_PROTOCOL)

    def test_build_evaluation_protocol_rejects_bad_hash(self):
        trained = {
            row["id"]: {"local_path": "x.pt", "sha256": "bad"}
            for row in self.protocol["candidates"]
        }
        with self.assertRaises(ValueError):
            build_evaluation_protocol(self.protocol, trained, root=ROOT)


if __name__ == "__main__":
    unittest.main()
