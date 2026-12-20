"""Tests for the pre-registered P2-A matched coevolution experiment plan."""

from __future__ import annotations

import copy
import hashlib
import unittest
from pathlib import Path

from ml.coevo_p2a import (
    PROTOCOL_KIND,
    check_confirm_is_disjoint,
    command_for_run,
    final_candidates,
    load_protocol,
    paired_blocks,
    plan_runs,
    seed_for,
    stage_groups,
    training_games,
    validate_plan,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "r1-coevolution-p2a.json"


class CevoP2APlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = load_protocol(PROTOCOL)
        cls.runs = plan_runs(cls.protocol)
        cls.by_id = {row["id"]: row for row in cls.runs}

    def test_protocol_is_complete_and_matches_frozen_files(self) -> None:
        self.assertEqual(self.protocol["protocol"], PROTOCOL_KIND)
        for entry in [
            *self.protocol["founders"],
            *self.protocol["confirmation"]["opponents"],
        ]:
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), entry["id"])
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"], entry["id"]
            )
        check_confirm_is_disjoint(self.protocol)

    def test_plan_has_40_unique_runs_and_matched_game_budget(self) -> None:
        self.assertEqual(len(self.runs), 40)
        self.assertEqual(len({row["id"] for row in self.runs}), 40)
        self.assertEqual(len({row["name"] for row in self.runs}), 40)
        self.assertEqual(len({row["seed"] for row in self.runs}), 24)
        games = training_games(self.protocol, self.runs)
        self.assertEqual(games["runs"], 40)
        self.assertEqual(games["per_run"], 1_152)
        self.assertEqual(games["per_terminal_lineage"], 3_456)
        self.assertEqual(games["shared"], 9_216)
        self.assertEqual(games["treatment_specific"], 18_432)
        self.assertEqual(games["static_specific"], 18_432)
        self.assertEqual(games["total"], 46_080)
        self.assertEqual(len(stage_groups(self.runs)), 10)
        self.assertTrue(all(len(group) == 4 for group in stage_groups(self.runs)))
        validate_plan(self.protocol, self.runs)

    def test_seed_ranges_are_disjoint_from_p1a(self) -> None:
        seeds = [row["seed"] for row in self.runs]
        self.assertEqual(min(seeds), 20_262_001)
        self.assertEqual(max(seeds), 20_262_133)
        self.assertTrue(all(seed > 20_261_323 for seed in seeds))
        self.assertEqual(seed_for(self.protocol, 0, 0, 1), 20_262_001)
        self.assertEqual(seed_for(self.protocol, 1, 3, 3), 20_262_133)
        with self.assertRaises(ValueError):
            seed_for(self.protocol, 2, 0, 1)

    def test_shared_g1_then_only_treatment_peers_refresh(self) -> None:
        for replicate in (0, 1):
            for lineage in range(4):
                shared = self.by_id[f"shared-r{replicate}-g1-L{lineage}"]
                treatment2 = self.by_id[f"treatment-r{replicate}-g2-L{lineage}"]
                static2 = self.by_id[f"static-r{replicate}-g2-L{lineage}"]
                treatment3 = self.by_id[f"treatment-r{replicate}-g3-L{lineage}"]
                static3 = self.by_id[f"static-r{replicate}-g3-L{lineage}"]
                self.assertEqual(treatment2["seed"], static2["seed"])
                self.assertEqual(treatment3["seed"], static3["seed"])
                self.assertEqual(treatment2["parent_ref"], f"run:{shared['id']}")
                self.assertEqual(static2["parent_ref"], f"run:{shared['id']}")
                self.assertEqual(treatment3["opponent_refs"], [
                    f"run:treatment-r{replicate}-g2-L{other}"
                    for other in range(4)
                    if other != lineage
                ])
                self.assertEqual(static2["opponent_refs"], static3["opponent_refs"])
                self.assertTrue(
                    all(ref.startswith("founder:") for ref in static3["opponent_refs"])
                )
                self.assertEqual(static3["parent_ref"], f"run:{static2['id']}")

    def test_commands_match_parents_opponents_and_budget(self) -> None:
        run = self.by_id["treatment-r0-g3-L2"]
        command = command_for_run(
            self.protocol,
            self.runs,
            run,
            repo=Path("/root/autodl-tmp/coevo-p2a/repo"),
            run_root=Path("/root/autodl-tmp/coevo-p2a"),
        )
        self.assertEqual(command[0], "/root/miniconda3/bin/python")
        self.assertEqual(command[1], "scripts/r1_coevo_train.py")
        self.assertEqual(command[command.index("--workers") + 1], "8")
        self.assertEqual(command[command.index("--threads") + 1], "2")
        self.assertEqual(command[command.index("--iterations") + 1], "24")
        self.assertEqual(command[command.index("--games-per-iteration") + 1], "48")
        self.assertEqual(command[command.index("--seed") + 1], str(run["seed"]))
        self.assertEqual(command[command.index("--name") + 1], run["name"])
        self.assertEqual(
            command[command.index("--opponents") + 1 : command.index("--output-dir")],
            [
                "/root/autodl-tmp/coevo-p2a/runs/treatment/r0/g2/L0/latest.pt",
                "/root/autodl-tmp/coevo-p2a/runs/treatment/r0/g2/L1/latest.pt",
                "/root/autodl-tmp/coevo-p2a/runs/treatment/r0/g2/L3/latest.pt",
            ],
        )
        self.assertEqual(
            command[command.index("--parent") + 1],
            "/root/autodl-tmp/coevo-p2a/runs/treatment/r0/g2/L2/latest.pt",
        )

    def test_corrupted_control_relationship_is_rejected(self) -> None:
        bad = copy.deepcopy(self.runs)
        run = next(row for row in bad if row["id"] == "static-r1-g3-L1")
        run["opponent_refs"][0] = "run:treatment-r1-g2-L0"
        with self.assertRaisesRegex(ValueError, "静态对照对手"):
            validate_plan(self.protocol, bad)

    def test_final_candidates_cover_every_block_without_selection(self) -> None:
        candidates = final_candidates(self.protocol)
        blocks = paired_blocks(self.protocol)
        self.assertEqual(len(candidates), 16)
        self.assertEqual(len(blocks), 8)
        self.assertEqual(len({row["id"] for row in candidates}), 16)
        for role in ("treatment", "static"):
            self.assertEqual(sum(row["role"] == role for row in candidates), 8)
        for block in blocks:
            ids = {row["run_id"] for row in candidates}
            self.assertIn(block["treatment"], ids)
            self.assertIn(block["static"], ids)
        self.assertEqual(candidates[0]["id"], "T-r0-L0")
        self.assertEqual(candidates[1]["id"], "S-r0-L0")


if __name__ == "__main__":
    unittest.main()
