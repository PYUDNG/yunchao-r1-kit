"""Tests for the read-only heterogeneous coevolution stress test."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import torch

from ml.coevo_stress import (
    PROTOCOL_KIND,
    _paired_game_rows,
    _row_plan,
    expected_task_count,
    load_protocol,
    play_model_table,
    task_specs,
)
from ml.engine import EngineClient
from ml.model import ModelConfig, PolicyValueNet

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "r1-coevolution-stress-v1.json"


class CoevoStressProtocolTests(unittest.TestCase):
    def test_frozen_protocol_has_expected_roster_and_game_budget(self) -> None:
        protocol = load_protocol(PROTOCOL)
        self.assertEqual(protocol["protocol"], PROTOCOL_KIND)
        self.assertEqual(len(protocol["candidates"]), 4)
        self.assertEqual(len(protocol["opponents"]), 6)
        specs = task_specs(protocol)
        self.assertEqual(len(specs), expected_task_count(protocol))
        self.assertEqual(len(specs), 60)
        self.assertEqual(sum(1 for row in specs if row["mode"] == "duel"), 30)
        self.assertEqual(sum(1 for row in specs if row["mode"] == "mixed"), 30)
        duel = [row for row in specs if row["mode"] == "duel"]
        mixed = [row for row in specs if row["mode"] == "mixed"]
        self.assertEqual(
            sum(
                len(protocol["duel"]["events"])
                * protocol["duel"]["games_per_event"]
                for _ in duel
            )
            + sum(
                len(protocol["mixed"]["events"])
                * protocol["mixed"]["games_per_cell"]
                for _ in mixed
            ),
            43_200,
        )
        self.assertEqual(len({row["id"] for row in specs}), len(specs))
        self.assertEqual(protocol["mixed"]["players"], [3, 4, 5, 6, 7, 8])

    def test_same_seed_plan_for_candidate_and_baseline(self) -> None:
        protocol = load_protocol(PROTOCOL)
        by_target: dict[str, dict[str, dict]] = {}
        for spec in task_specs(protocol):
            key = (
                ("duel", spec["opponent_id"])
                if spec["mode"] == "duel"
                else ("mixed", spec["players"])
            )
            by_target.setdefault(spec["target_id"], {})[key] = spec
        baseline = protocol["baseline"]["id"]
        for candidate in protocol["candidates"]:
            for suffix, target_spec in by_target[candidate["id"]].items():
                baseline_spec = by_target[baseline][suffix]
                target_plan = _row_plan(protocol, target_spec)
                baseline_plan = _row_plan(protocol, baseline_spec)
                self.assertEqual(len(target_plan), len(baseline_plan))
                for target_row, baseline_row in zip(target_plan, baseline_plan):
                    target_seed, target_event, target_repeat, target_seats = target_row
                    baseline_seed, baseline_event, baseline_repeat, baseline_seats = baseline_row
                    self.assertEqual(target_seed, baseline_seed)
                    self.assertEqual(target_event, baseline_event)
                    self.assertEqual(target_repeat, baseline_repeat)
                    self.assertEqual(target_seats.index(target_spec["target_id"]), baseline_seats.index(baseline))
                    canonical_target = [
                        "__target__" if seat == target_spec["target_id"] else seat
                        for seat in target_seats
                    ]
                    canonical_baseline = [
                        "__target__" if seat == baseline else seat
                        for seat in baseline_seats
                    ]
                    self.assertEqual(canonical_target, canonical_baseline)
                    if target_spec["mode"] == "mixed":
                        opponents = [seat for seat in canonical_target if seat != "__target__"]
                        self.assertGreaterEqual(len(set(opponents)), 2)

    def test_mixed_plans_are_deterministic_and_vary_opponents(self) -> None:
        protocol = load_protocol(PROTOCOL)
        spec = next(row for row in task_specs(protocol) if row["mode"] == "mixed" and row["players"] == 8)
        first = _row_plan(protocol, spec)
        second = _row_plan(protocol, copy.deepcopy(spec))
        self.assertEqual(first, second)
        widths = {len(set(seats) - {spec["target_id"]}) for _, _, _, seats in first}
        self.assertGreaterEqual(max(widths), 6)
        self.assertTrue(all(len(set(seats) - {spec["target_id"]}) >= 2 for _, _, _, seats in first))


class CoevoStressGameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(29)
        cls.models = {
            "a": PolicyValueNet(ModelConfig(hidden_dim=8)).eval(),
            "b": PolicyValueNet(ModelConfig(hidden_dim=8)).eval(),
            "c": PolicyValueNet(ModelConfig(hidden_dim=8)).eval(),
        }
        cls.client = EngineClient()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()

    def test_three_different_checkpoints_share_one_table(self) -> None:
        row = play_model_table(
            self.client,
            self.models,
            ["a", "b", "c"],
            target_id="b",
            seed="stress-unit-three-player",
            event="none",
        )
        self.assertEqual(row["players"], 3)
        self.assertEqual(row["target_seat"], 1)
        self.assertEqual(row["seat_model_ids"], ["a", "b", "c"])
        self.assertEqual(len(row["rank_scores"]), 3)
        self.assertAlmostEqual(
            row["target_normalized_score"],
            row["rank_scores"][1] / 2.0,
        )
        self.assertEqual(row["target_normalized_score"], row["normalized_rank_scores"][1])
        self.assertGreater(row["steps"], 0)

    def test_cannot_use_target_twice_or_unknown_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "恰有一个目标"):
            play_model_table(
                self.client,
                self.models,
                ["a", "a", "b"],
                target_id="a",
                seed="stress-bad-target",
                event="none",
            )
        with self.assertRaisesRegex(ValueError, "未加载模型"):
            play_model_table(
                self.client,
                self.models,
                ["a", "missing"],
                target_id="a",
                seed="stress-bad-model",
                event="none",
            )


class CoevoStressPairingTests(unittest.TestCase):
    def _payload(
        self, seat_ids: list[str], score: float, target_id: str = "target"
    ) -> dict:
        return {
            "rows": [
                {
                    "seed": "same-seed",
                    "event": "none",
                    "repeat_index": 0,
                    "players": len(seat_ids),
                    "target_seat": seat_ids.index(target_id),
                    "seat_model_ids": seat_ids,
                    "target_normalized_score": score,
                    "rank_scores": [
                        score * (len(seat_ids) - 1)
                        if index == seat_ids.index(target_id)
                        else 0.0
                        for index in range(len(seat_ids))
                    ],
                }
            ]
        }

    def test_pairs_gain_and_opponent_seats(self) -> None:
        target = self._payload(["opp", "target"], 40.0)
        baseline = self._payload(["opp", "default"], 10.0, target_id="default")
        paired = _paired_game_rows(
            target, baseline, target_id="target", baseline_id="default"
        )
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["paired_gain"], 30.0)
        self.assertEqual(paired[0]["opponent_seat_ids"], ["opp"])
        self.assertEqual(paired[0]["baseline_normalized_score"], 10.0)

    def test_rejects_changed_seat_or_seed(self) -> None:
        target = self._payload(["opp", "target"], 40.0)
        changed_seat = self._payload(["target", "opp"], 40.0)
        with self.assertRaisesRegex(ValueError, "座位"):
            _paired_game_rows(
                target, changed_seat, target_id="target", baseline_id="default"
            )
        changed_seed = copy.deepcopy(target)
        changed_seed["rows"][0]["seed"] = "different"
        with self.assertRaisesRegex(ValueError, "环境种子"):
            _paired_game_rows(
                changed_seed, target, target_id="other", baseline_id="target"
            )


if __name__ == "__main__":
    unittest.main()
