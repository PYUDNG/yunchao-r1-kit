from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / ("cloudcomb_cli.exe" if os.name == "nt" else "cloudcomb_cli")


def call(command: str, payload: dict) -> dict:
    completed = subprocess.run(
        [str(CLI), command],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
        timeout=120,
    )
    if completed.returncode != 0:
        raise AssertionError(f"engine exited {completed.returncode}: {completed.stderr}")
    return json.loads(completed.stdout)


class M4VisibleApiTests(unittest.TestCase):
    def test_manual_round_and_battle_settlement(self) -> None:
        started = call(
            "visible_new",
            {
                "players": 2,
                "event": "none",
                "initial_hp": 150,
                "select_order": "sequential",
            },
        )
        self.assertTrue(started["ok"], started.get("error"))
        state = started["state"]
        for command, payload in (
            ("visible_set_initial_card", {"player": 0, "card": [3, 1, 2]}),
            ("visible_set_initial_card", {"player": 1, "card": [4, 5, 6]}),
            ("visible_record_action", {"player": 0, "position": 1}),
            ("visible_record_action", {"player": 1, "position": 0}),
            ("visible_set_shared_card", {"card": [3, 1, 2]}),
            ("visible_record_action", {"player": 0, "position": 2}),
            ("visible_record_action", {"player": 1, "position": 0}),
            ("visible_set_shared_card", {"card": [3, 1, 2]}),
            ("visible_record_action", {"player": 0, "position": 3}),
            ("visible_record_action", {"player": 1, "position": 0}),
        ):
            response = call(command, {"state": state, **payload})
            self.assertTrue(response["ok"], f"{command}: {response.get('error')}")
            state = response["state"]
        view = response["view"]
        self.assertTrue(view["awaiting_battle"])
        preview = call(
            "visible_preview_battle",
            {"state": state, "pairings": [{"a": 0, "b": 1}]},
        )
        self.assertTrue(preview["preview"]["valid"])
        self.assertEqual(preview["preview"]["damage_by_player"], [0, 1])
        settled = call(
            "visible_settle_battle",
            {
                "state": state,
                "mode": "pairings",
                "pairings": [{"a": 0, "b": 1}],
            },
        )
        self.assertTrue(settled["ok"], settled.get("error"))
        self.assertEqual(settled["view"]["round"], 4)
        self.assertEqual(settled["view"]["players"][1]["hp"], 149)
        self.assertEqual(settled["view"]["fought_rounds"], 1)

    def test_partial_selection_cards_and_order(self) -> None:
        imported = call(
            "visible_import",
            {
                "players": 3,
                "event": "none",
                "initial_hp": 150,
                "select_order": "sequential",
                "round": 8,
                "phase": "selection",
                "players_data": [
                    {"hp": 100, "alive": True, "board": [None] * 19},
                    {"hp": 120, "alive": True, "board": [None] * 19},
                    {"hp": 80, "alive": True, "board": [None] * 19},
                ],
            },
        )
        self.assertTrue(imported["ok"], imported.get("error"))
        self.assertEqual(imported["view"]["selection_order"], [2, 0, 1])
        state = imported["state"]
        response = call(
            "visible_set_selection_cards",
            {"state": state, "cards": [[3, 1, 2]]},
        )
        self.assertTrue(response["ok"], response.get("error"))
        state = response["state"]
        advice = call("visible_analyze", {"state": state, "player": 2})
        self.assertFalse(advice["ready"])
        self.assertIn("还差", advice["reason"])
        response = call(
            "visible_set_selection_cards",
            {
                "state": state,
                "cards": [[3, 1, 2], [3, 1, 2], [4, 5, 6], [3, 5, 2]],
            },
        )
        state = response["state"]
        advice = call("visible_analyze", {"state": state, "player": 2})
        self.assertTrue(advice["ready"], advice.get("reason"))
        self.assertEqual(len(advice["candidates"]), 80)
        self.assertIn("card_index", advice["candidates"][0])

    def test_broadcast_settlement_damage_and_mismatch(self) -> None:
        imported = call(
            "visible_import",
            {
                "players": 2,
                "event": "none",
                "initial_hp": 150,
                "round": 3,
                "players_data": [
                    {
                        "hp": 150,
                        "alive": True,
                        "board": [[3, 1, 2], [3, 1, 2], [3, 1, 2]]
                        + [None] * 16,
                    },
                    {"hp": 150, "alive": True, "board": [None] * 19},
                ],
            },
        )
        self.assertTrue(imported["ok"], imported.get("error"))
        state = imported["state"]
        # Import is a round-start snapshot; record both actions with discard.
        response = call(
            "visible_set_shared_card",
            {"state": state, "card": [4, 5, 6]},
        )
        state = response["state"]
        response = call(
            "visible_record_action",
            {"state": state, "player": 0, "position": 0},
        )
        state = response["state"]
        response = call(
            "visible_record_action",
            {"state": state, "player": 1, "position": 0},
        )
        state = response["state"]
        self.assertTrue(response["view"]["awaiting_battle"])
        preview = call(
            "visible_preview_battle",
            {
                "state": state,
                "pairings": [{"a": 0, "b": 1}],
                "observed_damage": {"0": 0, "1": 5},
            },
        )
        self.assertTrue(preview["preview"]["valid"])
        self.assertEqual(preview["preview"]["damage_by_player"][1], 1)
        self.assertEqual(
            preview["mismatches"],
            [{"expected": 1, "observed": 5, "player": 1}],
        )
        settled = call(
            "visible_settle_battle",
            {"state": state, "mode": "damage", "damage": {"1": 5}},
        )
        self.assertTrue(settled["ok"], settled.get("error"))
        self.assertEqual(settled["view"]["players"][1]["hp"], 145)


if __name__ == "__main__":
    unittest.main()
