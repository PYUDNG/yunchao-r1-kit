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


class EngineCliTests(unittest.TestCase):
    def test_upstream_timeout_baselines(self) -> None:
        for select_order, expected in (
            ("sequential", [15, 6]),
            ("random", [6, 15]),
        ):
            response = call(
                "simulate",
                {
                    "players": 2,
                    "event": "none",
                    "seed": "test",
                    "initial_hp": 500,
                    "select_order": select_order,
                    "score_mode": "score",
                    "bots": ["timeout", "timeout"],
                },
            )
            self.assertTrue(response["ok"], response.get("error"))
            self.assertTrue(response["view"]["game_over"])
            self.assertEqual(
                [player["game_score"] for player in response["view"]["players"]],
                expected,
            )

    def test_cli_roundtrip_matches_continuous_simulation(self) -> None:
        options = {
            "players": 4,
            "event": "foresee",
            "seed": "cli-roundtrip",
            "initial_hp": 150,
            "select_order": "random",
            "score_mode": "rank",
        }
        bots = ["random", "greedy", "timeout", "random"]
        simulated = call("simulate", {**options, "bots": bots})
        self.assertTrue(simulated["ok"], simulated.get("error"))

        fresh = call("new_game", options)
        self.assertTrue(fresh["ok"], fresh.get("error"))
        state = fresh["state"]
        steps = 0
        view = fresh["view"]
        while not view["game_over"]:
            response = call("auto_step", {"state": state, "bots": bots})
            self.assertTrue(response["ok"], response.get("error"))
            state = response["state"]
            view = response["view"]
            steps += 1
            self.assertLess(steps, 1000)
        self.assertTrue(view["game_over"])
        self.assertEqual(state, simulated["state"])
        self.assertEqual(steps, simulated["steps"])

    def test_selection_order_and_analysis(self) -> None:
        game = call(
            "new_game",
            {
                "players": 2,
                "event": "none",
                "seed": "selection-cli",
                "initial_hp": 500,
                "select_order": "sequential",
            },
        )
        self.assertTrue(game["ok"], game.get("error"))
        state = game["state"]
        view = game["view"]
        for _ in range(7):
            response = call(
                "step",
                {
                    "state": state,
                    "actions": [
                        {"player": player["id"], "position": 0}
                        for player in view["players"]
                        if player["alive"]
                    ],
                },
            )
            self.assertTrue(response["ok"], response.get("error"))
            state = response["state"]
            view = response["view"]
        self.assertEqual(view["round"], 8)
        self.assertEqual(view["phase"], "selection")
        self.assertEqual(view["selection_current"], 0)
        self.assertEqual(view["selection_order"], [0, 1])
        self.assertEqual(len(view["selection_cards"]), 3)
        self.assertEqual(view["selection_all_cards"], view["selection_cards"])
        self.assertEqual(view["selection_records"], [])
        drawn = view["selection_all_cards"]

        analysis = call("analyze", {"state": state, "player": 0, "limit": 100})
        self.assertTrue(analysis["ok"], analysis.get("error"))
        self.assertEqual(len(analysis["candidates"]), 60)
        self.assertTrue(analysis["candidates"][0]["recommended"])
        not_your_turn = call("analyze", {"state": state, "player": 1})
        self.assertFalse(not_your_turn["ok"])

        pick = call(
            "step",
            {"state": state, "actions": [{"player": 0, "card": 3, "position": 0}]},
        )
        self.assertTrue(pick["ok"], pick.get("error"))
        view = pick["view"]
        self.assertEqual(view["selection_current"], 1)
        self.assertEqual(len(view["selection_cards"]), 2)
        self.assertEqual(view["selection_all_cards"], drawn)
        self.assertEqual(
            view["selection_records"],
            [{"player": 0, "card_index": 2, "position": 0}],
        )

        bad_card = call(
            "step",
            {"state": pick["state"], "actions": [{"player": 1, "card": 4, "position": 0}]},
        )
        self.assertFalse(bad_card["ok"])

    def test_score_board_and_valuable_one(self) -> None:
        board = [[3, 1, 2], [4, 1, 6], [8, 1, 7]] + [None] * 16
        result = call("score_board", {"event": "none", "board": board})
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["base_score"], 3)
        self.assertEqual(result["line_count"], 1)
        self.assertEqual(result["valuable_one_bonus"], 0)
        valuable = call("score_board", {"event": "valuable_one", "board": board})
        self.assertTrue(valuable["ok"], valuable.get("error"))
        self.assertEqual(valuable["base_score"], 3)
        self.assertEqual(valuable["valuable_one_bonus"], 12)
        self.assertEqual(valuable["total_score"], 15)

    def test_errors_are_reported(self) -> None:
        bad_players = call("new_game", {"players": 9})
        self.assertFalse(bad_players["ok"])
        game = call("new_game", {"players": 2, "event": "none", "seed": "errors"})
        self.assertTrue(game["ok"])
        bad_action = call(
            "step",
            {
                "state": game["state"],
                "actions": [
                    {"player": 0, "position": 20},
                    {"player": 1, "position": 0},
                ],
            },
        )
        self.assertFalse(bad_action["ok"])
        bad_command = call("not_a_command", {})
        self.assertFalse(bad_command["ok"])

    def test_bot_action_endpoint_is_side_effect_free(self) -> None:
        game = call("new_game", {"players": 2, "event": "none", "seed": "bot-action"})
        self.assertTrue(game["ok"], game.get("error"))
        response = call(
            "bot_action",
            {"state": game["state"], "player": 0, "bot": "greedy"},
        )
        self.assertTrue(response["ok"], response.get("error"))
        action = response["action"]
        self.assertEqual(action["player"], 0)
        self.assertEqual(action["card"], 0)
        self.assertGreaterEqual(action["position"], 0)
        self.assertLessEqual(action["position"], 19)

        other = call(
            "bot_action",
            {"state": game["state"], "player": 1, "bot": "timeout"},
        )
        self.assertTrue(other["ok"], other.get("error"))
        stepped = call(
            "step",
            {"state": game["state"], "actions": [action, other["action"]]},
        )
        self.assertTrue(stepped["ok"], stepped.get("error"))
        self.assertNotEqual(stepped["state"], game["state"])
        viewed = call("view_state", {"state": stepped["state"]})
        self.assertTrue(viewed["ok"], viewed.get("error"))
        self.assertEqual(viewed["state"], stepped["state"])
        self.assertEqual(viewed["view"], stepped["view"])

        bad_player = call(
            "bot_action",
            {"state": game["state"], "player": 9, "bot": "greedy"},
        )
        self.assertFalse(bad_player["ok"])

    def test_serve_protocol(self) -> None:
        process = subprocess.Popen(
            [str(CLI), "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=ROOT,
        )
        assert process.stdin is not None
        assert process.stdout is not None
        try:
            requests = [
                {"command": "new_game", "players": 2, "event": "none", "seed": "serve"},
                {"command": "simulate", "players": 2, "event": "none", "seed": "serve",
                 "bots": ["greedy", "greedy"]},
            ]
            for request in requests:
                process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            process.stdin.write("{not json\n")
            process.stdin.flush()

            first = json.loads(process.stdout.readline())
            second = json.loads(process.stdout.readline())
            malformed = json.loads(process.stdout.readline())
            self.assertTrue(first["ok"], first.get("error"))
            self.assertTrue(second["ok"], second.get("error"))
            self.assertTrue(second["view"]["game_over"])
            self.assertFalse(malformed["ok"])
        finally:
            process.stdin.close()
            process.wait(timeout=30)
            process.stdout.close()
            process.stderr.close()


if __name__ == "__main__":
    unittest.main()
