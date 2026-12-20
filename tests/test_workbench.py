from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from workbench.server import create_server


class WorkbenchHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server("127.0.0.1", 0, quiet=True)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, method: str, path: str, payload: dict | None = None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
                content_type = response.headers.get("Content-Type", "")
                if "application/json" in content_type:
                    return response.status, json.loads(body.decode("utf-8"))
                return response.status, body.decode("utf-8")
        except urllib.error.HTTPError as error:
            body = error.read()
            content_type = error.headers.get("Content-Type", "")
            if "application/json" in content_type:
                return error.code, json.loads(body.decode("utf-8"))
            return error.code, body.decode("utf-8")

    def get_raw(self, path: str):
        with urllib.request.urlopen(self.base + path, timeout=30) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()

    def test_health_and_static_page(self) -> None:
        status, health = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        self.assertTrue(health["engine_built"])
        self.assertEqual(health["stage"], "M3")
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("云巢AI 工作台", html)
        self.assertIn("currentStage", html)
        self.assertIn("sandboxBoard", html)
        self.assertIn("themeToggle", html)
        self.assertIn("gameMode", html)
        self.assertIn("humanSeat", html)
        self.assertIn("humanPanel", html)
        self.assertIn("humanDiscardBtn", html)
        self.assertIn("autoButtons", html)
        self.assertIn("analyzerMode", html)
        self.assertIn("searchBudget", html)
        self.assertIn("replaySlider", html)
        self.assertIn("replayPrev", html)
        self.assertIn("M3", html)
        self.assertIn("prefers-color-scheme", html)
        self.assertIn("color-scheme", html)
        status, script = self.request("GET", "/app.js")
        self.assertEqual(status, 200)
        self.assertIn("startNewGame", script)
        self.assertIn("toggleTheme", script)
        self.assertIn("renderHumanPanel", script)
        self.assertIn("/api/human_step", script)
        self.assertIn("/api/model_step", script)
        self.assertIn("/api/analyze", script)
        self.assertIn("runAnalysis", script)
        self.assertIn("goToHistory", script)
        self.assertIn("searchBudget", script)
        status, style = self.request("GET", "/style.css")
        self.assertEqual(status, 200)
        self.assertIn("--surface", style)
        self.assertIn(".analysis-summary", style)
        self.assertIn(".replay-slider", style)
        self.assertIn(':root[data-theme="dark"]', style)
        self.assertNotIn("gradient", style)
        self.assertNotIn("box-shadow", style)
        status, script = self.request("GET", "/app.js")
        self.assertIn("SKIN_LAYOUT", script)
        self.assertIn("wallImage", script)
        self.assertIn("board-interactive", style)

    def test_default_skin_assets_are_served(self) -> None:
        assets = [
            "skin/card.png",
            "skin/1.png",
            "skin/9.png",
            "skin/Xl.png",
            "skin/Xv.png",
            "skin/Xr.png",
            "skin/num_1.png",
            "skin/num_19.png",
            "skin/wall_000.png",
            "skin/wall_100.png",
            "skin/wall_110.png",
            "skin/wall_half.png",
            "skin/LICENSE.lgtbot.txt",
        ]
        for asset in assets:
            status, content_type, body = self.get_raw("/" + asset)
            self.assertEqual(status, 200, asset)
            self.assertGreater(len(body), 0, asset)
            if asset.endswith(".png"):
                self.assertIn("image/", content_type)

    def test_game_flow_endpoints(self) -> None:
        status, game = self.request(
            "POST",
            "/api/new",
            {
                "players": 2,
                "event": "none",
                "seed": "web-test",
                "initial_hp": 50,
                "select_order": "sequential",
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(game["ok"])
        self.assertEqual(game["view"]["round"], 1)
        self.assertEqual(len(game["view"]["players"]), 2)
        self.assertEqual(len(game["view"]["players"][0]["board"]), 19)
        self.assertEqual(len(game["view"]["initial_cards"]), 2)
        self.assertIsInstance(game["state"], str)
        self.assertTrue(game["log"])

        status, auto = self.request(
            "POST",
            "/api/auto",
            {"state": game["state"], "bots": ["greedy", "greedy"]},
        )
        self.assertEqual(status, 200)
        self.assertTrue(auto["ok"])
        self.assertNotEqual(auto["state"], game["state"])

        status, analysis = self.request(
            "POST",
            "/api/analyze",
            {"state": auto["state"], "player": 0, "limit": 5, "analyzer": "heuristic"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(analysis["ok"])
        self.assertEqual(len(analysis["candidates"]), 5)
        self.assertTrue(analysis["candidates"][0]["recommended"])
        self.assertIn("M0", analysis["note"])

        status, ended = self.request(
            "POST",
            "/api/auto_to_end",
            {"state": auto["state"], "bots": ["greedy", "greedy"], "max_steps": 5000},
        )
        self.assertEqual(status, 200)
        self.assertTrue(ended["ok"])
        self.assertTrue(ended["view"]["game_over"])
        self.assertGreaterEqual(ended["steps"], 1)

    def test_selection_and_score_endpoints(self) -> None:
        status, game = self.request(
            "POST",
            "/api/new",
            {
                "players": 2,
                "event": "none",
                "seed": "web-selection",
                "initial_hp": 500,
                "select_order": "sequential",
            },
        )
        self.assertEqual(status, 200)
        state = game["state"]
        view = game["view"]
        for _ in range(7):
            actions = [{"player": player["id"], "position": 0} for player in view["players"] if player["alive"]]
            status, response = self.request("POST", "/api/step", {"state": state, "actions": actions})
            self.assertEqual(status, 200)
            self.assertTrue(response["ok"])
            state = response["state"]
            view = response["view"]
        self.assertEqual(view["phase"], "selection")
        self.assertEqual(view["selection_current"], 0)
        status, score = self.request(
            "POST",
            "/api/score",
            {
                "event": "valuable_one",
                "board": [[3, 1, 2], [4, 1, 6], [8, 1, 7]] + [None] * 16,
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(score["ok"])
        self.assertEqual(score["total_score"], 15)

    def test_invalid_requests_return_json_errors(self) -> None:
        status, response = self.request("POST", "/api/new", {"players": 9})
        self.assertEqual(status, 400)
        self.assertFalse(response["ok"])
        status, response = self.request("POST", "/api/auto", {"state": 123, "bots": ["random"]})
        self.assertEqual(status, 400)
        self.assertFalse(response["ok"])
        status, response = self.request("POST", "/api/not-found", {})
        self.assertEqual(status, 404)
        self.assertFalse(response["ok"])
        status, response = self.request("POST", "/api/score", {"event": "none", "board": []})
        self.assertEqual(status, 400)
        self.assertFalse(response["ok"])


if __name__ == "__main__":
    unittest.main()
