from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from workbench.server import create_server

try:
    import torch

    from ml.model import ModelConfig, PolicyValueNet, save_checkpoint
    from ml.games import ALL_EVENTS
    from ml.features import FEATURE_VERSION

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要项目虚拟环境中的 PyTorch")
class WorkbenchModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.model_path = Path(cls.temp.name) / "tiny.pt"
        torch.manual_seed(3)
        model = PolicyValueNet(ModelConfig(hidden_dim=16))
        save_checkpoint(
            cls.model_path,
            model,
            metadata={
                "name": "unit-model",
                "iteration": 1,
                "events": list(ALL_EVENTS),
            },
        )
        cls.server = create_server("127.0.0.1", 0, quiet=True, model_path=cls.model_path)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.temp.cleanup()

    def request(self, method: str, path: str, payload: dict | None = None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_model_health_and_analysis(self) -> None:
        status, health = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["model_available"])
        self.assertEqual(health["stage"], "M3")
        self.assertEqual(health["model_name"], "unit-model")
        self.assertEqual(health["model_iteration"], 1)
        self.assertEqual(health["feature_version"], FEATURE_VERSION)
        self.assertEqual(health["model_events"], list(ALL_EVENTS))
        self.assertTrue(health["search_capable"])
        self.assertEqual(
            health["search_budgets_ms"],
            [1000, 3000, 5000, 30000],
        )
        self.assertEqual(health["search_sample_caps"]["1000"], 8)
        game = self.request(
            "POST",
            "/api/new",
            {
                "players": 2,
                "event": "none",
                "seed": "model-analysis",
                "initial_hp": 150,
                "select_order": "random",
            },
        )[1]
        self.assertTrue(game["ok"])

        status, analysis = self.request(
            "POST",
            "/api/analyze",
            {"state": game["state"], "player": 0, "limit": 5, "analyzer": "auto"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(analysis["analyzer"], "model")
        self.assertEqual(len(analysis["candidates"]), 5)
        self.assertTrue(analysis["candidates"][0]["recommended"])
        self.assertIn("预计终局名次分", analysis["note"])
        probabilities = [
            candidate["model_probability"] for candidate in analysis["candidates"]
        ]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))

        status, heuristic = self.request(
            "POST",
            "/api/analyze",
            {"state": game["state"], "player": 0, "limit": 5, "analyzer": "heuristic"},
        )
        self.assertEqual(status, 200)
        self.assertIn("M0", heuristic["note"])

    def test_search_analysis_endpoint(self) -> None:
        status, game = self.request(
            "POST",
            "/api/new",
            {
                "players": 2,
                "event": "none",
                "seed": "model-search",
                "initial_hp": 150,
                "select_order": "random",
            },
        )
        self.assertEqual(status, 200)
        status, search = self.request(
            "POST",
            "/api/analyze",
            {
                "state": game["state"],
                "player": 0,
                "limit": 4,
                "analyzer": "search",
                "budget_ms": 1000,
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(search["ok"])
        self.assertIn(search["analyzer"], {"model", "search"})
        self.assertIn("search", search)
        self.assertEqual(search["search"]["budget_ms"], 1000)
        self.assertIn("fallback", search["search"])
        self.assertLessEqual(len(search["candidates"]), 4)
        self.assertTrue(any(item["recommended"] for item in search["candidates"]))
        self.assertIn("search_samples", search["candidates"][0])

        status, invalid = self.request(
            "POST",
            "/api/analyze",
            {
                "state": game["state"],
                "player": 0,
                "analyzer": "search",
                "budget_ms": 1234,
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("budget_ms", invalid["error"])

    def test_model_selfplay_endpoints(self) -> None:
        status, game = self.request(
            "POST",
            "/api/new",
            {
                "players": 2,
                "event": "none",
                "seed": "model-selfplay",
                "initial_hp": 50,
                "select_order": "random",
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(game["ok"])

        status, stepped = self.request(
            "POST",
            "/api/model_step",
            {"state": game["state"]},
        )
        self.assertEqual(status, 200)
        self.assertTrue(stepped["ok"])
        self.assertNotEqual(stepped["state"], game["state"])
        self.assertEqual(stepped["steps"], 1)

        status, ended = self.request(
            "POST",
            "/api/model_auto_to_end",
            {"state": stepped["state"], "max_steps": 5000},
        )
        self.assertEqual(status, 200)
        self.assertTrue(ended["view"]["game_over"])
        self.assertGreaterEqual(ended["steps"], 1)

    def test_model_selfplay_with_events(self) -> None:
        for event in ("big_coming", "valuable_one", "april_fool"):
            status, game = self.request(
                "POST",
                "/api/new",
                {
                    "players": 2,
                    "event": event,
                    "seed": f"model-event-{event}",
                    "initial_hp": 50,
                    "select_order": "random",
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(game["view"]["event"]["key"], event)
            status, stepped = self.request(
                "POST",
                "/api/model_step",
                {"state": game["state"]},
            )
            self.assertEqual(status, 200)
            self.assertTrue(stepped["ok"])
            self.assertNotEqual(stepped["state"], game["state"])

    def test_human_mode_endpoints(self) -> None:
        status, game = self.request(
            "POST",
            "/api/new",
            {
                "players": 2,
                "event": "none",
                "seed": "human-play",
                "initial_hp": 500,
                "select_order": "sequential",
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(game["ok"])

        status, sync = self.request(
            "POST",
            "/api/human_step",
            {"state": game["state"], "human_player": 0},
        )
        self.assertEqual(status, 200)
        self.assertTrue(sync["waiting_human"])
        self.assertTrue(sync["human_alive"])
        self.assertEqual(sync["view"]["phase"], "initial")
        self.assertGreater(len(sync["options"]), 0)

        status, after = self.request(
            "POST",
            "/api/human_step",
            {
                "state": sync["state"],
                "human_player": 0,
                "action": {"card_id": 0, "position": 0},
            },
        )
        self.assertEqual(status, 200)
        self.assertNotEqual(after["state"], sync["state"])
        self.assertTrue(after["waiting_human"])
        self.assertGreaterEqual(after["view"]["round"], 2)
        self.assertGreater(len(after["options"]), 0)

    def test_human_selection_auto_advances_to_human_turn(self) -> None:
        status, game = self.request(
            "POST",
            "/api/new",
            {
                "players": 2,
                "event": "none",
                "seed": "human-selection",
                "initial_hp": 500,
                "select_order": "sequential",
            },
        )
        self.assertEqual(status, 200)
        state = game["state"]
        view = game["view"]
        for _ in range(7):
            actions = [
                {"player": player["id"], "position": 0}
                for player in view["players"]
                if player["alive"]
            ]
            status, response = self.request(
                "POST",
                "/api/step",
                {"state": state, "actions": actions},
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["ok"])
            state = response["state"]
            view = response["view"]
        self.assertEqual(view["phase"], "selection")
        self.assertEqual(view["selection_current"], 0)

        status, sync = self.request(
            "POST",
            "/api/human_step",
            {"state": state, "human_player": 1},
        )
        self.assertEqual(status, 200)
        self.assertEqual(sync["view"]["phase"], "selection")
        self.assertEqual(sync["view"]["selection_current"], 1)
        self.assertTrue(sync["waiting_human"])
        self.assertEqual(
            len(sync["options"]),
            len(sync["view"]["selection_cards"]) * 20,
        )

        status, after = self.request(
            "POST",
            "/api/human_step",
            {
                "state": sync["state"],
                "human_player": 1,
                "action": {"card_id": 1, "position": 0},
            },
        )
        self.assertEqual(status, 200)
        self.assertNotEqual(after["state"], sync["state"])
        self.assertTrue(after["waiting_human"])
        self.assertGreaterEqual(after["view"]["round"], 9)

    def test_missing_model_is_reported(self) -> None:
        missing = Path(self.temp.name) / "missing.pt"
        server = create_server("127.0.0.1", 0, quiet=True, model_path=missing)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            with urllib.request.urlopen(url + "/api/health", timeout=30) as response:
                health = json.loads(response.read().decode("utf-8"))
            self.assertFalse(health["model_available"])
            game_payload = json.dumps(
                {"players": 2, "event": "none", "seed": "missing-model"}
            ).encode("utf-8")
            request = urllib.request.Request(
                url + "/api/new",
                data=game_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                game = json.loads(response.read().decode("utf-8"))
            analysis_payload = json.dumps(
                {
                    "state": game["state"],
                    "player": 0,
                    "analyzer": "model",
                }
            ).encode("utf-8")
            request = urllib.request.Request(
                url + "/api/analyze",
                data=analysis_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=30)
            self.assertEqual(error.exception.code, 500)
            error.exception.close()

            search_payload = json.dumps(
                {
                    "state": game["state"],
                    "player": 0,
                    "analyzer": "search",
                    "budget_ms": 1000,
                }
            ).encode("utf-8")
            request = urllib.request.Request(
                url + "/api/analyze",
                data=search_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=30)
            self.assertEqual(error.exception.code, 500)
            error_body = json.loads(error.exception.read().decode("utf-8"))
            self.assertIn("模型", error_body["error"])
            error.exception.close()

            interactive_payload = json.dumps(
                {"state": game["state"], "human_player": 0}
            ).encode("utf-8")
            request = urllib.request.Request(
                url + "/api/human_step",
                data=interactive_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=30)
            self.assertEqual(error.exception.code, 500)
            error_body = json.loads(error.exception.read().decode("utf-8"))
            self.assertIn("模型", error_body["error"])
            error.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
