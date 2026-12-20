from __future__ import annotations

import unittest

from ml.engine import EngineClient
from ml.features import actors_for
from scripts.m1_latency import build_scenarios, percentile


class M1LatencyHelperTests(unittest.TestCase):
    def test_percentile_is_nearest_rank(self) -> None:
        values = [4.0, 1.0, 3.0, 2.0]
        self.assertEqual(percentile(values, 0.5), 2.0)
        self.assertEqual(percentile(values, 0.95), 4.0)
        self.assertEqual(percentile(values, 0.0), 1.0)
        with self.assertRaises(ValueError):
            percentile([], 0.5)

    def test_scenarios_cover_normal_and_selection_phases(self) -> None:
        client = EngineClient()
        try:
            scenarios = build_scenarios(client, (2, 8))
        finally:
            client.close()
        coverage = {(item["players"], item["phase"]) for item in scenarios}
        self.assertEqual(
            coverage,
            {(2, "normal"), (2, "selection"), (8, "normal"), (8, "selection")},
        )
        for item in scenarios:
            self.assertEqual(item["view"]["phase"], item["phase"])
            self.assertIn(item["player"], actors_for(item["view"]))
            self.assertGreater(item["candidate_count"], 0)


if __name__ == "__main__":
    unittest.main()
