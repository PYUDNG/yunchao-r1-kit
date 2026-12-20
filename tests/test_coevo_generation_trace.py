from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from ml.coevo_generation_trace import (
    TRACE_PROTOCOL,
    _mean_across_arrays,
    _metric_summary,
    _subtract,
    analyze_protocol,
    summarize_training_logs,
)
from scripts.r1_coevo_train import _normalize_snapshot_iterations


def _protocol() -> dict:
    times = [8, 16, 24, 32, 40, 48]
    runs = []
    for slot in (0, 1):
        for replicate in ("a", "b"):
            run_id = f"trace-s{slot}-{replicate}"
            runs.append(
                {
                    "id": run_id,
                    "parent": "P0" if slot == 0 else "P1",
                    "parent_group": f"slot-{slot}",
                    "seed": 20262800 + len(runs),
                    "snapshots": [
                        {"iteration": iteration, "candidate": f"{run_id}-t{iteration:02d}"}
                        for iteration in times
                    ],
                }
            )
    return {
        "protocol": TRACE_PROTOCOL,
        "trace": {
            "timepoints": times,
            "cutoff": 24,
            "early_times": [8, 16],
            "late_times": [32, 40, 48],
            "runs": runs,
        },
    }


class GenerationTraceTests(unittest.TestCase):
    def test_training_log_summary_uses_manifest_run_id(self):
        rows = [
            {
                "local_iteration": iteration,
                "rollout": {"games": 48, "samples": 100, "mean_return": 0.5},
                "update": {"approx_kl": 0.005, "clip_fraction": 0.03, "entropy": 0.3},
                "elapsed_seconds": 1.0,
            }
            for iteration in range(1, 49)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            log_dir = Path(temporary)
            (log_dir / "x.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            summary = summarize_training_logs(log_dir, [{"id": "x"}], 48)
        self.assertEqual(summary["runs"]["x"]["games"], 2304)
        self.assertEqual(summary["runs"]["x"]["rows"], 48)
        self.assertAlmostEqual(summary["runs"]["x"]["phases"]["1-8"]["approx_kl_mean"], 0.005)

    def test_snapshot_iteration_normalization_is_bounded(self):
        self.assertEqual(_normalize_snapshot_iterations([24, 8, 8, 16], 48), [8, 16, 24])
        with self.assertRaises(ValueError):
            _normalize_snapshot_iterations([0], 48)
        with self.assertRaises(ValueError):
            _normalize_snapshot_iterations([49], 48)

    def test_array_arithmetic_keeps_row_pairing(self):
        early = _mean_across_arrays([[1.0, 3.0], [5.0, 7.0]])
        self.assertEqual(early, [3.0, 5.0])
        self.assertEqual(_subtract([3.0, 5.0], [1.0, 0.0]), [2.0, 5.0])
        with self.assertRaises(ValueError):
            _subtract([1.0], [1.0, 2.0])

    def test_metric_read_requires_direction_ci_and_three_runs(self):
        positive = _metric_summary([1.0] * 40, positive=4, negative=0)
        self.assertEqual(positive["four_run_label"], "positive")
        weak = _metric_summary([1.0, -1.0] * 20, positive=4, negative=0)
        self.assertEqual(weak["four_run_label"], "unstable_or_flat")
        negative = _metric_summary([-2.0] * 40, positive=0, negative=4)
        self.assertEqual(negative["four_run_label"], "negative")

    def test_analyze_protocol_computes_cutoff_changes_and_pooled_curve(self):
        protocol = _protocol()
        values = {8: 1.0, 16: 1.0, 24: 2.0, 32: 3.0, 40: 3.0, 48: 3.0}
        ids = {
            row["candidate"]: iteration
            for run in protocol["trace"]["runs"]
            for row in run["snapshots"]
            for iteration in [int(row["iteration"])]
        }

        def fake_delta_rows(_protocol, _out_dir, candidate, _parent):
            value = values[ids[candidate]]
            return {"duel": [value] * 3, "mixed": [value + 1.0] * 2,
                    "pooled": [value] * 3 + [value + 1.0] * 2}

        with patch("ml.coevo_generation_trace._delta_rows", side_effect=fake_delta_rows):
            from pathlib import Path

            result = analyze_protocol(protocol, Path("."))
        pooled = result["across_runs"]["pooled"]
        self.assertAlmostEqual(pooled["early_gain_to_cutoff"]["mean"], 1.0)
        self.assertAlmostEqual(pooled["post_cutoff_change"]["mean"], 1.0)
        self.assertAlmostEqual(pooled["end_vs_parent"]["mean"], 3.4)
        self.assertEqual(pooled["post_cutoff_change"]["positive_runs"], 4)
        self.assertEqual(pooled["post_cutoff_change"]["n"], 20)
        self.assertEqual(result["across_runs"]["duel"]["mean_curve"]["48"], 3.0)
        self.assertEqual(result["across_runs"]["mixed"]["mean_curve"]["48"], 4.0)
        self.assertFalse(result["promotion_or_default_change"])


if __name__ == "__main__":
    unittest.main()
