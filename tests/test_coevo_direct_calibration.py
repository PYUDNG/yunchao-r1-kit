from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from ml.coevo_direct_calibration import (
    PROTOCOL,
    _float_difference,
    _expected_task_rows,
    _task_plan,
    audit_outputs,
    compare_with_prior,
    expected_task_count,
    load_protocol,
    summarize_protocol,
    task_specs,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "r1-coevolution-direct-calibration-v1.json"


def _tiny_protocol() -> dict:
    def entry(name: str) -> dict:
        return {
            "id": name,
            "name": name,
            "path": name + ".pt",
            "sha256": hashlib.sha256(name.encode("utf-8")).hexdigest(),
        }

    return {
        "protocol": PROTOCOL,
        "models": [entry("child"), entry("parent"), *[entry(f"o{i}") for i in range(6)]],
        "pairs": [
            {"pair_id": "g1-s0", "generation": 1, "slot": 0, "candidate": "child", "parent": "parent"}
        ],
        "opponents": [f"o{i}" for i in range(6)],
        "duel": {"players": 2, "events": ["none"], "base_pairs_per_event": 2,
                 "seed_prefix": "unit-direct"},
        "mixed": {"players": [3], "events": ["none"], "base_pairs_per_cell": 2,
                  "seed_prefix": "unit-direct"},
    }


def _synthetic_row(protocol: dict, spec: dict, item: dict, difference: float) -> dict:
    seats = item["seats"]
    players = len(seats)
    candidate = spec["candidate_id"]
    parent = spec["parent_id"]
    candidate_seat = seats.index(candidate)
    parent_seat = seats.index(parent)
    normalized = [0.0] * players
    normalized[candidate_seat] = difference / 2.0
    normalized[parent_seat] = -difference / 2.0
    ranks = [int(round(value * (players - 1))) for value in normalized]
    return {
        "seed": item["seed"],
        "event": item["event"],
        "players": players,
        "target_id": candidate,
        "target_seat": candidate_seat,
        "seat_model_ids": seats,
        "rank_scores": ranks,
        "normalized_rank_scores": normalized,
        "target_normalized_score": normalized[candidate_seat],
        "target_is_first": ranks[candidate_seat] == max(ranks),
        "steps": 1,
        "pair_id": spec["pair_id"],
        "candidate_id": candidate,
        "parent_id": parent,
        "parent_seat": parent_seat,
        "candidate_normalized_score": normalized[candidate_seat],
        "parent_normalized_score": normalized[parent_seat],
        "direct_difference": difference,
        "repeat_index": item["repeat"],
        "orientation": item["orientation"],
    }


def _write_synthetic_tasks(protocol: dict, out_dir: Path) -> None:
    # Chosen orientation-pair means: duel [8, 0], mixed [3, 1].
    differences = {
        ("direct_duel", 0, 0): 10.0,
        ("direct_duel", 0, 1): 6.0,
        ("direct_duel", 1, 0): -2.0,
        ("direct_duel", 1, 1): 2.0,
        ("direct_mixed", 0, 0): 4.0,
        ("direct_mixed", 0, 1): 2.0,
        ("direct_mixed", 1, 0): 1.0,
        ("direct_mixed", 1, 1): 1.0,
    }
    models = {entry["id"]: entry["sha256"] for entry in protocol["models"]}
    for spec in task_specs(protocol):
        rows = []
        used = [spec["candidate_id"], spec["parent_id"]]
        if spec["mode"] == "direct_mixed":
            used += protocol["opponents"]
        for item in _task_plan(protocol, spec):
            key = (spec["mode"], item["repeat"], item["orientation"])
            rows.append(_synthetic_row(protocol, spec, item, differences[key]))
        payload = {
            "protocol": PROTOCOL,
            "task": spec,
            "games": len(rows),
            "elapsed_seconds": 1.0,
            "threads": 1,
            "model_sha256_before": {name: models[name] for name in used},
            "model_sha256_after": {name: models[name] for name in used},
            "rows": rows,
        }
        path = out_dir / "tasks" / f"{spec['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")


class DirectCalibrationTests(unittest.TestCase):
    def test_audit_float_tolerance_is_bounded(self):
        self.assertIsNone(_float_difference({"x": 1.0}, {"x": 1.0 + 1.0e-15}))
        self.assertIsNotNone(_float_difference({"x": 1.0}, {"x": 1.0 + 1.0e-6}))

    def test_preregistered_manifest_has_expected_shape(self):
        protocol = load_protocol(MANIFEST)
        self.assertEqual(expected_task_count(protocol), 90)
        specs = task_specs(protocol)
        self.assertEqual(sum(_expected_task_rows(protocol, spec) for spec in specs), 51_840)

    def test_duel_plan_is_exactly_seat_swapped_with_same_seed(self):
        protocol = load_protocol(MANIFEST)
        spec = next(x for x in task_specs(protocol) if x["mode"] == "direct_duel")
        plan = _task_plan(protocol, spec)
        self.assertEqual(len(plan), 600)
        for first, second in zip(plan[0::2], plan[1::2]):
            self.assertEqual(first["seed"], second["seed"])
            self.assertEqual(first["seats"], [second["seats"][1], second["seats"][0]])
            self.assertEqual(first["seats"][0], spec["candidate_id"])
            self.assertEqual(first["seats"][1], spec["parent_id"])

    def test_mixed_plan_swaps_only_focal_models_and_holds_fillers(self):
        protocol = load_protocol(MANIFEST)
        spec = next(x for x in task_specs(protocol) if x["mode"] == "direct_mixed" and x["players"] == 8)
        plan = _task_plan(protocol, spec)
        self.assertEqual(len(plan), 540)
        for first, second in zip(plan[0::2], plan[1::2]):
            self.assertEqual(first["seed"], second["seed"])
            self.assertEqual(set(first["seats"]), set(second["seats"]))
            self.assertEqual(set(first["seats"]) & set(protocol["opponents"]), set(protocol["opponents"]))
            changed = {index for index, value in enumerate(first["seats"]) if value != second["seats"][index]}
            self.assertEqual(changed, {first["seats"].index(spec["candidate_id"]), first["seats"].index(spec["parent_id"])})

    def test_summary_uses_orientation_pair_mean_and_audit_recomputes(self):
        protocol = _tiny_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            out_dir = Path(temporary)
            _write_synthetic_tasks(protocol, out_dir)
            summary = summarize_protocol(protocol, out_dir)
            pair = summary["pairs"]["child"]
            self.assertEqual(pair["duel"]["base_pairs"], 2)
            self.assertEqual(pair["duel"]["games"], 4)
            self.assertAlmostEqual(pair["duel"]["mean"], 4.0)
            self.assertAlmostEqual(pair["duel"]["sd_paired_difference"], math.sqrt(32.0))
            self.assertAlmostEqual(pair["mixed"]["mean"], 2.0)
            self.assertAlmostEqual(pair["mixed"]["sd_paired_difference"], math.sqrt(2.0))
            self.assertAlmostEqual(pair["duel"]["mean_difference_orientation_0"], 4.0)
            self.assertAlmostEqual(pair["duel"]["mean_difference_orientation_1"], 4.0)
            audit = audit_outputs(protocol, out_dir, summary)
            self.assertTrue(audit["passed"], audit["errors"])
            self.assertEqual(audit["total_games"], 8)
            self.assertTrue(audit["summary_recomputed_equal"])

    def test_audit_rejects_tampered_difference(self):
        protocol = _tiny_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            out_dir = Path(temporary)
            _write_synthetic_tasks(protocol, out_dir)
            summary = summarize_protocol(protocol, out_dir)
            path = next((out_dir / "tasks").glob("duel__*.json"))
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["rows"][0]["direct_difference"] += 1.0
            path.write_text(json.dumps(payload), encoding="utf-8")
            audit = audit_outputs(protocol, out_dir, summary)
            self.assertFalse(audit["passed"])
            self.assertTrue(any("直接差字段不一致" in error for error in audit["errors"]))

    def test_variance_ratio_and_efficiency_classification(self):
        protocol = json.loads(MANIFEST.read_text(encoding="utf-8"))
        direct_pairs = {}
        old_stats: dict[str, dict] = {}
        old_sd = 10.0
        for index, pair in enumerate(protocol["pairs"]):
            child = pair["candidate"]
            sign = 1.0 if index % 2 == 0 else -1.0
            direct_domain = {}
            old_domain = {}
            for domain, ratio in (("duel", 0.25), ("mixed", 0.49)):
                sd_pair = math.sqrt(ratio * old_sd**2 / 2.0)
                direct_domain[domain] = {
                    "mean": sign * (1.0 + 0.1 * index),
                    "sd_paired_difference": sd_pair,
                    "standard_error": sd_pair / math.sqrt(4320),
                    "base_pairs": 4320,
                    "games": 8640,
                    "equivalent_per_game_sd": math.sqrt(2.0) * sd_pair,
                }
                old_mean = sign * (1.0 + 0.1 * index)
                old_se = old_sd / math.sqrt(8640)
                old_domain[domain] = {"overall": {
                    "games": 8640,
                    "mean_paired_gain": old_mean,
                    "ci95_low": old_mean - 1.96 * old_se,
                    "ci95_high": old_mean + 1.96 * old_se,
                }}
            direct_pairs[child] = {"candidate": child, "parent": pair["parent"], **direct_domain}
            old_stats[child] = old_domain
        with tempfile.TemporaryDirectory() as temporary:
            prior = Path(temporary)
            for generation in (1, 2, 3):
                contrasts = []
                for pair in protocol["pairs"]:
                    if pair["generation"] != generation:
                        continue
                    stats = old_stats[pair["candidate"]]
                    contrasts.append({"label": "incumbent_gate", "candidate_id": pair["candidate"],
                                      "duel": stats["duel"], "mixed": stats["mixed"]})
                (prior / f"analysis-g{generation}.json").write_text(
                    json.dumps({"contrasts": contrasts}), encoding="utf-8"
                )
            comparison = compare_with_prior(protocol, {"pairs": direct_pairs}, prior)
        self.assertEqual(comparison["classification"], "efficient_both_domains")
        self.assertAlmostEqual(comparison["domains"]["duel"]["geometric_mean_variance_ratio"], 0.25)
        self.assertAlmostEqual(comparison["domains"]["mixed"]["geometric_mean_variance_ratio"], 0.49)
        self.assertEqual(comparison["domains"]["duel"]["pairs_with_lower_variance"], 6)
        self.assertEqual(comparison["domains"]["duel"]["direction_descriptive"]["sign_agreement"], 6)


if __name__ == "__main__":
    unittest.main()
