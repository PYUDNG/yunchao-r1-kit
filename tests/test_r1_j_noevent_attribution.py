from __future__ import annotations

import copy
import math
import unittest
from pathlib import Path

import numpy as np

from scripts.r1_j_noevent_attribution import (
    DEFAULT_EXPERIMENTS_ROOT,
    EVENTS,
    TRAINING_SEEDS,
    STAGES,
    _adr_style_full_stage_bootstrap,
    audit_per_game_record,
    arrays_for,
    bootstrap_linear_combination,
    build_none_section,
    build_none_vs_events,
    build_stage_change,
    build_tail_diagnostics,
    exact_binomial_two_sided,
    load_and_audit_inputs,
    summarize_records,
)


def make_record(
    players: int,
    place: int,
    *,
    event: str = "none",
    training_seed: str = "s1",
    stage: str = "confirm",
    game_index: int = 0,
    tie_extra: int = 0,
) -> dict:
    """A valid no-tie (or tie_extra=T-1) per-game-derived record."""
    base_rank = 100.0 * (players + 1 - 2 * place)
    rank = base_rank - 100.0 * tie_extra
    normalized = rank / (players - 1)
    incumbent = -normalized / (players - 1)
    return {
        "training_seed": training_seed,
        "stage": stage,
        "players": players,
        "event": event,
        "game_index": game_index,
        "seed": f"{training_seed}-{stage}-{players}-{event}-{game_index}",
        "candidate_rank_score": float(rank),
        "candidate_normalized_score": float(normalized),
        "incumbent_normalized_score": float(incumbent),
        "gap": float(normalized - incumbent),
        "candidate_first": 1.0 if place == 1 else 0.0,
        "candidate_place": float(place),
        "candidate_tie_group_size": int(tie_extra + 1),
        "steps": 50,
    }


def make_per_game(players: int, place: int, *, tie_extra: int = 0, game_index: int = 0) -> dict:
    base_rank = 100.0 * (players + 1 - 2 * place)
    rank = base_rank - 100.0 * tie_extra
    normalized = rank / (players - 1)
    incumbent = -normalized / (players - 1)
    return {
        "game_index": game_index,
        "seed": f"eval-{players}-none-{game_index}",
        "seat_controllers": ["candidate"] + ["incumbent"] * (players - 1),
        "candidate_rank_score": float(rank),
        "candidate_normalized_score": float(normalized),
        "incumbent_normalized_score": float(incumbent),
        "candidate_first": 1.0 if place == 1 else 0.0,
        "candidate_place": float(place),
        "steps": 50,
    }


def build_synthetic_datasets() -> dict[str, dict[str, list[dict]]]:
    """Small complete 7-player × 2-seed × 2-stage × 9-event fixture.

    s1 screen none: all first place (+100).
    s1 confirm none: alternating first/last (0 mean).
    s2 screen none: alternating first/last (0 mean).
    s2 confirm none: all last place (-100).
    Every (seed, stage, players) has equal none counts and one game per each
    non-none event; all events use alternating first/last so event mean = 0.
    """
    datasets: dict[str, dict[str, list[dict]]] = {
        seed: {stage: [] for stage in STAGES} for seed in TRAINING_SEEDS
    }
    for seed in TRAINING_SEEDS:
        for stage in STAGES:
            for players in range(2, 9):
                d = datasets[seed][stage]
                if seed == "s1" and stage == "screen":
                    places = [1, 1]
                elif seed == "s1" and stage == "confirm":
                    places = [1, players]
                elif seed == "s2" and stage == "screen":
                    places = [1, players]
                else:
                    places = [players, players]
                for game_index, place in enumerate(places):
                    d.append(
                        make_record(
                            players,
                            place,
                            event="none",
                            training_seed=seed,
                            stage=stage,
                            game_index=game_index,
                        )
                    )
                for event_index, event in enumerate(EVENTS):
                    place = 1 if event_index % 2 == 0 else players
                    d.append(
                        make_record(
                            players,
                            place,
                            event=event,
                            training_seed=seed,
                            stage=stage,
                            game_index=event_index,
                        )
                    )
    return datasets


class SummarizeTests(unittest.TestCase):
    def test_key_aggregates_from_per_game_records(self) -> None:
        records = [
            make_record(4, 1, game_index=0),
            make_record(4, 1, game_index=1),
            make_record(4, 4, game_index=2),
            make_record(4, 3, game_index=3),
        ]
        summary = summarize_records(records)
        self.assertEqual(summary["games"], 4)
        self.assertAlmostEqual(summary["candidate_mean_normalized_score"], 50.0 / 3.0)
        self.assertAlmostEqual(summary["candidate_first_rate"], 0.5)
        self.assertEqual(summary["candidate_first_count"], 2)
        self.assertAlmostEqual(summary["candidate_average_place"], 2.25)
        self.assertEqual(summary["candidate_last_count"], 1)
        self.assertAlmostEqual(summary["candidate_last_rate"], 0.25)
        self.assertAlmostEqual(
            summary["mean_normalized_gap"],
            summary["candidate_mean_normalized_score"] * 4.0 / 3.0,
        )
        self.assertAlmostEqual(summary["candidate_mean_rank_score"], summary["candidate_mean_normalized_score"] * 3.0)
        self.assertAlmostEqual(summary["gap_median"], 400.0 / 9.0)
        self.assertAlmostEqual(summary["candidate_median_normalized_score"], 100.0 / 3.0)
        # 4 records: floor(0.05*4)=0 each tail, so trimming is a no-op here.
        self.assertAlmostEqual(summary["candidate_trimmed_mean"][0]["mean"], summary["candidate_mean_normalized_score"])
        self.assertEqual(sum(item["count"] for item in summary["normalized_score_distribution"]), 4)
        self.assertEqual(sum(item["count"] for item in summary["player_place_distribution"]), 4)

    def test_tie_note_keeps_first_rate_and_boundary_score_distinct(self) -> None:
        records = [
            make_record(8, 1, tie_extra=1),  # tied first, normalized score 600/7 = 85.714, not +100
            make_record(8, 1),
            make_record(8, 8),
            make_record(8, 8),
        ]
        summary = summarize_records(records)
        self.assertEqual(summary["candidate_first_count"], 2)
        self.assertEqual(summary["candidate_last_count"], 2)
        tail = build_tail_diagnostics(records)
        self.assertEqual(tail["extreme_rank_counts"]["first_count"], 2)
        self.assertEqual(tail["exact_boundary_score_counts"]["plus100_count"], 1)
        self.assertEqual(tail["tie_structure"]["games_with_candidate_tied_group_gt1"], 1)
        self.assertEqual(tail["tie_structure"]["first_place_with_normalized_score_below_100"], 1)


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_with_fixed_seed(self) -> None:
        a = {"candidate_mean_normalized_score": np.arange(1.0, 8.0)}
        b = {"candidate_mean_normalized_score": np.arange(10.0, 16.0)}
        terms = [(a, 0.5), (b, 0.5)]
        first = bootstrap_linear_combination(
            terms, samples=300, seed=123, metrics=("candidate_mean_normalized_score",)
        )["candidate_mean_normalized_score"]
        second = bootstrap_linear_combination(
            terms, samples=300, seed=123, metrics=("candidate_mean_normalized_score",)
        )["candidate_mean_normalized_score"]
        different = bootstrap_linear_combination(
            terms, samples=300, seed=124, metrics=("candidate_mean_normalized_score",)
        )["candidate_mean_normalized_score"]
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, different))
        self.assertTrue(np.all(np.isfinite(first)))
        self.assertLessEqual(float(np.percentile(first, 2.5)), float(np.percentile(first, 97.5)))

    def test_weighted_constant_means_are_exact(self) -> None:
        a = {"candidate_mean_normalized_score": np.full(5, 10.0)}
        b = {"candidate_mean_normalized_score": np.full(5, 20.0)}
        boot = bootstrap_linear_combination(
            [(a, 0.5), (b, 0.5)],
            samples=50,
            seed=7,
            metrics=("candidate_mean_normalized_score",),
        )["candidate_mean_normalized_score"]
        np.testing.assert_allclose(boot, 15.0)
        # Contrast with equal weights is exactly the difference of means.
        boot_diff = bootstrap_linear_combination(
            [(b, 1.0), (a, -1.0)],
            samples=50,
            seed=7,
            metrics=("candidate_mean_normalized_score",),
        )["candidate_mean_normalized_score"]
        np.testing.assert_allclose(boot_diff, 10.0)

    def test_exact_binomial_two_sided_small_values(self) -> None:
        self.assertAlmostEqual(exact_binomial_two_sided(0, 5), 2.0 * 0.5**5)
        self.assertAlmostEqual(exact_binomial_two_sided(5, 5), 2.0 * 0.5**5)
        self.assertAlmostEqual(exact_binomial_two_sided(2, 5), 1.0)
        self.assertAlmostEqual(exact_binomial_two_sided(1, 2), 1.0)
        self.assertAlmostEqual(exact_binomial_two_sided(2, 4), 1.0)
        self.assertAlmostEqual(exact_binomial_two_sided(0, 4), 2.0 / 16.0)

    def test_full_stage_bootstrap_is_deterministic(self) -> None:
        rows_s1 = build_synthetic_datasets()["s1"]["confirm"]
        rows_s2 = build_synthetic_datasets()["s2"]["confirm"]
        first = _adr_style_full_stage_bootstrap(
            [rows_s1, rows_s2], samples=40, seed=99, chunk_size=20
        )
        second = _adr_style_full_stage_bootstrap(
            [rows_s1, rows_s2], samples=40, seed=99, chunk_size=20
        )
        self.assertEqual(first, second)
        self.assertTrue(all(math.isfinite(value) for value in first))


class BuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = {"bootstrap_samples": 25, "bootstrap_seed": 17}
        cls.datasets = build_synthetic_datasets()
        cls.confirm = build_none_section(cls.datasets, "confirm", cls.cfg)
        cls.screen = build_none_section(cls.datasets, "screen", cls.cfg)

    def test_full_players_by_training_seed_grid(self) -> None:
        for section in (self.confirm, self.screen):
            self.assertEqual(len(section["by_players_pooled"]), 7)
            self.assertEqual([row["players"] for row in section["by_players_pooled"]], list(range(2, 9)))
            self.assertEqual(len(section["by_training_seed_and_players"]), 14)
            keys = {
                (row["training_seed"], row["players"])
                for row in section["by_training_seed_and_players"]
            }
            self.assertEqual(
                keys, {(seed, p) for seed in TRAINING_SEEDS for p in range(2, 9)}
            )
            for row in section["by_training_seed_and_players"]:
                self.assertEqual(row["games"], 2)
                self.assertIn("ci95", row)
                self.assertLessEqual(
                    row["ci95"]["candidate_mean_normalized_score"][0],
                    row["ci95"]["candidate_mean_normalized_score"][1],
                )

    def test_synthetic_confirm_screen_values_follow_records(self) -> None:
        confirm_none = [
            row
            for seed in TRAINING_SEEDS
            for row in self.datasets[seed]["confirm"]
            if row["event"] == "none"
        ]
        screen_none = [
            row
            for seed in TRAINING_SEEDS
            for row in self.datasets[seed]["screen"]
            if row["event"] == "none"
        ]
        self.assertAlmostEqual(
            self.confirm["pooled"]["candidate_mean_normalized_score"],
            float(np.mean([row["candidate_normalized_score"] for row in confirm_none])),
        )
        self.assertAlmostEqual(
            self.screen["pooled"]["candidate_mean_normalized_score"],
            float(np.mean([row["candidate_normalized_score"] for row in screen_none])),
        )
        # s1 screen all +100, s1 confirm mean 0, s2 screen mean 0, s2 confirm all -100.
        self.assertAlmostEqual(
            self.screen["by_training_seed"]["s1"]["candidate_mean_normalized_score"], 100.0
        )
        self.assertAlmostEqual(
            self.confirm["by_training_seed"]["s2"]["candidate_mean_normalized_score"], -100.0
        )
        self.assertAlmostEqual(
            self.confirm["by_training_seed"]["s1"]["candidate_mean_normalized_score"], 0.0
        )
        self.assertEqual(self.confirm["pooled"]["games"], 28)
        self.assertEqual(self.screen["pooled"]["games"], 28)

    def test_screen_and_confirm_are_isolated(self) -> None:
        mutated = copy.deepcopy(self.datasets)
        for row in mutated["s1"]["screen"]:
            if row["event"] == "none":
                row["candidate_normalized_score"] += 50.0
                row["gap"] += 50.0
        changed_screen = build_none_section(mutated, "screen", self.cfg)
        unchanged_confirm = build_none_section(mutated, "confirm", self.cfg)
        self.assertNotAlmostEqual(
            changed_screen["pooled"]["candidate_mean_normalized_score"],
            self.screen["pooled"]["candidate_mean_normalized_score"],
        )
        self.assertEqual(
            unchanged_confirm["pooled"]["candidate_mean_normalized_score"],
            self.confirm["pooled"]["candidate_mean_normalized_score"],
        )
        for row_before, row_after in zip(
            self.confirm["by_training_seed_and_players"],
            unchanged_confirm["by_training_seed_and_players"],
        ):
            self.assertEqual(row_before["candidate_mean_normalized_score"], row_after["candidate_mean_normalized_score"])

    def test_stage_change_and_no_event_vs_events(self) -> None:
        change = build_stage_change(self.datasets, self.cfg)
        self.assertAlmostEqual(
            change["overall"]["pooled"]["screen_mean"],
            self.screen["pooled"]["candidate_mean_normalized_score"],
        )
        self.assertAlmostEqual(
            change["overall"]["pooled"]["confirm_mean"],
            self.confirm["pooled"]["candidate_mean_normalized_score"],
        )
        self.assertAlmostEqual(
            change["overall"]["pooled"]["confirm_minus_screen"]["estimate"],
            self.confirm["pooled"]["candidate_mean_normalized_score"]
            - self.screen["pooled"]["candidate_mean_normalized_score"],
        )
        self.assertEqual(len(change["by_players_pooled"]), 7)
        self.assertEqual(len(change["by_training_seed_and_players"]), 14)
        for row in change["by_players_pooled"]:
            self.assertAlmostEqual(
                row["confirm_minus_screen"]["estimate"], row["confirm_mean"] - row["screen_mean"]
            )
        self.assertAlmostEqual(
            change["pooled_overall_decomposition"]["residual"], 0.0, places=9
        )

        contrasts = build_none_vs_events(self.datasets, self.cfg)
        self.assertEqual(len(contrasts["by_stage_and_training_seed"]), 6)
        self.assertEqual(len(contrasts["by_stage_training_seed_and_players"]), 42)
        self.assertEqual(len(contrasts["event_type_contrasts"]), 16)
        for stage in STAGES:
            comp = contrasts["composition_decomposition"][stage]
            self.assertAlmostEqual(comp["max_abs_players_share_difference"], 0.0)
            self.assertAlmostEqual(comp["composition_term"], 0.0, places=12)
            self.assertAlmostEqual(comp["identity_error"], 0.0, places=9)
            weighting = contrasts["event_type_weighting_check"][stage]
            self.assertAlmostEqual(weighting["residual"], 0.0, places=9)
        # None=+100/-100 alternating mean 0? In this fixture screen s1 none
        # all +100 and confirm s2 all -100; event mean is 0 everywhere.
        screen_pooled = next(
            e for e in contrasts["by_stage_and_training_seed"]
            if e["stage"] == "screen" and e["training_seed"] == "pooled"
        )
        self.assertAlmostEqual(screen_pooled["events"]["candidate_mean_normalized_score"], 0.0)
        self.assertAlmostEqual(
            screen_pooled["none_minus_events"]["estimate"],
            screen_pooled["none"]["candidate_mean_normalized_score"],
        )


class TailContributionTests(unittest.TestCase):
    def test_tail_contributions_sum_to_mean_and_single_game_sensitivity(self) -> None:
        # n=4 scores for places [1,1,4,3] are [100,100,-100,-33.333...].
        records = [
            make_record(4, 1, game_index=0),
            make_record(4, 1, game_index=1),
            make_record(4, 4, game_index=2),
            make_record(4, 3, game_index=3),
        ]
        values = np.array([r["candidate_normalized_score"] for r in records])
        mean = float(values.mean())
        tail = build_tail_diagnostics(records)
        contrib = tail["rank_extreme_contribution_to_mean_in_points"]
        self.assertEqual(tail["extreme_rank_counts"]["first_count"], 2)
        self.assertEqual(tail["extreme_rank_counts"]["last_count"], 1)
        self.assertEqual(tail["extreme_rank_counts"]["middle_count"], 1)
        self.assertAlmostEqual(contrib["overall_mean"], mean)
        self.assertAlmostEqual(contrib["first"], 200.0 / 4.0)
        self.assertAlmostEqual(contrib["last"], -100.0 / 4.0)
        self.assertAlmostEqual(contrib["middle"], -100.0 / 3.0 / 4.0)
        self.assertAlmostEqual(contrib["sum"], mean)
        self.assertAlmostEqual(contrib["identity_error"], 0.0, places=12)
        self.assertAlmostEqual(tail["exact_boundary_score_counts"]["plus100_count"], 2)
        self.assertAlmostEqual(tail["exact_boundary_score_counts"]["minus100_count"], 1)
        single = tail["single_game_removal"]
        self.assertAlmostEqual(single["drop_most_positive_game_mean"], float((values.sum() - values.max()) / 3.0))
        self.assertAlmostEqual(single["drop_most_negative_game_mean"], float((values.sum() - values.min()) / 3.0))
        self.assertAlmostEqual(single["min_mean_after_dropping_any_one_game"], single["drop_most_positive_game_mean"])
        self.assertAlmostEqual(single["max_mean_after_dropping_any_one_game"], single["drop_most_negative_game_mean"])
        self.assertAlmostEqual(tail["positive_negative_zero"]["share_of_positive_sum_from_first"], 1.0)
        self.assertAlmostEqual(tail["positive_negative_zero"]["share_of_negative_sum_from_last"], 100.0 / 133.33333333333333, places=9)
        self.assertIn("p_value", tail["auxiliary_exact_tests"]["first_vs_last_binomial_two_sided"])
        self.assertIn("p_value", tail["auxiliary_exact_tests"]["sign_test_positive_vs_negative"])


class AuditTests(unittest.TestCase):
    def test_valid_per_game_record_passes_tie_aware_identities(self) -> None:
        no_tie = make_per_game(4, 2)
        self.assertEqual(
            audit_per_game_record(
                no_tie, players=4, event="none", expected_eval_seed="eval", game_index=0
            ),
            [],
        )
        tie = make_per_game(8, 1, tie_extra=1)
        self.assertEqual(
            audit_per_game_record(
                tie, players=8, event="none", expected_eval_seed="eval", game_index=0
            ),
            [],
        )

    def test_audit_catches_nonfinite_missing_seat_and_rank_anomalies(self) -> None:
        base = make_per_game(4, 2)
        bad_rank = dict(base)
        bad_rank["candidate_rank_score"] = 200.0  # incompatible with place=2 (no tie)
        self.assertTrue(
            audit_per_game_record(
                bad_rank, players=4, event="none", expected_eval_seed="eval", game_index=0
            )
        )
        nonfinite = dict(base)
        nonfinite["candidate_normalized_score"] = float("nan")
        self.assertTrue(
            audit_per_game_record(
                nonfinite, players=4, event="none", expected_eval_seed="eval", game_index=0
            )
        )
        missing = dict(base)
        del missing["steps"]
        self.assertTrue(
            audit_per_game_record(
                missing, players=4, event="none", expected_eval_seed="eval", game_index=0
            )
        )
        bad_seats = dict(base)
        bad_seats["seat_controllers"] = ["candidate", "candidate", "incumbent", "incumbent"]
        self.assertTrue(
            audit_per_game_record(
                bad_seats, players=4, event="none", expected_eval_seed="eval", game_index=0
            )
        )
        bad_incumbent = dict(base)
        bad_incumbent["incumbent_normalized_score"] = 0.0
        self.assertTrue(
            audit_per_game_record(
                bad_incumbent, players=4, event="none", expected_eval_seed="eval", game_index=0
            )
        )

    @unittest.skipUnless(
        (DEFAULT_EXPERIMENTS_ROOT / "v5-batch192-pooled" / "r1j-pool-confirm.json").exists(),
        "R1-J local checkpoints are not present",
    )
    def test_real_r1j_input_audit_passes_and_has_expected_counts(self) -> None:
        datasets, audit = load_and_audit_inputs(DEFAULT_EXPERIMENTS_ROOT)
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["errors"], [])
        self.assertEqual(audit["counts"]["confirm_none_games"], 1680)
        self.assertEqual(audit["counts"]["screen_none_games"], 840)
        self.assertEqual(audit["counts"]["confirm_none_by_seed"], {"s1": 840, "s2": 840})
        self.assertEqual(audit["counts"]["screen_none_by_seed"], {"s1": 420, "s2": 420})
        self.assertEqual(len(datasets["s1"]["confirm"]), 7560)
        self.assertEqual(len(datasets["s2"]["screen"]), 3780)
        self.assertTrue(audit["checks"]["reference_1000_draw_bootstrap_reproduced"])


if __name__ == "__main__":
    unittest.main()
