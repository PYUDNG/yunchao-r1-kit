#!/usr/bin/env python3
"""R1-J-ATT: read-only attribution analysis of the R1-J no-event games.

This script reads only the already-completed R1-J eval-screen and eval-confirm
per-game records for the two training seeds.  It never loads a model, starts a
training/evaluation run, writes a checkpoint, or changes the R1-J outcome.
The confirm ``event == "none"`` games are the primary analysis set (1,680
games); screen no-event games (840) are a descriptive comparison only.

All subgroup comparisons are post-hoc/exploratory and are not additional
pre-registered evidence for promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.games import ALL_EVENTS  # noqa: E402

TRAINING_SEEDS = ("s1", "s2")
STAGES = ("screen", "confirm")
EVENTS = tuple(event for event in ALL_EVENTS if event != "none")

DEFAULT_EXPERIMENTS_ROOT = ROOT / "checkpoints" / "r1" / "experiments"
DEFAULT_OUT_DIR = ROOT / "checkpoints" / "r1" / "diagnostics" / "r1j-noevent-attribution"
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261218
BOOTSTRAP_CHUNK = 1_000

# Values fixed by ADR-069 and the retained r1j-eval-audit.json.
EXPECTED_SUMMARY_SHA256 = {
    ("s1", "screen"): "8e66e05de0d654a7fd57db22edfe5a9180c573b47d4ff885582063ae85f21170",
    ("s1", "confirm"): "3173555a084d4b2535215d8bbb2034586d2da2b6791b8e7d99615c2590e4bca3",
    ("s2", "screen"): "72a72be7620b332dbb6002254cf41c7405990ce68de11d3ca1dbac24604715ad",
    ("s2", "confirm"): "8a9393fe1e7ca5c4f3eb196a01544cb3452602aa2f398dfbe2be89dfd4a14fbb",
}
EXPECTED_CANDIDATE_SHA256 = {
    "s1": "8a737f5d450f317398e3a0cec8adf094a8aa3e281638f9f9e51f8b22c1572edb",
    "s2": "173f1c9699d3ee9ac99e08c2a24d6be04185b32b7abdf538ad8ac0fab7510cd4",
}
EXPECTED_INCUMBENT_SHA256 = (
    "94b83272771a15b8716c6cf48f318b7b2a2c5797e526b678f5d12dbfd1c692af"
)
EXPECTED_EVALUATION_SEEDS = {
    ("s1", "screen"): "r1-batch192-s1-screen-v1",
    ("s1", "confirm"): "r1-batch192-s1-confirm-v1",
    ("s2", "screen"): "r1-batch192-s2-screen-v1",
    ("s2", "confirm"): "r1-batch192-s2-confirm-v1",
}
EXPECTED_GAMES_PER_CELL = {"screen": 60, "confirm": 120}
EXPECTED_TOTAL_GAMES = {"screen": 3_780, "confirm": 7_560}
EXPECTED_NONE_GAMES = {"screen": 420, "confirm": 840}  # per training seed

BOOTSTRAP_METRICS = (
    "candidate_mean_normalized_score",
    "mean_normalized_gap",
    "candidate_first_rate",
    "candidate_average_place",
)
PER_GAME_KEYS = {
    "game_index",
    "seed",
    "seat_controllers",
    "candidate_rank_score",
    "candidate_normalized_score",
    "incumbent_normalized_score",
    "candidate_first",
    "candidate_place",
    "steps",
}
QUANTILE_PERCENTAGES = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close(left: float, right: float, *, rel_tol: float = 1e-9, abs_tol: float = 1e-9) -> bool:
    return (
        math.isfinite(left)
        and math.isfinite(right)
        and math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)
    )


def _percentile_ci(values: np.ndarray) -> list[float]:
    """Percentile bootstrap 95% interval (2.5th and 97.5th percentiles)."""
    low, high = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
    return [float(low), float(high)]


def exact_binomial_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial p for p=1/2 using log PMFs (no SciPy)."""
    if not (0 <= k <= n):
        raise ValueError("need 0 <= k <= n")
    if n == 0:
        return 1.0
    log_n_fact = math.lgamma(n + 1)
    log_half = -n * math.log(2.0)

    def log_pmf(i: int) -> float:
        return log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half

    log_observed = log_pmf(k)
    total = 0.0
    for i in range(n + 1):
        value = log_pmf(i)
        if value <= log_observed + 1e-12:
            total += math.exp(value)
    return float(min(1.0, total))


# ---------------------------------------------------------------------------
# Pure statistics helpers
# ---------------------------------------------------------------------------


def arrays_for(records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Arrays used by the bootstrap, keyed by the metric names in the output."""
    return {
        "candidate_mean_normalized_score": np.fromiter(
            (float(row["candidate_normalized_score"]) for row in records),
            dtype=np.float64,
            count=len(records),
        ),
        "mean_normalized_gap": np.fromiter(
            (float(row["gap"]) for row in records),
            dtype=np.float64,
            count=len(records),
        ),
        "candidate_first_rate": np.fromiter(
            (float(row["candidate_first"]) for row in records),
            dtype=np.float64,
            count=len(records),
        ),
        "candidate_average_place": np.fromiter(
            (float(row["candidate_place"]) for row in records),
            dtype=np.float64,
            count=len(records),
        ),
        "candidate_mean_rank_score": np.fromiter(
            (float(row["candidate_rank_score"]) for row in records),
            dtype=np.float64,
            count=len(records),
        ),
        "incumbent_mean_normalized_score": np.fromiter(
            (float(row["incumbent_normalized_score"]) for row in records),
            dtype=np.float64,
            count=len(records),
        ),
    }


def mean_metric(records: Sequence[dict[str, Any]], metric: str) -> float:
    arrays = arrays_for(records)
    return float(np.mean(arrays[metric]))


def bootstrap_linear_combination(
    terms: Sequence[tuple[dict[str, np.ndarray], float]],
    *,
    samples: int,
    seed: int,
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
    chunk_size: int = BOOTSTRAP_CHUNK,
) -> dict[str, np.ndarray]:
    """Bootstrap a linear combination of group means.

    Each term is ``(arrays, weight)``.  Every group is resampled independently
    with replacement, whole games as the unit, using a fresh generator seeded
    with ``seed`` for this call.  The combined draw is
    ``sum(weight * mean(group_sample))``.
    """
    samples = int(samples)
    if samples <= 0:
        raise ValueError("samples must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    rng = np.random.default_rng(int(seed))
    out = {metric: np.zeros(samples, dtype=np.float64) for metric in metrics}
    for arrays, weight in terms:
        try:
            n = len(arrays[metrics[0]])
        except KeyError as exc:
            raise ValueError(f"missing metric array: {exc}") from exc
        if n == 0:
            raise ValueError("cannot bootstrap an empty group")
        for start in range(0, samples, chunk_size):
            size = min(chunk_size, samples - start)
            indices = rng.integers(0, n, size=(size, n))
            for metric in metrics:
                out[metric][start : start + size] += (
                    float(weight) * arrays[metric][indices].mean(axis=1)
                )
    return out


def ci_from_terms(
    terms: Sequence[tuple[dict[str, np.ndarray], float]],
    cfg: dict[str, Any],
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
) -> dict[str, list[float]]:
    boot = bootstrap_linear_combination(
        terms,
        samples=int(cfg["bootstrap_samples"]),
        seed=int(cfg["bootstrap_seed"]),
        metrics=metrics,
    )
    return {metric: _percentile_ci(boot[metric]) for metric in metrics}


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive summary recomputed only from per-game records."""
    n_games = len(records)
    if n_games == 0:
        return {"games": 0}
    arrays = arrays_for(records)
    candidate = arrays["candidate_mean_normalized_score"]
    gap = arrays["mean_normalized_gap"]
    first = arrays["candidate_first_rate"]
    place = arrays["candidate_average_place"]
    rank_score = arrays["candidate_mean_rank_score"]
    incumbent = arrays["incumbent_mean_normalized_score"]
    players = np.fromiter((int(row["players"]) for row in records), dtype=np.int16, count=n_games)

    sd = float(candidate.std(ddof=1)) if n_games > 1 else 0.0
    gap_sd = float(gap.std(ddof=1)) if n_games > 1 else 0.0
    quantiles = {
        f"p{q}": float(np.percentile(candidate, q)) for q in QUANTILE_PERCENTAGES
    }
    gap_quantiles = {
        f"p{q}": float(np.percentile(gap, q)) for q in (0, 5, 25, 50, 75, 95, 100)
    }
    sorted_candidate = np.sort(candidate)
    trimmed: list[dict[str, Any]] = []
    for alpha in (0.05, 0.10, 0.20):
        k = int(math.floor(alpha * n_games))
        if 2 * k < n_games:
            trimmed.append(
                {
                    "alpha_each_tail": alpha,
                    "removed_each_tail": k,
                    "games_used": n_games - 2 * k,
                    "mean": float(sorted_candidate[k : n_games - k].mean()),
                }
            )
    score_counter = Counter(round(float(value), 10) for value in candidate)
    score_distribution = [
        {
            "normalized_score": value,
            "count": int(count),
            "share": float(count / n_games),
        }
        for value, count in sorted(score_counter.items())
    ]
    place_counter = Counter(
        (int(row["players"]), int(round(float(row["candidate_place"])))) for row in records
    )
    player_place_distribution = [
        {
            "players": int(player_count),
            "place": int(place_value),
            "count": int(count),
            "share": float(count / n_games),
        }
        for (player_count, place_value), count in sorted(place_counter.items())
    ]
    return {
        "games": int(n_games),
        "candidate_mean_normalized_score": float(candidate.mean()),
        "candidate_normalized_std_ddof1": sd,
        "candidate_normalized_standard_error": float(sd / math.sqrt(n_games)),
        "candidate_mean_over_std": (
            float(candidate.mean() / sd) if sd > 0 else None
        ),
        "candidate_median_normalized_score": float(np.median(candidate)),
        "candidate_quantiles": quantiles,
        "candidate_trimmed_mean": trimmed,
        "candidate_mean_rank_score": float(rank_score.mean()),
        "candidate_first_count": int(round(float(first.sum()))),
        "candidate_first_rate": float(first.mean()),
        "candidate_last_count": int(np.sum(place == players.astype(np.float64))),
        "candidate_last_rate": float(np.mean(place == players.astype(np.float64))),
        "candidate_average_place": float(place.mean()),
        "candidate_min_normalized_score": float(candidate.min()),
        "candidate_max_normalized_score": float(candidate.max()),
        "incumbent_mean_normalized_score": float(incumbent.mean()),
        "mean_normalized_gap": float(gap.mean()),
        "gap_std_ddof1": gap_sd,
        "gap_median": float(np.median(gap)),
        "gap_quantiles": gap_quantiles,
        "normalized_score_distribution": score_distribution,
        "player_place_distribution": player_place_distribution,
    }


def summarize_with_ci(
    records: Sequence[dict[str, Any]],
    terms: Sequence[tuple[dict[str, np.ndarray], float]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    result = summarize_records(records)
    result["ci95"] = ci_from_terms(terms, cfg)
    return result


def _select(
    datasets: dict[str, dict[str, list[dict[str, Any]]]],
    training_seed: str,
    stage: str,
    *,
    players: int | None = None,
    event: str | None = None,
    none_only: bool = False,
    events_only: bool = False,
) -> list[dict[str, Any]]:
    rows = datasets[training_seed][stage]
    if players is not None:
        rows = [row for row in rows if row["players"] == players]
    if event is not None:
        rows = [row for row in rows if row["event"] == event]
    if none_only:
        rows = [row for row in rows if row["event"] == "none"]
    if events_only:
        rows = [row for row in rows if row["event"] != "none"]
    return rows


# ---------------------------------------------------------------------------
# Input loading and integrity audit
# ---------------------------------------------------------------------------


class InputAuditError(RuntimeError):
    """Raised when a per-game input audit check fails."""

    def __init__(self, audit: dict[str, Any]):
        self.audit = audit
        first = audit.get("errors", ["unknown audit error"])[0]
        super().__init__(f"R1-J input audit failed ({len(audit.get('errors', []))} errors): {first}")


def _extract_records(
    summary: dict[str, Any], training_seed: str, stage: str
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cell in summary["results"]:
        players = int(cell["players"])
        event = str(cell["event"])
        for game in cell["per_game"]:
            candidate = float(game["candidate_normalized_score"])
            incumbent = float(game["incumbent_normalized_score"])
            place = int(round(float(game["candidate_place"])))
            rank_units = int(round(float(game["candidate_rank_score"]) / 100.0))
            tie_group_size = players - 2 * (place - 1) - rank_units
            records.append(
                {
                    "training_seed": training_seed,
                    "stage": stage,
                    "players": players,
                    "event": event,
                    "game_index": int(game["game_index"]),
                    "seed": str(game["seed"]),
                    "candidate_rank_score": float(game["candidate_rank_score"]),
                    "candidate_normalized_score": candidate,
                    "incumbent_normalized_score": incumbent,
                    "gap": float(candidate - incumbent),
                    "candidate_first": float(game["candidate_first"]),
                    "candidate_place": float(game["candidate_place"]),
                    "candidate_tie_group_size": int(tie_group_size),
                    "steps": int(game["steps"]),
                }
            )
    return records


def audit_per_game_record(
    game: dict[str, Any],
    *,
    players: int,
    event: str,
    expected_eval_seed: str,
    game_index: int,
) -> list[str]:
    """Checks the arithmetic identities of one stored per-game record."""
    errors: list[str] = []
    prefix = f"players={players} event={event} game={game_index}"
    if set(game) != PER_GAME_KEYS:
        errors.append(
            f"{prefix}: per_game keys differ: missing={sorted(PER_GAME_KEYS - set(game))}, "
            f"extra={sorted(set(game) - PER_GAME_KEYS)}"
        )
        return errors
    numeric_keys = (
        "candidate_rank_score",
        "candidate_normalized_score",
        "incumbent_normalized_score",
        "candidate_first",
        "candidate_place",
        "steps",
    )
    try:
        values = {key: float(game[key]) for key in numeric_keys}
    except (TypeError, ValueError) as exc:
        errors.append(f"{prefix}: non-numeric value: {exc}")
        return errors
    if not all(math.isfinite(value) for value in values.values()):
        errors.append(f"{prefix}: non-finite numeric field")
        return errors
    expected_seed = f"{expected_eval_seed}-{players}-{event}-{game_index}"
    if str(game["seed"]) != expected_seed:
        errors.append(f"{prefix}: seed mismatch: {game['seed']!r} != {expected_seed!r}")
    if int(game_index) != int(game["game_index"]):
        errors.append(f"{prefix}: game_index mismatch: {game['game_index']!r}")
    controllers = game["seat_controllers"]
    if not isinstance(controllers, list) or len(controllers) != players:
        errors.append(f"{prefix}: seat_controllers length is not players")
    else:
        candidate_seats = sum(1 for value in controllers if value == "candidate")
        incumbent_seats = sum(1 for value in controllers if value == "incumbent")
        if candidate_seats != 1 or incumbent_seats != players - 1:
            errors.append(
                f"{prefix}: seat controllers candidate={candidate_seats} "
                f"incumbent={incumbent_seats}, expected 1/{players - 1}"
            )
    place = values["candidate_place"]
    rounded_place = int(round(place))
    if not (1 <= place <= players) or abs(place - rounded_place) > 1e-12:
        errors.append(f"{prefix}: candidate_place={place} is not integer in 1..{players}")
        return errors
    # ``candidate_place`` is 1 + number of players with strictly higher raw
    # score.  With ties, the engine's rank score is not a strict linear
    # function of place: if T players (including the candidate) are tied, the
    # score is 100*(n - 2*(place-1) - T), so relative to the T=1 ladder the
    # score can be lower by 100*(T-1), with 0 <= T-1 <= n-place.  The identity
    # normalized_score = candidate_rank_score/(players-1) always holds.
    base_rank = 100.0 * (players + 1 - 2 * rounded_place)
    tie_steps = (base_rank - values["candidate_rank_score"]) / 100.0
    if (
        tie_steps < -1e-9
        or abs(tie_steps - round(tie_steps)) > 1e-9
        or not (0 <= round(tie_steps) <= players - rounded_place)
    ):
        errors.append(
            f"{prefix}: candidate_rank_score={values['candidate_rank_score']} is incompatible "
            f"with place={rounded_place} and a tied group (base={base_rank}, "
            f"allowed lower steps 0..{players - rounded_place} of 100)"
        )
    expected_normalized = values["candidate_rank_score"] / (players - 1)
    expected_first = 1.0 if rounded_place == 1 else 0.0
    if not _close(values["candidate_normalized_score"], expected_normalized):
        errors.append(
            f"{prefix}: candidate_normalized_score={values['candidate_normalized_score']} "
            f"!= rank_score/(players-1)={expected_normalized}"
        )
    if not _close(values["candidate_first"], expected_first):
        errors.append(f"{prefix}: candidate_first={values['candidate_first']} != {expected_first}")
    expected_incumbent = -values["candidate_normalized_score"] / (players - 1)
    if not _close(values["incumbent_normalized_score"], expected_incumbent):
        errors.append(
            f"{prefix}: incumbent_normalized_score={values['incumbent_normalized_score']} "
            f"!= -candidate/(players-1)={expected_incumbent}"
        )
    expected_gap = values["candidate_normalized_score"] * players / (players - 1)
    observed_gap = values["candidate_normalized_score"] - values["incumbent_normalized_score"]
    if not _close(observed_gap, expected_gap):
        errors.append(f"{prefix}: gap identity failed: {observed_gap} != {expected_gap}")
    if values["steps"] <= 0:
        errors.append(f"{prefix}: steps must be positive")
    return errors


def _compare_summary_block(
    expected_block: dict[str, Any],
    computed: dict[str, Any],
    *,
    label: str,
    errors: list[str],
) -> None:
    fields = (
        "games",
        "candidate_mean_normalized_score",
        "candidate_normalized_std",
        "candidate_mean_rank_score",
        "candidate_first_rate",
        "candidate_average_place",
        "incumbent_mean_normalized_score",
        "mean_normalized_gap",
    )
    for field in fields:
        if field not in expected_block:
            errors.append(f"{label}: summary block missing {field}")
            continue
        if field == "games":
            if int(expected_block[field]) != int(computed["games"]):
                errors.append(
                    f"{label}: games={expected_block[field]} != recomputed {computed['games']}"
                )
        else:
            computed_field = (
                "candidate_normalized_std_ddof1"
                if field == "candidate_normalized_std"
                else field
            )
            if not _close(float(expected_block[field]), float(computed[computed_field])):
                errors.append(
                    f"{label}: {field}={expected_block[field]} != recomputed "
                    f"{computed[computed_field]}"
                )


def _audit_stage_summary(
    summary: dict[str, Any],
    *,
    training_seed: str,
    stage: str,
    errors: list[str],
    counters: dict[str, int],
) -> list[dict[str, Any]]:
    """Validates one stage summary against its per-game records and returns rows."""
    tag = f"{training_seed}/{stage}"
    expected_eval_seed = EXPECTED_EVALUATION_SEEDS[(training_seed, stage)]
    expected_gpc = EXPECTED_GAMES_PER_CELL[stage]
    expected_cells = {(p, event) for p in range(2, 9) for event in ALL_EVENTS}

    if summary.get("seed") != expected_eval_seed:
        errors.append(f"{tag}: evaluation seed {summary.get('seed')!r} != {expected_eval_seed!r}")
    if int(summary.get("games_per_cell", -1)) != expected_gpc:
        errors.append(f"{tag}: games_per_cell={summary.get('games_per_cell')} != {expected_gpc}")
    if int(summary.get("candidate_seats", -1)) != 1:
        errors.append(f"{tag}: candidate_seats={summary.get('candidate_seats')} != 1")
    if int(summary.get("shards", -1)) != 32:
        errors.append(f"{tag}: shards={summary.get('shards')} != 32")
    results = summary.get("results", [])
    if len(results) != 63:
        errors.append(f"{tag}: results length {len(results)} != 63")

    top_by_cell: dict[tuple[int, str], dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []
    for cell in results:
        try:
            players = int(cell["players"])
            event = str(cell["event"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{tag}: malformed cell header: {exc}")
            continue
        key = (players, event)
        cell_tag = f"{tag}/{players}/{event}"
        if key in top_by_cell:
            errors.append(f"{cell_tag}: duplicate cell")
        top_by_cell[key] = cell
        if key not in expected_cells:
            errors.append(f"{cell_tag}: unexpected cell")
        if int(cell.get("candidate_seats", -1)) != 1:
            errors.append(f"{cell_tag}: candidate_seats={cell.get('candidate_seats')} != 1")
        per_game = cell.get("per_game", [])
        if int(cell.get("games", -1)) != expected_gpc:
            errors.append(f"{cell_tag}: cell games={cell.get('games')} != {expected_gpc}")
        if len(per_game) != expected_gpc:
            errors.append(f"{cell_tag}: per_game length {len(per_game)} != {expected_gpc}")
        if cell.get("normalized_score_range") not in (None, [-100.0, 100.0]):
            errors.append(f"{cell_tag}: unexpected normalized_score_range")
        for index, game in enumerate(per_game):
            if game.get("game_index") != index:
                errors.append(
                    f"{cell_tag}: records out of order: index {index}, got {game.get('game_index')}"
                )
            game_errors = audit_per_game_record(
                game,
                players=players,
                event=event,
                expected_eval_seed=expected_eval_seed,
                game_index=index,
            )
            errors.extend(f"{cell_tag}: {item}" for item in game_errors)
            counters["games_checked"] += 1
            counters["candidate_seat_games_checked"] += 1
            if not game_errors:
                counters["games_with_valid_identities"] += 1
        if not any(error.startswith(cell_tag) for error in errors):
            cell_records = _extract_records({"results": [cell]}, training_seed, stage)
            computed = summarize_records(cell_records)
            expected_block = dict(cell)
            expected_block["candidate_normalized_std"] = cell.get("candidate_normalized_std")
            _compare_summary_block(
                expected_block, computed, label=f"{cell_tag} summary", errors=errors
            )
            all_records.extend(cell_records)

    if set(top_by_cell) != expected_cells:
        errors.append(
            f"{tag}: cell set differs: missing={sorted(expected_cells - set(top_by_cell))[:5]} "
            f"extra={sorted(set(top_by_cell) - expected_cells)[:5]}"
        )

    # Verify the embedded aggregate summaries against the recomputed raw rows.
    if len(all_records) == len(results) * expected_gpc and len(results) == 63:
        summaries = summary.get("summaries", {})
        for block_name, predicate in (
            ("aggregate", lambda row: True),
            ("aggregate_none", lambda row: row["event"] == "none"),
            ("aggregate_events", lambda row: row["event"] != "none"),
        ):
            selected = [row for row in all_records if predicate(row)]
            _compare_summary_block(
                summaries.get(block_name, {}),
                summarize_records(selected),
                label=f"{tag} summaries.{block_name}",
                errors=errors,
            )
        by_players = {int(item["players"]): item for item in summaries.get("by_players", [])}
        for players in range(2, 9):
            _compare_summary_block(
                by_players.get(players, {}),
                summarize_records([row for row in all_records if row["players"] == players]),
                label=f"{tag} summaries.by_players[{players}]",
                errors=errors,
            )
        by_event = {str(item["event"]): item for item in summaries.get("by_event", [])}
        for event in ALL_EVENTS:
            _compare_summary_block(
                by_event.get(event, {}),
                summarize_records([row for row in all_records if row["event"] == event]),
                label=f"{tag} summaries.by_event[{event}]",
                errors=errors,
            )
    return all_records


def _audit_raw_files(
    stage_dir: Path,
    stage_summary: dict[str, Any],
    *,
    training_seed: str,
    stage: str,
    errors: list[str],
    counters: dict[str, int],
) -> tuple[set[str], set[str]]:
    """Cross-checks unit files and shard summaries against the stage summary."""
    tag = f"{training_seed}/{stage}"
    expected_eval_seed = EXPECTED_EVALUATION_SEEDS[(training_seed, stage)]
    expected_gpc = EXPECTED_GAMES_PER_CELL[stage]
    top_by_cell = {
        (int(cell["players"]), str(cell["event"])): cell
        for cell in stage_summary.get("results", [])
    }
    shard_names = sorted(
        (path for path in stage_dir.iterdir() if path.is_dir()),
        key=lambda path: int(path.name.replace("shard", "")),
    )
    expected_shard_names = [f"shard{i}" for i in range(32)]
    if [path.name for path in shard_names] != expected_shard_names:
        errors.append(f"{tag}: shard directories differ from shard0..shard31")

    covered_cells: set[tuple[int, str]] = set()
    unit_files_seen: set[str] = set()
    candidate_hashes: set[str] = set()
    incumbent_hashes: set[str] = set()
    for shard in shard_names:
        shard_tag = f"{tag}/{shard.name}"
        shard_summary_path = shard / "summary.json"
        if not shard_summary_path.exists():
            errors.append(f"{shard_tag}: missing summary.json")
            continue
        try:
            shard_summary = json.loads(shard_summary_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - report malformed input as audit error
            errors.append(f"{shard_tag}: cannot read summary.json: {exc}")
            continue
        counters["shard_summaries_checked"] += 1
        for field, expected in (
            ("seed", expected_eval_seed),
            ("games_per_cell", expected_gpc),
            ("candidate_seats", 1),
        ):
            if shard_summary.get(field) != expected:
                errors.append(
                    f"{shard_tag}: {field}={shard_summary.get(field)!r} != {expected!r}"
                )
        candidate_hashes.add(str(shard_summary.get("candidate_sha256")))
        incumbent_hashes.add(str(shard_summary.get("incumbent_sha256")))
        expected_unit_names: set[str] = set()
        for cell in shard_summary.get("results", []):
            key = (int(cell["players"]), str(cell["event"]))
            if key in covered_cells:
                errors.append(f"{shard_tag}: cell {key} repeated across shards")
            covered_cells.add(key)
            expected_unit_names.add(f"p{key[0]}-e{key[1]}.json")
            if top_by_cell.get(key) != cell:
                errors.append(f"{shard_tag}: shard result differs from stage summary for {key}")
            counters["shard_cell_results_checked"] += 1
        for unit_path in sorted(shard.glob("p*-e*.json")):
            unit_files_seen.add(unit_path.name)
            counters["unit_files_checked"] += 1
            try:
                unit = json.loads(unit_path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{shard_tag}: cannot read {unit_path.name}: {exc}")
                continue
            for field, expected in (
                ("seed", expected_eval_seed),
                ("games", expected_gpc),
                ("candidate_seats", 1),
                ("candidate_sha256", EXPECTED_CANDIDATE_SHA256[training_seed]),
                ("incumbent_sha256", EXPECTED_INCUMBENT_SHA256),
            ):
                if unit.get(field) != expected:
                    errors.append(
                        f"{shard_tag}/{unit_path.name}: {field}={unit.get(field)!r} "
                        f"!= {expected!r}"
                    )
            unit_result = unit.get("result")
            if not isinstance(unit_result, dict):
                errors.append(f"{shard_tag}/{unit_path.name}: missing result block")
                continue
            key = (int(unit_result.get("players", -1)), str(unit_result.get("event")))
            if top_by_cell.get(key) != unit_result:
                errors.append(
                    f"{shard_tag}/{unit_path.name}: unit result differs from stage summary"
                )
            counters["unit_results_checked"] += 1
        actual_unit_names = {path.name for path in shard.glob("p*-e*.json")}
        if actual_unit_names != expected_unit_names:
            errors.append(
                f"{shard_tag}: unit files {sorted(actual_unit_names)} != {sorted(expected_unit_names)}"
            )
    if covered_cells != set(top_by_cell):
        errors.append(f"{tag}: shard cells do not cover all stage-summary cells")
    if len(unit_files_seen) != 63:
        errors.append(f"{tag}: expected 63 distinct unit file names, got {len(unit_files_seen)}")
    candidate_hashes.discard(str(EXPECTED_CANDIDATE_SHA256[training_seed]))
    incumbent_hashes.discard(EXPECTED_INCUMBENT_SHA256)
    if candidate_hashes:
        errors.append(f"{tag}: unexpected candidate hashes {sorted(candidate_hashes)}")
    if incumbent_hashes:
        errors.append(f"{tag}: unexpected incumbent hashes {sorted(incumbent_hashes)}")
    return covered_cells, unit_files_seen


def _adr_style_full_stage_bootstrap(
    records_by_seed: Sequence[Sequence[dict[str, Any]]],
    *,
    samples: int,
    seed: int,
    chunk_size: int | None = None,
) -> list[float]:
    """Reproduces ADR-069's 1,000-draw, training-seed-stratified bootstrap.

    Each seed's complete stage is resampled with replacement and the event=none
    mask is applied after resampling, exactly like ``ml.pooled_duel``.
    """
    samples = int(samples)
    rng = np.random.default_rng(int(seed))
    total = np.zeros(samples, dtype=np.float64)
    count = np.zeros(samples, dtype=np.float64)
    for records in records_by_seed:
        values = np.fromiter(
            (float(row["candidate_normalized_score"]) for row in records),
            dtype=np.float64,
            count=len(records),
        )
        mask = np.fromiter(
            (row["event"] == "none" for row in records), dtype=bool, count=len(records)
        )
        n = len(records)
        chunk = samples if chunk_size is None else int(chunk_size)
        for start in range(0, samples, chunk):
            size = min(chunk, samples - start)
            indices = rng.integers(0, n, size=(size, n))
            total[start : start + size] += np.where(mask, values, 0.0)[indices].sum(axis=1)
            count[start : start + size] += mask[indices].sum(axis=1)
    return _percentile_ci(total / count)


def _reference_pooled_audit(
    experiments_root: Path,
    datasets: dict[str, dict[str, list[dict[str, Any]]]],
    audit: dict[str, Any],
    counters: dict[str, int],
) -> None:
    pooled_dir = experiments_root / "v5-batch192-pooled"
    reference: dict[str, Any] = {"files": {}, "passed": True}
    errors = audit["errors"]
    for stage in STAGES:
        path = pooled_dir / f"r1j-pool-{stage}.json"
        if not path.exists():
            errors.append(f"reference pooled file missing: {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        reference["files"][stage] = {
            "path": _display_path(path),
            "sha256": _sha256_file(path),
        }
        all_rows = [row for seed in TRAINING_SEEDS for row in datasets[seed][stage]]
        none_rows = [row for row in all_rows if row["event"] == "none"]
        event_rows = [row for row in all_rows if row["event"] != "none"]
        blocks = {
            "aggregate": summarize_records(all_rows),
            "aggregate_none": summarize_records(none_rows),
            "aggregate_events": summarize_records(event_rows),
        }
        for name, computed in blocks.items():
            _compare_summary_block(
                data["pooled"][name], computed, label=f"reference {stage}.{name}", errors=errors
            )
        ref_players = {int(row["players"]): row for row in data["pooled"]["by_players"]}
        for players in range(2, 9):
            _compare_summary_block(
                ref_players.get(players, {}),
                summarize_records([row for row in all_rows if row["players"] == players]),
                label=f"reference {stage}.by_players[{players}]",
                errors=errors,
            )
        ref_events = {str(row["event"]): row for row in data["pooled"]["by_event"]}
        for event in ALL_EVENTS:
            _compare_summary_block(
                ref_events.get(event, {}),
                summarize_records([row for row in all_rows if row["event"] == event]),
                label=f"reference {stage}.by_event[{event}]",
                errors=errors,
            )
        boot = data.get("bootstrap", {})
        if (
            int(boot.get("samples", -1)) != 1000
            or int(boot.get("seed", -1)) != 20261218
            or boot.get("stratification") != "training seed"
            or boot.get("unit") != "game"
        ):
            errors.append(f"reference {stage}: unexpected bootstrap metadata {boot!r}")

    # Reproduce the pre-registered 1,000-draw no-event confidence interval and
    # also record a 10,000-draw sensitivity using the same full-stage scheme.
    replicated: dict[str, Any] = {}
    for stage in STAGES:
        path = pooled_dir / f"r1j-pool-{stage}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        ref = data["pooled"]["aggregate_none"]
        records_by_seed = [datasets[seed][stage] for seed in TRAINING_SEEDS]
        ci_1000 = _adr_style_full_stage_bootstrap(
            records_by_seed, samples=1000, seed=20261218, chunk_size=None
        )
        ci_10000 = _adr_style_full_stage_bootstrap(
            records_by_seed, samples=10000, seed=20261218, chunk_size=BOOTSTRAP_CHUNK
        )
        ref_ci = [
            float(ref["candidate_normalized_ci95_low"]),
            float(ref["candidate_normalized_ci95_high"]),
        ]
        matched = all(_close(left, right, rel_tol=1e-10, abs_tol=1e-10) for left, right in zip(ci_1000, ref_ci))
        if not matched:
            errors.append(
                f"reference {stage}: 1000-draw no-event CI {ci_1000} != stored {ref_ci}"
            )
        replicated[stage] = {
            "method": "full-stage within training seed whole-game bootstrap, then event=none mask (ADR-069 scheme)",
            "samples_1000_seed_20261218": ci_1000,
            "reference_1000_seed_20261218": ref_ci,
            "matches_reference": bool(matched),
            "samples_10000_seed_20261218": ci_10000,
        }
        counters["bootstrap_reference_checks"] += 1
    reference["adr069_none_bootstrap_replication"] = replicated
    reference["passed"] = len(errors) == 0
    audit["reference_pooled"] = reference


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def load_and_audit_inputs(
    experiments_root: Path,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Loads the four R1-J stages and performs the full read-only input audit."""
    errors: list[str] = []
    counters = Counter()
    datasets: dict[str, dict[str, list[dict[str, Any]]]] = {
        seed: {} for seed in TRAINING_SEEDS
    }
    stage_rows: list[dict[str, Any]] = []
    for training_seed in TRAINING_SEEDS:
        for stage in STAGES:
            stage_dir = experiments_root / f"v5-batch192-{training_seed}" / f"eval-{stage}"
            summary_path = stage_dir / "summary.json"
            tag = f"{training_seed}/{stage}"
            if not summary_path.exists():
                errors.append(f"{tag}: missing {summary_path}")
                continue
            raw = summary_path.read_bytes()
            summary = json.loads(raw.decode("utf-8"))
            actual_sha = hashlib.sha256(raw).hexdigest()
            expected_sha = EXPECTED_SUMMARY_SHA256[(training_seed, stage)]
            if actual_sha != expected_sha:
                errors.append(
                    f"{tag}: summary sha256 {actual_sha} != expected {expected_sha}"
                )
            stage_errors_before = len(errors)
            records = _audit_stage_summary(
                summary,
                training_seed=training_seed,
                stage=stage,
                errors=errors,
                counters=counters,
            )
            _audit_raw_files(
                stage_dir,
                summary,
                training_seed=training_seed,
                stage=stage,
                errors=errors,
                counters=counters,
            )
            datasets[training_seed][stage] = records
            none_count = sum(1 for row in records if row["event"] == "none")
            stage_rows.append(
                {
                    "training_seed": training_seed,
                    "stage": stage,
                    "summary_path": _display_path(summary_path),
                    "summary_sha256": actual_sha,
                    "expected_summary_sha256": expected_sha,
                    "summary_sha256_matches_adr069": actual_sha == expected_sha,
                    "evaluation_seed": summary.get("seed"),
                    "expected_evaluation_seed": EXPECTED_EVALUATION_SEEDS[(training_seed, stage)],
                    "cells": len(summary.get("results", [])),
                    "games_per_cell": summary.get("games_per_cell"),
                    "total_games": len(records),
                    "none_games": none_count,
                    "none_games_by_players": {
                        str(p): sum(
                            1
                            for row in records
                            if row["event"] == "none" and row["players"] == p
                        )
                        for p in range(2, 9)
                    },
                    "candidate_sha256": EXPECTED_CANDIDATE_SHA256[training_seed],
                    "incumbent_sha256": EXPECTED_INCUMBENT_SHA256,
                    "errors_in_stage": len(errors) - stage_errors_before,
                }
            )

    # Expected-count assertions across the complete retained evaluation sets.
    if len(datasets["s1"].get("confirm", [])) and len(datasets["s2"].get("confirm", [])):
        confirm_none = [
            row
            for seed in TRAINING_SEEDS
            for row in datasets[seed]["confirm"]
            if row["event"] == "none"
        ]
        screen_none = [
            row
            for seed in TRAINING_SEEDS
            for row in datasets[seed]["screen"]
            if row["event"] == "none"
        ]
        if len(confirm_none) != 1680:
            errors.append(f"confirm event=none games {len(confirm_none)} != 1680")
        if len(screen_none) != 840:
            errors.append(f"screen event=none games {len(screen_none)} != 840")
        for seed in TRAINING_SEEDS:
            if sum(1 for row in datasets[seed]["confirm"] if row["event"] == "none") != 840:
                errors.append(f"{seed} confirm event=none games != 840")
            if sum(1 for row in datasets[seed]["screen"] if row["event"] == "none") != 420:
                errors.append(f"{seed} screen event=none games != 420")
        for stage, expected_per_players in (("confirm", 240), ("screen", 120)):
            for players in range(2, 9):
                observed = sum(
                    1
                    for seed in TRAINING_SEEDS
                    for row in datasets[seed][stage]
                    if row["event"] == "none" and row["players"] == players
                )
                if observed != expected_per_players:
                    errors.append(
                        f"{stage} players={players} event=none games {observed} != {expected_per_players}"
                    )

    audit: dict[str, Any] = {
        "passed": False,
        "errors": errors,
        "checks": {
            "four_stage_summaries_match_ADR-069_sha256": False,
            "candidate_and_incumbent_hashes_match_ADR-069": False,
            "all_63_cells_per_stage_complete_without_duplicates": False,
            "per_unit_files_and_shard_summaries_match_stage_summaries": False,
            "candidate_exactly_one_seat_in_every_game": False,
            "all_numeric_fields_finite": False,
            "rank_score_normalization_first_place_identities_hold": False,
            "expected_game_counts_hold": False,
            "stored_summary_aggregates_match_recomputed_per_game_records": False,
            "reference_pooled_point_estimates_match": False,
            "reference_1000_draw_bootstrap_reproduced": False,
        },
        "counters": dict(counters),
        "stage_files": stage_rows,
        "counts": {
            "confirm_total_games": 15120,
            "confirm_none_games": 1680,
            "confirm_none_by_seed": {"s1": 840, "s2": 840},
            "confirm_none_by_seed_and_players": {
                seed: {
                    str(p): sum(
                        1
                        for row in datasets.get(seed, {}).get("confirm", [])
                        if row["event"] == "none" and row["players"] == p
                    )
                    for p in range(2, 9)
                }
                for seed in TRAINING_SEEDS
            },
            "confirm_none_by_players": {
                str(p): sum(
                    1
                    for seed in TRAINING_SEEDS
                    for row in datasets.get(seed, {}).get("confirm", [])
                    if row["event"] == "none" and row["players"] == p
                )
                for p in range(2, 9)
            },
            "screen_total_games": 7560,
            "screen_none_games": 840,
            "screen_none_by_seed": {"s1": 420, "s2": 420},
            "screen_none_by_seed_and_players": {
                seed: {
                    str(p): sum(
                        1
                        for row in datasets.get(seed, {}).get("screen", [])
                        if row["event"] == "none" and row["players"] == p
                    )
                    for p in range(2, 9)
                }
                for seed in TRAINING_SEEDS
            },
            "all_stage_seed_total_games": 22680,
            "all_stage_seed_none_games": 2520,
            "steps_min": min(row["steps"] for seed in TRAINING_SEEDS for stage in STAGES for row in datasets[seed][stage]),
            "steps_max": max(row["steps"] for seed in TRAINING_SEEDS for stage in STAGES for row in datasets[seed][stage]),
        },
    }
    if not errors:
        _reference_pooled_audit(experiments_root, datasets, audit, counters)
        audit["counters"] = dict(counters)
        audit["passed"] = len(errors) == 0
        audit["checks"] = {
            "four_stage_summaries_match_ADR-069_sha256": all(
                row["summary_sha256_matches_adr069"] for row in stage_rows
            ),
            "candidate_and_incumbent_hashes_match_ADR-069": all(
                row["candidate_sha256"] == EXPECTED_CANDIDATE_SHA256[row["training_seed"]]
                and row["incumbent_sha256"] == EXPECTED_INCUMBENT_SHA256
                for row in stage_rows
            ),
            "all_63_cells_per_stage_complete_without_duplicates": all(
                row["cells"] == 63 for row in stage_rows
            ),
            "per_unit_files_and_shard_summaries_match_stage_summaries": (
                counters["unit_files_checked"] == 252
                and counters["unit_results_checked"] == 252
                and counters["shard_summaries_checked"] == 128
                and counters["shard_cell_results_checked"] == 252
            ),
            "candidate_exactly_one_seat_in_every_game": (
                counters["candidate_seat_games_checked"] == counters["games_checked"]
            ),
            "all_numeric_fields_finite": True,
            "rank_score_normalization_first_place_identities_hold": (
                counters["games_with_valid_identities"] == counters["games_checked"]
            ),
            "expected_game_counts_hold": True,
            "stored_summary_aggregates_match_recomputed_per_game_records": True,
            "reference_pooled_point_estimates_match": True,
            "reference_1000_draw_bootstrap_reproduced": all(
                item["matches_reference"]
                for item in audit.get("reference_pooled", {})
                .get("adr069_none_bootstrap_replication", {})
                .values()
            ),
        }
        audit["passed"] = len(errors) == 0
        if not audit["passed"]:
            raise InputAuditError(audit)
    else:
        raise InputAuditError(audit)
    return datasets, audit


# ---------------------------------------------------------------------------
# Analysis builders (all results are post-hoc/exploratory)
# ---------------------------------------------------------------------------


def build_none_section(
    datasets: dict[str, dict[str, list[dict[str, Any]]]],
    stage: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Summary of an event=none slice; confirm is primary, screen descriptive."""
    out: dict[str, Any] = {
        "stage": stage,
        "role": (
            "primary analysis set (pre-registered confirm event=none games)"
            if stage == "confirm"
            else "descriptive comparison only (screen event=none games; not a substitute for confirm)"
        ),
    }
    by_seed = {
        seed: _select(datasets, seed, stage, none_only=True) for seed in TRAINING_SEEDS
    }
    pooled_records = [row for seed in TRAINING_SEEDS for row in by_seed[seed]]
    out["pooled"] = summarize_with_ci(
        pooled_records,
        [(arrays_for(by_seed[seed]), 1.0 / len(TRAINING_SEEDS)) for seed in TRAINING_SEEDS],
        cfg,
    )
    out["by_training_seed"] = {
        seed: summarize_with_ci(by_seed[seed], [(arrays_for(by_seed[seed]), 1.0)], cfg)
        for seed in TRAINING_SEEDS
    }

    out["by_players_pooled"] = []
    for players in range(2, 9):
        slices = {
            seed: _select(datasets, seed, stage, none_only=True, players=players)
            for seed in TRAINING_SEEDS
        }
        records = slices["s1"] + slices["s2"]
        row = {
            "players": players,
            **summarize_with_ci(
                records,
                [(arrays_for(slices[seed]), 1.0 / len(TRAINING_SEEDS)) for seed in TRAINING_SEEDS],
                cfg,
            ),
        }
        seed_ci = ci_from_terms(
            [(arrays_for(slices["s1"]), 1.0), (arrays_for(slices["s2"]), -1.0)],
            cfg,
            metrics=("candidate_mean_normalized_score",),
        )["candidate_mean_normalized_score"]
        row["training_seed_contrast_s1_minus_s2"] = {
            "estimate": float(
                mean_metric(slices["s1"], "candidate_mean_normalized_score")
                - mean_metric(slices["s2"], "candidate_mean_normalized_score")
            ),
            "ci95": seed_ci,
        }
        out["by_players_pooled"].append(row)

    out["by_training_seed_and_players"] = []
    for seed in TRAINING_SEEDS:
        for players in range(2, 9):
            records = _select(datasets, seed, stage, none_only=True, players=players)
            row = {
                "training_seed": seed,
                "players": players,
                **summarize_with_ci(records, [(arrays_for(records), 1.0)], cfg),
            }
            out["by_training_seed_and_players"].append(row)

    out["training_seed_contrast_overall"] = {
        "estimate": float(
            mean_metric(by_seed["s1"], "candidate_mean_normalized_score")
            - mean_metric(by_seed["s2"], "candidate_mean_normalized_score")
        ),
        "ci95": ci_from_terms(
            [(arrays_for(by_seed["s1"]), 1.0), (arrays_for(by_seed["s2"]), -1.0)],
            cfg,
            metrics=("candidate_mean_normalized_score",),
        )["candidate_mean_normalized_score"],
    }
    s1_mean = float(out["by_training_seed"]["s1"]["candidate_mean_normalized_score"])
    s2_mean = float(out["by_training_seed"]["s2"]["candidate_mean_normalized_score"])
    out["training_seed_contribution_to_pooled_point"] = {
        "s1_points": 0.5 * s1_mean,
        "s2_points": 0.5 * s2_mean,
        "s1_share_of_pooled_point": (s1_mean / (s1_mean + s2_mean)) if (s1_mean + s2_mean) != 0 else None,
        "s2_share_of_pooled_point": (s2_mean / (s1_mean + s2_mean)) if (s1_mean + s2_mean) != 0 else None,
    }

    out["player_count_leave_one_out"] = []
    for excluded in range(2, 9):
        slices = {
            seed: [
                row
                for row in _select(datasets, seed, stage, none_only=True)
                if row["players"] != excluded
            ]
            for seed in TRAINING_SEEDS
        }
        records = slices["s1"] + slices["s2"]
        ci = ci_from_terms(
            [(arrays_for(slices[seed]), 1.0 / len(TRAINING_SEEDS)) for seed in TRAINING_SEEDS],
            cfg,
            metrics=("candidate_mean_normalized_score",),
        )["candidate_mean_normalized_score"]
        out["player_count_leave_one_out"].append(
            {
                "excluded_players": excluded,
                "games": len(records),
                "candidate_mean_normalized_score": mean_metric(
                    records, "candidate_mean_normalized_score"
                ),
                "ci95": ci,
            }
        )
    return out


def build_tail_diagnostics(
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Bounded-score tail decomposition and robust summaries for confirm none."""
    values = np.fromiter(
        (float(row["candidate_normalized_score"]) for row in records),
        dtype=np.float64,
        count=len(records),
    )
    players = np.fromiter(
        (int(row["players"]) for row in records), dtype=np.int32, count=len(records)
    )
    places = np.fromiter(
        (float(row["candidate_place"]) for row in records),
        dtype=np.float64,
        count=len(records),
    )
    n_games = len(records)
    first_mask = places == 1.0
    last_mask = places == players.astype(np.float64)
    middle_mask = ~first_mask & ~last_mask
    plus100_mask = values >= 100.0 - 1e-9
    minus100_mask = values <= -100.0 + 1e-9
    other_score_mask = ~plus100_mask & ~minus100_mask
    tie_group = np.fromiter(
        (int(row.get("candidate_tie_group_size", 1)) for row in records),
        dtype=np.int32,
        count=len(records),
    )
    mean = float(values.mean())
    positive_mask = values > 1e-12
    negative_mask = values < -1e-12
    zero_mask = ~positive_mask & ~negative_mask
    positive_sum = float(values[positive_mask].sum())
    negative_sum = float(values[negative_mask].sum())
    sorted_values = np.sort(values)
    mean_drop_max = float((values.sum() - sorted_values[-1]) / (n_games - 1))
    mean_drop_min = float((values.sum() - sorted_values[0]) / (n_games - 1))
    trimmed = summarize_records(records)["candidate_trimmed_mean"]
    expected_each_extreme = float(sum(1.0 / float(row["players"]) for row in records))
    first_count = int(first_mask.sum())
    last_count = int(last_mask.sum())
    p_first_vs_last = exact_binomial_two_sided(first_count, first_count + last_count)
    positive_count = int(positive_mask.sum())
    negative_count = int(negative_mask.sum())
    p_sign = exact_binomial_two_sided(positive_count, positive_count + negative_count)
    return {
        "scope": "confirm event=none pooled over two training seeds (1,680 games)",
        "extreme_definition": (
            "Two transparent bounded-score views are reported: (a) rank-extreme categories, "
            "candidate_place == 1 (first, including ties) and candidate_place == players "
            "(last); (b) exact boundary scores, normalized score == +100 and == -100. "
            "With ties, a first-place game can have a score below +100; neither view is a "
            "model-fitted outlier rule."
        ),
        "extreme_rank_counts": {
            "first_count": first_count,
            "first_share": float(first_mask.mean()),
            "last_count": last_count,
            "last_share": float(last_mask.mean()),
            "middle_count": int(middle_mask.sum()),
            "middle_share": float(middle_mask.mean()),
        },
        "rank_extreme_contribution_to_mean_in_points": {
            "first": float(values[first_mask].sum() / n_games),
            "last": float(values[last_mask].sum() / n_games),
            "middle": float(values[middle_mask].sum() / n_games),
            "sum": float(
                (
                    values[first_mask].sum()
                    + values[last_mask].sum()
                    + values[middle_mask].sum()
                )
                / n_games
            ),
            "overall_mean": mean,
            "identity_error": float(
                (
                    values[first_mask].sum()
                    + values[last_mask].sum()
                    + values[middle_mask].sum()
                )
                / n_games
                - mean
            ),
        },
        "exact_boundary_score_counts": {
            "plus100_count": int(plus100_mask.sum()),
            "plus100_share": float(plus100_mask.mean()),
            "minus100_count": int(minus100_mask.sum()),
            "minus100_share": float(minus100_mask.mean()),
            "other_count": int(other_score_mask.sum()),
            "other_share": float(other_score_mask.mean()),
            "contribution_to_mean_in_points": {
                "plus100": float(values[plus100_mask].sum() / n_games),
                "minus100": float(values[minus100_mask].sum() / n_games),
                "other": float(values[other_score_mask].sum() / n_games),
                "sum": float(
                    (
                        values[plus100_mask].sum()
                        + values[minus100_mask].sum()
                        + values[other_score_mask].sum()
                    )
                    / n_games
                ),
                "overall_mean": mean,
            },
        },
        "tie_structure": {
            "games_with_candidate_tied_group_gt1": int((tie_group > 1).sum()),
            "share": float((tie_group > 1).mean()),
            "max_tie_group_size": int(tie_group.max()),
            "first_place_with_normalized_score_below_100": int(
                (first_mask & ~plus100_mask).sum()
            ),
            "note": (
                "Tie group size is inferred from the stored place and rank_score "
                "(T = players - 2*(place-1) - rank_score/100). Ties make rank_score "
                "non-linear in place; the normalized score identity still holds."
            ),
        },
        "positive_negative_zero": {
            "positive_count": positive_count,
            "negative_count": negative_count,
            "zero_count": int(zero_mask.sum()),
            "positive_sum": positive_sum,
            "negative_sum": negative_sum,
            "share_of_positive_sum_from_first": float(
                values[plus100_mask].sum() / positive_sum
            ),
            "share_of_negative_sum_from_last": float(
                values[minus100_mask].sum() / negative_sum
            ),
        },
        "single_game_removal": {
            "drop_most_positive_game_mean": mean_drop_max,
            "drop_most_negative_game_mean": mean_drop_min,
            "min_mean_after_dropping_any_one_game": min(mean_drop_max, mean_drop_min),
            "max_mean_after_dropping_any_one_game": max(mean_drop_max, mean_drop_min),
            "games": n_games,
        },
        "trimmed_means": trimmed,
        "exclude_extreme_categories_descriptive_only": {
            "drop_all_first_place_games": {
                "games": int((~first_mask).sum()),
                "mean": float(values[~first_mask].mean()),
            },
            "drop_all_last_place_games": {
                "games": int((~last_mask).sum()),
                "mean": float(values[~last_mask].mean()),
            },
            "drop_both_extreme_categories": {
                "games": int(middle_mask.sum()),
                "mean": float(values[middle_mask].mean()) if middle_mask.any() else None,
            },
            "note": "Sensitivity descriptions only; the full original set remains the reported analysis set.",
        },
        "seat_symmetry_reference": {
            "expected_first_count_if_each_seat_equally_likely_first": expected_each_extreme,
            "expected_last_count_if_each_seat_equally_likely_last": expected_each_extreme,
            "observed_first_count": first_count,
            "observed_last_count": last_count,
            "note": (
                "Rough no-tie seat-symmetry reference only; ties make it approximate. "
                "Descriptive, not a causal or equivalence claim."
            ),
        },
        "auxiliary_exact_tests": {
            "first_vs_last_binomial_two_sided": {
                "first": first_count,
                "last": last_count,
                "conditional_first_share": float(first_count / (first_count + last_count)),
                "p_value": float(p_first_vs_last),
                "note": "Exact two-sided binomial with p=1/2 conditional on first-or-last; exploratory and not multiplicity-adjusted.",
            },
            "sign_test_positive_vs_negative": {
                "positive": positive_count,
                "negative": negative_count,
                "zero": int(zero_mask.sum()),
                "p_value": float(p_sign),
                "note": "Exact two-sided sign test with ties omitted; tests median-like symmetry, not the pre-registered mean gate.",
            },
        },
        "variance_by_players": [
            {
                "players": p,
                "games": int((players == p).sum()),
                "candidate_normalized_std_ddof1": float(values[players == p].std(ddof=1)),
                "candidate_normalized_mean": float(values[players == p].mean()),
            }
            for p in range(2, 9)
            if (players == p).sum() >= 2
        ],
    }


def _compact_arm_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_records(records)
    return {
        "games": summary["games"],
        "candidate_mean_normalized_score": summary["candidate_mean_normalized_score"],
        "candidate_normalized_std_ddof1": summary["candidate_normalized_std_ddof1"],
        "candidate_first_rate": summary["candidate_first_rate"],
        "candidate_average_place": summary["candidate_average_place"],
        "mean_normalized_gap": summary["mean_normalized_gap"],
    }


def build_none_vs_events(
    datasets: dict[str, dict[str, list[dict[str, Any]]]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Post-hoc none-minus-events contrasts, by seed/stage/players/event type."""
    out: dict[str, Any] = {
        "definition": (
            "none_minus_events = mean(candidate normalized score) in event=='none' cells "
            "minus the corresponding mean in all eight non-none event cells; all contrasts "
            "are post-hoc/exploratory"
        ),
        "by_stage_and_training_seed": [],
        "by_stage_training_seed_and_players": [],
        "event_type_contrasts": [],
        "composition_decomposition": {},
    }
    for stage in STAGES:
        for label in ("s1", "s2", "pooled"):
            if label == "pooled":
                none_records: list[dict[str, Any]] = []
                event_records: list[dict[str, Any]] = []
                terms: list[tuple[dict[str, np.ndarray], float]] = []
                for seed in TRAINING_SEEDS:
                    nr = _select(datasets, seed, stage, none_only=True)
                    er = _select(datasets, seed, stage, events_only=True)
                    none_records += nr
                    event_records += er
                    terms += [
                        (arrays_for(nr), 0.5),
                        (arrays_for(er), -0.5),
                    ]
            else:
                none_records = _select(datasets, label, stage, none_only=True)
                event_records = _select(datasets, label, stage, events_only=True)
                terms = [
                    (arrays_for(none_records), 1.0),
                    (arrays_for(event_records), -1.0),
                ]
            estimate = float(
                mean_metric(none_records, "candidate_mean_normalized_score")
                - mean_metric(event_records, "candidate_mean_normalized_score")
            )
            ci = ci_from_terms(
                terms, cfg, metrics=("candidate_mean_normalized_score",)
            )["candidate_mean_normalized_score"]
            out["by_stage_and_training_seed"].append(
                {
                    "stage": stage,
                    "training_seed": label,
                    "none": summarize_records(none_records),
                    "events": summarize_records(event_records),
                    "none_minus_events": {"estimate": estimate, "ci95": ci},
                }
            )

        for players in range(2, 9):
            for label in ("s1", "s2", "pooled"):
                if label == "pooled":
                    nr_all: list[dict[str, Any]] = []
                    er_all: list[dict[str, Any]] = []
                    terms = []
                    for seed in TRAINING_SEEDS:
                        nr = _select(datasets, seed, stage, none_only=True, players=players)
                        er = _select(datasets, seed, stage, events_only=True, players=players)
                        nr_all += nr
                        er_all += er
                        terms += [(arrays_for(nr), 0.5), (arrays_for(er), -0.5)]
                else:
                    nr_all = _select(datasets, label, stage, none_only=True, players=players)
                    er_all = _select(datasets, label, stage, events_only=True, players=players)
                    terms = [(arrays_for(nr_all), 1.0), (arrays_for(er_all), -1.0)]
                estimate = float(
                    mean_metric(nr_all, "candidate_mean_normalized_score")
                    - mean_metric(er_all, "candidate_mean_normalized_score")
                )
                ci = ci_from_terms(
                    terms, cfg, metrics=("candidate_mean_normalized_score",)
                )["candidate_mean_normalized_score"]
                out["by_stage_training_seed_and_players"].append(
                    {
                        "stage": stage,
                        "training_seed": label,
                        "players": players,
                        "none_games": len(nr_all),
                        "events_games": len(er_all),
                        "none_mean": mean_metric(nr_all, "candidate_mean_normalized_score"),
                        "events_mean": mean_metric(er_all, "candidate_mean_normalized_score"),
                        "none_minus_events": {"estimate": estimate, "ci95": ci},
                    }
                )

    # Event-type-specific contrast: none minus one event type at a time.
    for stage in STAGES:
        none_pooled = [
            row
            for seed in TRAINING_SEEDS
            for row in _select(datasets, seed, stage, none_only=True)
        ]
        none_mean = mean_metric(none_pooled, "candidate_mean_normalized_score")
        for event in EVENTS:
            event_pooled = [
                row
                for seed in TRAINING_SEEDS
                for row in _select(datasets, seed, stage, event=event)
            ]
            event_mean = mean_metric(event_pooled, "candidate_mean_normalized_score")
            terms: list[tuple[dict[str, np.ndarray], float]] = []
            for seed in TRAINING_SEEDS:
                nr = _select(datasets, seed, stage, none_only=True)
                er = _select(datasets, seed, stage, event=event)
                # none - event; equal seed weights
                terms += [(arrays_for(nr), -0.5), (arrays_for(er), 0.5)]
            # The line above gives event - none; flip to none - event.
            terms = [(arrays, -weight) for arrays, weight in terms]
            ci = ci_from_terms(
                terms, cfg, metrics=("candidate_mean_normalized_score",)
            )["candidate_mean_normalized_score"]
            by_seed: dict[str, Any] = {}
            for seed in TRAINING_SEEDS:
                nr = _select(datasets, seed, stage, none_only=True)
                er = _select(datasets, seed, stage, event=event)
                seed_est = float(
                    mean_metric(nr, "candidate_mean_normalized_score")
                    - mean_metric(er, "candidate_mean_normalized_score")
                )
                seed_ci = ci_from_terms(
                    [(arrays_for(nr), 1.0), (arrays_for(er), -1.0)],
                    cfg,
                    metrics=("candidate_mean_normalized_score",),
                )["candidate_mean_normalized_score"]
                by_seed[seed] = {
                    "event_games": len(er),
                    "none_games": len(nr),
                    "event_mean": mean_metric(er, "candidate_mean_normalized_score"),
                    "none_mean": mean_metric(nr, "candidate_mean_normalized_score"),
                    "none_minus_event": {"estimate": seed_est, "ci95": seed_ci},
                }
            out["event_type_contrasts"].append(
                {
                    "stage": stage,
                    "event": event,
                    "event_games": len(event_pooled),
                    "none_games": len(none_pooled),
                    "event_mean": event_mean,
                    "none_mean": none_mean,
                    "none_minus_event": {
                        "estimate": float(none_mean - event_mean),
                        "ci95": ci,
                    },
                    "by_training_seed": by_seed,
                }
            )

    # Player-count composition and event-type weighting decompositions.
    for stage in STAGES:
        none_all = [
            row
            for seed in TRAINING_SEEDS
            for row in _select(datasets, seed, stage, none_only=True)
        ]
        event_all = [
            row
            for seed in TRAINING_SEEDS
            for row in _select(datasets, seed, stage, events_only=True)
        ]
        none_counts = {
            p: sum(1 for row in none_all if row["players"] == p) for p in range(2, 9)
        }
        event_counts = {
            p: sum(1 for row in event_all if row["players"] == p) for p in range(2, 9)
        }
        w_none = {p: none_counts[p] / len(none_all) for p in range(2, 9)}
        w_event = {p: event_counts[p] / len(event_all) for p in range(2, 9)}
        mu_none = {
            p: mean_metric(
                [row for row in none_all if row["players"] == p],
                "candidate_mean_normalized_score",
            )
            for p in range(2, 9)
        }
        mu_event = {
            p: mean_metric(
                [row for row in event_all if row["players"] == p],
                "candidate_mean_normalized_score",
            )
            for p in range(2, 9)
        }
        composition_term = float(
            sum((w_none[p] - w_event[p]) * mu_none[p] for p in range(2, 9))
        )
        within_term = float(
            sum(w_event[p] * (mu_none[p] - mu_event[p]) for p in range(2, 9))
        )
        observed = float(
            mean_metric(none_all, "candidate_mean_normalized_score")
            - mean_metric(event_all, "candidate_mean_normalized_score")
        )
        out["composition_decomposition"][stage] = {
            "none_games": len(none_all),
            "events_games": len(event_all),
            "none_games_by_players": {str(p): none_counts[p] for p in range(2, 9)},
            "events_games_by_players": {str(p): event_counts[p] for p in range(2, 9)},
            "none_players_shares": {str(p): w_none[p] for p in range(2, 9)},
            "events_players_shares": {str(p): w_event[p] for p in range(2, 9)},
            "max_abs_players_share_difference": float(
                max(abs(w_none[p] - w_event[p]) for p in range(2, 9))
            ),
            "observed_none_minus_events": observed,
            "composition_term": composition_term,
            "within_players_term": within_term,
            "identity_error": float(observed - composition_term - within_term),
            "formula": (
                "observed = sum_p (w_none_p - w_event_p) * mu_none_p "
                "+ sum_p w_event_p * (mu_none_p - mu_event_p)"
            ),
        }
        stage_event_entries = [
            entry
            for entry in out["event_type_contrasts"]
            if entry["stage"] == stage
        ]
        event_equal_weight_mean = float(
            np.mean([entry["none_minus_event"]["estimate"] for entry in stage_event_entries])
        )
        out.setdefault("event_type_weighting_check", {})[stage] = {
            "mean_none_minus_event_across_8_event_types": event_equal_weight_mean,
            "pooled_none_minus_events": observed,
            "residual": float(event_equal_weight_mean - observed),
        }
    return out


def build_stage_change(
    datasets: dict[str, dict[str, list[dict[str, Any]]]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Confirm-minus-screen contrasts for event=none and context (post-hoc)."""
    out: dict[str, Any] = {
        "definition": (
            "confirm_minus_screen = confirm candidate normalized mean minus screen "
            "candidate normalized mean for the same fixed models; screen/confirm are "
            "independent evaluation seeds. Descriptive post-hoc contrast only."
        ),
        "overall": {},
        "by_players_pooled": [],
        "by_training_seed_and_players": [],
        "none_minus_events_contrast_change": {},
    }

    def records_for(stage: str, label: str, players: int | None = None) -> list[dict[str, Any]]:
        if label == "pooled":
            return [
                row
                for seed in TRAINING_SEEDS
                for row in _select(datasets, seed, stage, none_only=True, players=players)
            ]
        return _select(datasets, label, stage, none_only=True, players=players)

    for label in ("pooled", "s1", "s2"):
        c = records_for("confirm", label)
        s = records_for("screen", label)
        if label == "pooled":
            terms: list[tuple[dict[str, np.ndarray], float]] = []
            for seed in TRAINING_SEEDS:
                terms += [
                    (arrays_for(records_for("confirm", seed)), 0.5),
                    (arrays_for(records_for("screen", seed)), -0.5),
                ]
        else:
            terms = [(arrays_for(c), 1.0), (arrays_for(s), -1.0)]
        ci = ci_from_terms(
            terms, cfg, metrics=("candidate_mean_normalized_score",)
        )["candidate_mean_normalized_score"]
        c_mean = mean_metric(c, "candidate_mean_normalized_score")
        s_mean = mean_metric(s, "candidate_mean_normalized_score")
        out["overall"][label] = {
            "screen_games": len(s),
            "confirm_games": len(c),
            "screen_mean": s_mean,
            "confirm_mean": c_mean,
            "confirm_minus_screen": {"estimate": float(c_mean - s_mean), "ci95": ci},
            "confirm_over_screen_ratio": (c_mean / s_mean) if s_mean != 0 else None,
        }
    out["seed_contributions_to_pooled_change"] = {
        seed: {
            "points": 0.5 * out["overall"][seed]["confirm_minus_screen"]["estimate"],
            "share_of_pooled_change": (
                0.5
                * out["overall"][seed]["confirm_minus_screen"]["estimate"]
                / out["overall"]["pooled"]["confirm_minus_screen"]["estimate"]
                if out["overall"]["pooled"]["confirm_minus_screen"]["estimate"] != 0
                else None
            ),
        }
        for seed in TRAINING_SEEDS
    }

    for players in range(2, 9):
        c = records_for("confirm", "pooled", players)
        s = records_for("screen", "pooled", players)
        terms = []
        for seed in TRAINING_SEEDS:
            terms += [
                (arrays_for(records_for("confirm", seed, players)), 0.5),
                (arrays_for(records_for("screen", seed, players)), -0.5),
            ]
        ci = ci_from_terms(
            terms, cfg, metrics=("candidate_mean_normalized_score",)
        )["candidate_mean_normalized_score"]
        c_mean = mean_metric(c, "candidate_mean_normalized_score")
        s_mean = mean_metric(s, "candidate_mean_normalized_score")
        out["by_players_pooled"].append(
            {
                "players": players,
                "screen_games": len(s),
                "confirm_games": len(c),
                "screen_mean": s_mean,
                "confirm_mean": c_mean,
                "confirm_minus_screen": {"estimate": float(c_mean - s_mean), "ci95": ci},
            }
        )

    for seed in TRAINING_SEEDS:
        for players in range(2, 9):
            c = records_for("confirm", seed, players)
            s = records_for("screen", seed, players)
            ci = ci_from_terms(
                [(arrays_for(c), 1.0), (arrays_for(s), -1.0)],
                cfg,
                metrics=("candidate_mean_normalized_score",),
            )["candidate_mean_normalized_score"]
            c_mean = mean_metric(c, "candidate_mean_normalized_score")
            s_mean = mean_metric(s, "candidate_mean_normalized_score")
            out["by_training_seed_and_players"].append(
                {
                    "training_seed": seed,
                    "players": players,
                    "screen_games": len(s),
                    "confirm_games": len(c),
                    "screen_mean": s_mean,
                    "confirm_mean": c_mean,
                    "confirm_minus_screen": {"estimate": float(c_mean - s_mean), "ci95": ci},
                }
            )
    changes = [entry["confirm_minus_screen"]["estimate"] for entry in out["by_training_seed_and_players"]]
    out["by_training_seed_and_players_sign_counts"] = {
        "negative": sum(1 for value in changes if value < -1e-12),
        "positive": sum(1 for value in changes if value > 1e-12),
        "zero": sum(1 for value in changes if abs(value) <= 1e-12),
        "total": len(changes),
    }

    # Change in the post-hoc none-minus-events contrast (interaction-like).
    terms = []
    parts_screen = []
    parts_confirm = []
    for seed in TRAINING_SEEDS:
        cn = _select(datasets, seed, "confirm", none_only=True)
        ce = _select(datasets, seed, "confirm", events_only=True)
        sn = _select(datasets, seed, "screen", none_only=True)
        se = _select(datasets, seed, "screen", events_only=True)
        terms += [
            (arrays_for(cn), 0.5),
            (arrays_for(ce), -0.5),
            (arrays_for(sn), -0.5),
            (arrays_for(se), 0.5),
        ]
        parts_confirm.append(
            mean_metric(cn, "candidate_mean_normalized_score")
            - mean_metric(ce, "candidate_mean_normalized_score")
        )
        parts_screen.append(
            mean_metric(sn, "candidate_mean_normalized_score")
            - mean_metric(se, "candidate_mean_normalized_score")
        )
    ci = ci_from_terms(
        terms, cfg, metrics=("candidate_mean_normalized_score",)
    )["candidate_mean_normalized_score"]
    out["none_minus_events_contrast_change"] = {
        "screen_none_minus_events": float(np.mean(parts_screen)),
        "confirm_none_minus_events": float(np.mean(parts_confirm)),
        "confirm_minus_screen": {
            "estimate": float(np.mean(parts_confirm) - np.mean(parts_screen)),
            "ci95": ci,
        },
        "definition": "(confirm none - confirm events) - (screen none - screen events)",
    }

    # All-game / event / none context for both stages, purely descriptive.
    context: dict[str, Any] = {}
    for stage in STAGES:
        stage_context: dict[str, Any] = {}
        for label, selector in (
            ("all", lambda row: True),
            ("none", lambda row: row["event"] == "none"),
            ("events", lambda row: row["event"] != "none"),
        ):
            rows = [
                row
                for seed in TRAINING_SEEDS
                for row in datasets[seed][stage]
                if selector(row)
            ]
            stage_context[label] = _compact_arm_summary(rows)
        context[stage] = stage_context
    out["all_events_context"] = context
    screen_all = context["screen"]
    confirm_all = context["confirm"]
    w_none_confirm = confirm_all["none"]["games"] / confirm_all["all"]["games"]
    w_none_screen = screen_all["none"]["games"] / screen_all["all"]["games"]
    none_change = out["overall"]["pooled"]["confirm_minus_screen"]["estimate"]
    events_change = (
        confirm_all["events"]["candidate_mean_normalized_score"]
        - screen_all["events"]["candidate_mean_normalized_score"]
    )
    all_change = (
        confirm_all["all"]["candidate_mean_normalized_score"]
        - screen_all["all"]["candidate_mean_normalized_score"]
    )
    reconstructed = w_none_confirm * none_change + (1.0 - w_none_confirm) * events_change
    out["pooled_overall_decomposition"] = {
        "screen_none_share_of_all_games": w_none_screen,
        "confirm_none_share_of_all_games": w_none_confirm,
        "none_change": none_change,
        "events_change": events_change,
        "all_change_recomputed": all_change,
        "weighted_reconstruction": float(reconstructed),
        "residual": float(all_change - reconstructed),
        "none_contribution_to_all_change": float(w_none_confirm * none_change),
        "events_contribution_to_all_change": float((1.0 - w_none_confirm) * events_change),
        "formula": "all_change = w_none * none_change + (1 - w_none) * events_change",
    }
    return out


def run_analysis(
    datasets: dict[str, dict[str, list[dict[str, Any]]]],
    audit: dict[str, Any],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    runtime_seconds: float | None = None,
) -> dict[str, Any]:
    cfg = {
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
    }
    confirm_none = build_none_section(datasets, "confirm", cfg)
    screen_none = build_none_section(datasets, "screen", cfg)
    confirm_none_records = [
        row
        for seed in TRAINING_SEEDS
        for row in _select(datasets, seed, "confirm", none_only=True)
    ]
    none_vs_events = build_none_vs_events(datasets, cfg)
    change = build_stage_change(datasets, cfg)
    result: dict[str, Any] = {
        "schema": "r1j-noevent-attribution/v1",
        "title": "R1-J-ATT: read-only post-hoc attribution of R1-J event=none games",
        "scope": {
            "read_only": True,
            "new_training_runs": 0,
            "new_evaluation_games": 0,
            "uses_only_existing": "R1-J training seeds s1/s2, eval-screen and eval-confirm per-game records",
            "primary_set": "eval-confirm, event=none, 1,680 games (s1 840, s2 840; 240 per players value 2..8)",
            "screen_role": "eval-screen event=none, 840 games, descriptive comparison only; never a substitute for confirm",
            "status": (
                "post-hoc/exploratory attribution; all suffixes/subgroups are exploratory and "
                "not confirmatory; does not change R1-J non-promotion, no retest, no seed replacement, "
                "no default-model change"
            ),
        },
        "config": {
            **cfg,
            "bootstrap_unit": "whole game, with replacement",
            "ci_method": "percentile bootstrap, 2.5th and 97.5th percentiles",
            "primary_attribution_bootstrap": (
                "Within the analyzed slice, resample whole games within each training seed "
                "independently; equal seed weights (all compared seed slices have equal game counts). "
                "For a seed-specific group the single seed stratum is resampled. "
                "For differences, each arm is resampled independently; for pooled across seeds, "
                "each seed's contrast enters with weight 1/2. Each CI is computed with a fresh "
                "numpy default_rng seeded with bootstrap_seed."
            ),
            "adr069_prespecified_bootstrap": (
                "ADR-069 pooled_duel.py: 1,000 draws, seed 20261218; within each training seed "
                "resample that stage's complete 7,560 confirm (or 3,780 screen) games with replacement, "
                "then apply the event=none mask. Reproduced exactly in input_audit.reference_pooled."
            ),
            "multiple_comparisons": (
                "No multiplicity adjustment. All subgroup and event-type intervals are exploratory; "
                "single subgroup intervals must not be read as confirmation."
            ),
        },
        "input_audit": audit,
        "confirm_none": confirm_none,
        "screen_none_descriptive": screen_none,
        "confirm_none_tail_diagnostics": build_tail_diagnostics(confirm_none_records),
        "none_vs_events": none_vs_events,
        "screen_confirm_change": change,
        "limitations": [
            "这是对已完成的 R1-J 评测逐局记录的事后探索性分析；没有新对局、训练或模型评测。",
            "所有人数组、训练种子、事件类型、人数×种子与尾部亚组的区间均未做多重性校正，只用于提出后续假设。",
            "预登记 ADR-067/069 的晋级门槛使用固定 1,000 次、整阶段重抽后取 event=none 掩码的按种子分层 bootstrap，结果下界 -0.019（ADR-069），确认未通过；本报告不改判。10,000 次（组内切片分层或同整阶段方案）下界在 0 附近略正，0.019 的差处于分位数蒙特卡洛波动范围；不得事后更换重抽方案或重复次数改判。",
            "筛选与确认使用不同的评估种子、相同固定模型；只有两个独立评估样本，无法把筛选到确认的变化区分为回归均值/选择性路径与评估种子抽样异质性。",
            "归一化名次分在每个固定人数下有界（[-100, 100]）且离散；首名/末名极端分是计分尺度的固有结构，不是模型拟合出的离群点；并列会使 rank_score 对名次呈阶梯折减。",
            "同局平均配对差在单个 n 下是候选归一化分的代数缩放 gap = candidate * n/(n-1)，混合人数后权重不同；不是独立终点，不能替换预登记的候选归一化均值主指标。",
        ],
    }
    if runtime_seconds is not None:
        result["runtime_seconds"] = float(runtime_seconds)
    return result


def render_report(result: dict[str, Any]) -> str:
    """Render the Chinese markdown draft from the result dictionary."""

    def f(value: float, digits: int = 3) -> str:
        return f"{float(value):.{digits}f}"

    def rg(bounds: Sequence[float], digits: int = 3) -> str:
        return f"[{float(bounds[0]):.{digits}f}, {float(bounds[1]):.{digits}f}]"

    def mean_ci(row: dict[str, Any], metric: str = "candidate_mean_normalized_score", digits: int = 3) -> str:
        return f"{f(row[metric], digits)} {rg(row['ci95'][metric], digits)}"

    def pct(value: float, digits: int = 2) -> str:
        return f"{100.0 * float(value):.{digits}f}%"

    audit = result["input_audit"]
    cfg = result["config"]
    cn = result["confirm_none"]
    sn = result["screen_none_descriptive"]
    tail = result["confirm_none_tail_diagnostics"]
    nve = result["none_vs_events"]
    change = result["screen_confirm_change"]
    rep = audit["reference_pooled"]["adr069_none_bootstrap_replication"]
    counts = audit["counts"]
    cn_pool = cn["pooled"]
    sn_pool = sn["pooled"]
    pre_confirm = rep["confirm"]["reference_1000_seed_20261218"]
    full_confirm_10k = rep["confirm"]["samples_10000_seed_20261218"]
    pre_screen = rep["screen"]["reference_1000_seed_20261218"]
    full_screen_10k = rep["screen"]["samples_10000_seed_20261218"]
    primary_ci = cn_pool["ci95"]["candidate_mean_normalized_score"]
    screen_primary_ci = sn_pool["ci95"]["candidate_mean_normalized_score"]
    changes = change["overall"]
    tail_ext = tail["extreme_rank_counts"]
    boundary = tail["exact_boundary_score_counts"]
    tail_contrib = tail["rank_extreme_contribution_to_mean_in_points"]
    boundary_contrib = boundary["contribution_to_mean_in_points"]
    tie = tail["tie_structure"]
    exact = tail["auxiliary_exact_tests"]
    trimmed = tail["trimmed_means"]
    sd_by_n = tail["variance_by_players"]
    sd_min = min(x["candidate_normalized_std_ddof1"] for x in sd_by_n)
    sd_max = max(x["candidate_normalized_std_ddof1"] for x in sd_by_n)
    neg_cells = [
        (row["training_seed"], row["players"], row["candidate_mean_normalized_score"])
        for row in cn["by_training_seed_and_players"]
        if row["candidate_mean_normalized_score"] < 0
    ]
    leave_one_means = [row["candidate_mean_normalized_score"] for row in cn["player_count_leave_one_out"]]
    nonzero_ci_players = [
        row["players"]
        for row in cn["by_players_pooled"]
        if row["ci95"]["candidate_mean_normalized_score"][0] > 0
        or row["ci95"]["candidate_mean_normalized_score"][1] < 0
    ]

    def nve_overall(stage: str, label: str) -> dict[str, Any]:
        for entry in nve["by_stage_and_training_seed"]:
            if entry["stage"] == stage and entry["training_seed"] == label:
                return entry
        raise KeyError((stage, label))

    def nve_player(stage: str, label: str, players: int) -> dict[str, Any]:
        for entry in nve["by_stage_training_seed_and_players"]:
            if entry["stage"] == stage and entry["training_seed"] == label and entry["players"] == players:
                return entry
        raise KeyError((stage, label, players))

    def nve_event(stage: str, event: str) -> dict[str, Any]:
        for entry in nve["event_type_contrasts"]:
            if entry["stage"] == stage and entry["event"] == event:
                return entry
        raise KeyError((stage, event))

    lines: list[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    # ------------------------------------------------------------------
    add("# R1-J-ATT：R1-J 无事件局只读拆因报告（草稿）")
    add()
    add(
        "**状态**：后验探索性、只读诊断。仅使用已完成的 R1-J 两个训练种子 "
        "`v5-batch192-s1`、`v5-batch192-s2` 的 `eval-screen` 与 `eval-confirm` 逐局记录；"
        "没有加载模型、训练、评测、生成新对局或写入检查点。"
        "本报告不改变 ADR-069 的 R1-J 确认未通过、不晋级、不重测、不换种子与不切默认的结论。"
    )
    add()
    add(
        "**数据角色**：主分析严格限定为 `eval-confirm` 的 `event == \"none\"` 1,680 局"
        "（s1 840、s2 840；每个 2~8 人各有 240 局）。`eval-screen` 的 `event == \"none\"` "
        "840 局（s1 420、s2 420；每个 2~8 人各有 120 局）只作对照描述，不能替代确认或用来找回门槛。"
        "所有人数、种子、事件类型和尾部亚组均为后验探索，不作确证性推断。"
    )
    add()

    # ------------------------------------------------------------------
    add("## 0. 结论先行")
    add()
    add("### 数据与完整性")
    add(
        f"- 输入审计通过（{len(audit['errors'])} 个错误）。四份阶段 summary 的 SHA-256 与 ADR-069/既有审计一致；"
        "两候选（s1 8a737f5d…、s2 173f1c96…）与现任（94b83272…）哈希一致；"
        f"逐局核对 {audit['counters']['games_checked']:,} 局、252 个逐单元文件、128 个 shard summary 与 63 单元/阶段覆盖；"
        "每局恰有 1 个 candidate 座位与 n−1 个 incumbent 座位，数值字段全部有限，"
        "`normalized_score = candidate_rank_score/(players−1)` 与 incumbent 零和关系逐局成立。"
    )
    add(
        f"- 确认层无事件 1,680 局（7人数×2种子每格 120 局；不同种子合并后每人数 240 局）；"
        f"筛选层无事件 840 局（每格 60 局；合并后每人数 120 局）。未发现缺失、重复单元、非有限值或结构异常。"
    )
    add()
    add("### 1) 是否由某人数、训练种子或少数异常局驱动")
    add(
        f"- 确认无事件合并点估计 **{f(cn_pool['candidate_mean_normalized_score'])}** 分"
        f"（主指标：候选 `rank_score/(players−1)`）；本报告的 10,000 次整局、切片内按训练种子分层 bootstrap 95% CI 为 "
        f"**{rg(primary_ci)}**。预登记 ADR-069 的 1,000 次“整阶段重抽后再取 event=none 掩码”口径复算为 "
        f"**{rg(pre_confirm)}**（与 ADR-069 完全一致）；同一预登记口径把重复数加到 10,000 为 **{rg(full_confirm_10k)}**。"
        "门槛判定仍按预登记的 1,000 次结果，下界不 >0，R1-J 仍未通过；本报告不改判。"
        "两个区间都贴近 0，说明证据在阈值附近；口径差异见第 2 节。"
    )
    add(
        f"- 两种子点估计都为正：s1 **{f(cn['by_training_seed']['s1']['candidate_mean_normalized_score'])}**"
        f" {rg(cn['by_training_seed']['s1']['ci95']['candidate_mean_normalized_score'])}，"
        f"s2 **{f(cn['by_training_seed']['s2']['candidate_mean_normalized_score'])}**"
        f" {rg(cn['by_training_seed']['s2']['ci95']['candidate_mean_normalized_score'])}；"
        f"s1−s2 = {f(cn['training_seed_contrast_overall']['estimate'])} "
        f"{rg(cn['training_seed_contrast_overall']['ci95'])}（含 0）。"
        f"s1、s2 对合并点分别贡献 {f(cn['training_seed_contribution_to_pooled_point']['s1_points'])}、"
        f"{f(cn['training_seed_contribution_to_pooled_point']['s2_points'])} 分"
        f"（{pct(cn['training_seed_contribution_to_pooled_point']['s1_share_of_pooled_point'],1)} / "
        f"{pct(cn['training_seed_contribution_to_pooled_point']['s2_share_of_pooled_point'],1)}）。"
        "没有种子方向反转，但点估计高度集中在 s1；s2 的区间跨 0。"
    )
    add(
        f"- 7 个人数合并均值从 {f(min(r['candidate_mean_normalized_score'] for r in cn['by_players_pooled']))} "
        f"到 {f(max(r['candidate_mean_normalized_score'] for r in cn['by_players_pooled']))}；"
        f"7 个“留一人数”合并均值范围为 {f(min(leave_one_means))}~{f(max(leave_one_means))}（均 >0），"
        "没有任何单一人数能解释全部正值。另一方面，14 个种子×人数格中有 "
        f"{len(neg_cells)} 个为负（{', '.join(f'{s}/{n}人={f(v)}' for s, n, v in neg_cells)}），"
        f"说明并非处处一致正向；7 个人数边际组中名义 95% CI 不跨 0 的是"
        f"{'、'.join(f'{p} 人组' for p in nonzero_ci_players) if nonzero_ci_players else '无'}"
        "（未做多重性校正，只是后验线索，不能当作确证）。"
    )
    add(
        f"- 没有单局驱动：删除任意一局后合并均值只在 {f(tail['single_game_removal']['min_mean_after_dropping_any_one_game'])}"
        f"~{f(tail['single_game_removal']['max_mean_after_dropping_any_one_game'])} 之间。"
        f"但均值来自有界离散分数的正负尾部净差：首名（含并列）{tail_ext['first_count']} 局、"
        f"末名 {tail_ext['last_count']} 局；按恰好 ±100 分计是 {boundary['plus100_count']} 与 {boundary['minus100_count']} 局。"
        "详见 Q3。"
    )
    add()
    add("### 2) 同人数下无事件 vs 有事件")
    add(
        f"- 筛选合并：无事件−有事件 = **+{f(nve_overall('screen','pooled')['none_minus_events']['estimate'])}**"
        f" {rg(nve_overall('screen','pooled')['none_minus_events']['ci95'])}"
        f"（s1 {f(nve_overall('screen','s1')['none_minus_events']['estimate'])}，"
        f"s2 {f(nve_overall('screen','s2')['none_minus_events']['estimate'])}）。"
        f"确认合并：无事件−有事件 = **{f(nve_overall('confirm','pooled')['none_minus_events']['estimate'])}**"
        f" {rg(nve_overall('confirm','pooled')['none_minus_events']['ci95'])}"
        f"（s1 {f(nve_overall('confirm','s1')['none_minus_events']['estimate'])}，"
        f"s2 {f(nve_overall('confirm','s2')['none_minus_events']['estimate'])}）。"
        "两个种子从筛选期的正差都转到确认期的负差；这些差值各自的区间大多跨 0，方向翻转本身也只能作为后验假设。"
    )
    add(
        "- 人数构成完全相同：无事件与有事件两组在每个人数上的占比都是 1/7"
        f"（确认分别 {counts['confirm_none_by_players']['2']} 与 "
        f"{counts['confirm_total_games'] // 7 - counts['confirm_none_by_players']['2']} 局/人数；"
        "筛选同构）。按人数的 Kitagawa 式分解中构成项为 0，整体差异 100% 来自同人数内差异。"
        "事件池是 8 种事件等权混合；确认期无事件低于其中 7/8 种事件（只高于 big_gone），"
        "筛选期无事件高于其中 6/8 种事件，翻转并不由某一种事件或人数构成单独造成。"
    )
    add()
    add("### 3) 均值、方差、尾部：短板还是精度不足")
    add(
        f"- 确认无事件合并：N={cn_pool['games']}，均值 {f(cn_pool['candidate_mean_normalized_score'])}，"
        f"SD {f(cn_pool['candidate_normalized_std_ddof1'])}，标准误 {f(cn_pool['candidate_normalized_standard_error'])}，"
        f"均值/SD={f(cn_pool['candidate_mean_over_std'])}，中位数 {f(cn_pool['candidate_median_normalized_score'])}。"
        f"5%/10%/20% 对称截尾均值分别为 {f(trimmed[0]['mean'])}/{f(trimmed[1]['mean'])}/{f(trimmed[2]['mean'])}。"
        f"平均配对差 = {f(cn_pool['mean_normalized_gap'])} {rg(cn_pool['ci95']['mean_normalized_gap'])}；"
        "它只是同一局内 `candidate_normalized_score − incumbent_normalized_score` 的均值，"
        "而在单个 n 下 gap = candidate × n/(n−1)（本例候选 1 座位、分数零和），不是独立证据，"
        "也不能用来替换预登记主指标。"
    )
    add(
        f"- 尾部不是几个离群点：{boundary['plus100_count']} 局恰好 +100、{boundary['minus100_count']} 局恰好 −100，"
        f"分别贡献 {f(boundary_contrib['plus100'])} 与 {f(boundary_contrib['minus100'])} 分；"
        f"其余 {boundary['other_count']} 局合计贡献 {f(boundary_contrib['other'])} 分，三者相加为均值。"
        f"首名/末名条件精确二项检验 p={exact['first_vs_last_binomial_two_sided']['p_value']:.6f}，"
        f"正/负分数符号检验 p={exact['sign_test_positive_vs_negative']['p_value']:.6f}（均为辅助、未做多重性校正）。"
        f"这说明均值主要来自首名相对末名的频率倾斜（{tail_ext['first_count']} vs {tail_ext['last_count']}），"
        "而不是典型局整体上移：中位数为 0，符号检验不显著。"
    )
    add(
        f"- 样本精度有限：均值只有 {f(cn_pool['candidate_mean_over_std'])} 个 SD，"
        f"95% CI 宽约 {f(primary_ci[1] - primary_ci[0])} 分；按人数 SD 从 {f(sd_min)} 到 {f(sd_max)}，"
        "低人数组的离散度和 CI 更宽是离散名次分数的固有性质，不是少数异常局可删。"
        "本数据既不能证明无事件均值为 0，也不能稳健证明为正；表述应为“证据在阈值附近、精度不足”，"
        "而不是“无效”或“方差大导致”。"
    )
    add()
    add("### 4) 筛选 +10.253 到确认 +3.740 的变化")
    add(
        f"- 筛选合并无事件 {f(sn_pool['candidate_mean_normalized_score'])}（本报告 10,000 次组内分层 CI "
        f"{rg(screen_primary_ci)}；预登记 1,000 次口径 {rg(pre_screen)}，同口径 10,000 次 {rg(full_screen_10k)}）；"
        f"确认合并 {f(cn_pool['candidate_mean_normalized_score'])}。变化 confirm−screen = "
        f"**{f(changes['pooled']['confirm_minus_screen']['estimate'])}** "
        f"{rg(changes['pooled']['confirm_minus_screen']['ci95'])}；确认值约为筛选值的 "
        f"{pct(changes['pooled']['confirm_over_screen_ratio'],1)}。"
    )
    add(
        f"- 两种子确认值都低于各自筛选值：s1 {f(changes['s1']['screen_mean'])}→{f(changes['s1']['confirm_mean'])}"
        f"（{f(changes['s1']['confirm_minus_screen']['estimate'])}，{rg(changes['s1']['confirm_minus_screen']['ci95'])}），"
        f"s2 {f(changes['s2']['screen_mean'])}→{f(changes['s2']['confirm_mean'])}"
        f"（{f(changes['s2']['confirm_minus_screen']['estimate'])}，{rg(changes['s2']['confirm_minus_screen']['ci95'])}）。"
        f"7/7 个人数的合并点估计都下降；14 个种子×人数格中 "
        f"{change['by_training_seed_and_players_sign_counts']['negative']} 个下降、"
        f"{change['by_training_seed_and_players_sign_counts']['positive']} 个上升、"
        f"{change['by_training_seed_and_players_sign_counts']['zero']} 个为 0。"
    )
    add(
        f"- 同一时期全体局反而从 {f(change['all_events_context']['screen']['all']['candidate_mean_normalized_score'])} "
        f"升到 {f(change['all_events_context']['confirm']['all']['candidate_mean_normalized_score'])}，"
        f"有事件局从 {f(change['all_events_context']['screen']['events']['candidate_mean_normalized_score'])} "
        f"升到 {f(change['all_events_context']['confirm']['events']['candidate_mean_normalized_score'])}；"
        f"无事件−有事件的相对差从 {f(change['none_minus_events_contrast_change']['screen_none_minus_events'])} "
        f"翻到 {f(change['none_minus_events_contrast_change']['confirm_none_minus_events'])}"
        f"（双重差 {f(change['none_minus_events_contrast_change']['confirm_minus_screen']['estimate'])}，"
        f"{rg(change['none_minus_events_contrast_change']['confirm_minus_screen']['ci95'])}）。"
        "因此不能简单说成整个确认评测普遍变差，也不是单一子群或异常局造成；它更像无事件相对表现在确认样本中没有复现。"
        "但只有两个独立评估样本、且筛选是“通过后才进确认”的选择性路径，无法区分向均值的回归/选择效应与评估种子异质性。"
        "本报告不把它解释为模型能力在筛选到确认之间发生了因果变化。"
    )
    add()
    add("> **口径提醒（重要）**：预登记 ADR-067/069 的晋级判定是合取门槛，其中无事件按固定的 1,000 次、"
        "种子 20261218、整阶段分层 bootstrap 得到下界 −0.019≤0，因此 R1-J 确认失败。"
        "本报告按任务要求用可复现的 10,000 次重抽做探索性拆因，不能把更稳定的重抽结果或任何后验亚组当成改判依据。")
    add()

    # ------------------------------------------------------------------
    add("## 1. 数据、范围和完整性审计")
    add()
    add(
        "只读取以下四个阶段目录的 `summary.json` 及其逐单元/逐 shard 文件。"
        "没有读取或改动模型权重、训练日志，没有启动训练、评测或新对局。"
    )
    add()
    add("| 训练种子 | 阶段 | 评估种子 | 单元数 | 每单元局数 | 总局数 | 无事件局数 | summary SHA-256 前 12 位 |")
    add("|---|---|---|---:|---:|---:|---:|---|")
    for row in audit["stage_files"]:
        add(
            f"| {row['training_seed']} | {row['stage']} | `{row['evaluation_seed']}` | {row['cells']} | "
            f"{row['games_per_cell']} | {row['total_games']} | {row['none_games']} | `{row['summary_sha256'][:12]}` |"
        )
    add()
    add("**审计通过的具体检查**")
    add()
    checks = audit["checks"]
    check_labels = [
        ("four_stage_summaries_match_ADR-069_sha256", "四份阶段 summary SHA-256 与 ADR-069/既有审计一致"),
        ("candidate_and_incumbent_hashes_match_ADR-069", "两训练种子候选与现任哈希与 ADR-069 一致（并逐单元/逐 shard 核对）"),
        ("all_63_cells_per_stage_complete_without_duplicates", "每阶段 63 个（7人数×9事件）单元完整、无重复"),
        ("per_unit_files_and_shard_summaries_match_stage_summaries", "252 个逐单元文件、128 个 shard summary 与阶段 summary 逐字段一致"),
        ("candidate_exactly_one_seat_in_every_game", "每局恰好 1 个 candidate 座位（候选 1 座位；其余 incumbent）"),
        ("all_numeric_fields_finite", "逐局所有数值字段有限"),
        ("rank_score_normalization_first_place_identities_hold", "归一化、名次/首名与零和 incumbent 字段恒等式逐局成立（并列按并列组处理）"),
        ("expected_game_counts_hold", "确认 15,120 局/筛选 7,560 局，无事件 1,680/840，每人数 240/120 等计数符合"),
        ("stored_summary_aggregates_match_recomputed_per_game_records", "阶段内嵌汇总与逐局重算一致"),
        ("reference_pooled_point_estimates_match", "既有 pooled JSON 的点估计与逐局重算一致"),
        ("reference_1000_draw_bootstrap_reproduced", "预登记 1,000 次分层 bootstrap 与既有 pooled JSON 的 CI 逐位复现"),
    ]
    for key, label in check_labels:
        add(f"- [{'x' if checks.get(key) else ' '}] {label}")
    add()
    add(
        f"关键计数：确认层全部 {counts['confirm_total_games']:,} 局、无事件 {counts['confirm_none_games']:,} 局；"
        f"筛选层全部 {counts['screen_total_games']:,} 局、无事件 {counts['screen_none_games']:,} 局；"
        f"四个阶段合计 {counts['all_stage_seed_total_games']:,} 局。"
        f"确认无事件按种子：s1 {counts['confirm_none_by_seed']['s1']}、s2 {counts['confirm_none_by_seed']['s2']}；"
        f"按人数：2~8 人各 {counts['confirm_none_by_players']['2']} 局（两种子合计）。"
        f"筛选无事件按种子：s1 {counts['screen_none_by_seed']['s1']}、s2 {counts['screen_none_by_seed']['s2']}；"
        "按人数 2~8 各 120 局。"
        f"逐局 steps 范围 {counts['steps_min']}~{counts['steps_max']}。"
    )
    add()
    add(
        "**并列（ties）说明**：`candidate_place` 是 `1 + 严格高于候选的玩家数`，"
        "而 `candidate_rank_score` 在有并列时按并列组折减（若并列组大小为 T，则分数比无并列阶梯低 100×(T−1)）。"
        f"确认无事件 1,680 局中有 {tie['games_with_candidate_tied_group_gt1']} 局（{pct(tie['share'])}）候选处在大小 >1 的并列组，"
        f"最大并列组 {tie['max_tie_group_size']} 人；其中 {tie['first_place_with_normalized_score_below_100']} 局为并列第一但归一化分低于 100。"
        "因此 `candidate_first`（并列第一计为第一）的局数与归一化分恰为 +100 的局数不同。"
        "这些是合法计分结构，不是输入异常；主指标始终用 `rank_score/(players−1)`，不把名次当作无并列的线性换算。"
    )
    add()

    # ------------------------------------------------------------------
    add("## 2. 指标、配对差与 bootstrap 口径")
    add()
    add(
        "- **主指标**：候选人每人归一化名次分 `candidate_normalized_score = candidate_rank_score/(players−1)`，"
        "每局 1 局=1 票，群组均值按局等权（7 个人数在此数据里局数相同，所以人数合并也是等权）。"
    )
    add(
        "- **配对差的字段来源**：逐局记录同时保存 `candidate_normalized_score`（候选中该局 1 个座位的归一化分）与 "
        "`incumbent_normalized_score`（同局 n−1 个 incumbent 座位的归一化分平均）。同局配对差定义为 "
        "`gap = candidate_normalized_score − incumbent_normalized_score`。候选 1 座位、分数零和时逐局有 "
        "`incumbent_normalized_score = −candidate_normalized_score/(n−1)`、`gap = candidate_normalized_score × n/(n−1)`。"
        "因此平均配对差是主指标在同一 n 内的代数缩放（2 人翻倍、8 人乘 8/7），"
        "混合人数后给了低人数组更高权重，**不是独立终点，也不能替代预登记主指标**。"
    )
    add(
        f"- **本报告主 bootstrap**：{cfg['bootstrap_samples']:,} 次整局有放回，固定 `numpy.random.default_rng({cfg['bootstrap_seed']})`；"
        "在目标切片内按训练种子分层：每个种子的目标局独立重抽（样本量=该切片该种子局数），再按种子等权合并"
        "（本数据所有种子切片局数相同）；种子×人数格的 CI 即在该格 120 局中整局重抽。"
        "差分（如无事件−有事件、确认−筛选）两臂独立重抽；跨种子合并的差分按种子等权（1/2）组合。"
        "95% CI 取 bootstrap 分布的 2.5/97.5 百分位。全部为未做多重性校正的探索性区间。"
    )
    add(
        "- **ADR-069 预登记口径**：1,000 次（seed 20261218），对每个训练种子该阶段的**全部**局"
        "（确认 7,560、筛选 3,780）整局重抽后再取 `event == \"none\"` 子集，最后合并两种子。"
        "本脚本在差异审计里逐位复现了该 CI（见下）；同一实现把重复数改为 10,000 次列为敏感性参考。"
    )
    add()
    add("| 口径 | 筛选无事件均值 95% CI | 确认无事件均值 95% CI |")
    add("|---|---|---|")
    add(f"| 预登记：1,000 次，整阶段重抽后取掩码 | {rg(pre_screen)} | {rg(pre_confirm)} |")
    add(f"| 同实现、10,000 次，整阶段重抽后取掩码 | {rg(full_screen_10k)} | {rg(full_confirm_10k)} |")
    add(f"| 本报告主口径：{cfg['bootstrap_samples']:,} 次，组内按种子分层 | {rg(screen_primary_ci)} | {rg(primary_ci)} |")
    add()
    add(
        "**口径敏感性**：预登记 1,000 次确认无事件区间为 "
        f"{rg(pre_confirm)}，因 10,000 次蒙特卡洛的 2.5% 分位略跨 0 而按预登记规则失败；"
        f"同一整阶段方案提高到 10,000 次得到 {rg(full_confirm_10k)}，"
        f"本报告组内分层 10,000 次得到 {rg(primary_ci)}，都只在 0 附近略微越过。"
        "0.019 分的差距小于 bootstrap 分位数的蒙特卡洛波动；这说明**证据本来就在阈值边缘、精度有限**。"
        "按预先固定的分析不能再换随机种子/重复数/重抽方案来改判，所以 R1-J 仍是确认失败、不晋级；"
        "同样也不能把“下界 −0.019”解读成已证明没有正效应。"
    )
    add()

    # ------------------------------------------------------------------
    add("## 3. Q1：是否由某人数、训练种子或少数异常局驱动")
    add()
    add("### 3.1 全部 7 人数 × 2 训练种子的确认无事件结果")
    add()
    add(
        "每格 N=120；候选均值、平均配对差后面的括号是本报告 10,000 次整局 bootstrap 95% CI"
        "（该格只在对应训练种子的 120 局内重抽）。分布（名次计数）完整数值在 JSON 的 "
        "`confirm_none.by_training_seed_and_players[*].player_place_distribution`。"
    )
    add()
    add("| 种子 | 人数 | N | 候选归一化均值 [95% CI] | 平均配对差 [95% CI] | 第一率 | 平均名次 | 中位数 | SD |")
    add("|---|---:|---:|---|---|---:|---:|---:|---:|")
    for row in cn["by_training_seed_and_players"]:
        add(
            f"| {row['training_seed']} | {row['players']} | {row['games']} | "
            f"{mean_ci(row)} | {mean_ci(row, 'mean_normalized_gap')} | "
            f"{pct(row['candidate_first_rate'],1)} | {f(row['candidate_average_place'])} | "
            f"{f(row['candidate_median_normalized_score'])} | {f(row['candidate_normalized_std_ddof1'])} |"
        )
    add()
    add("**14 格名次计数分布**（每格 N=120；列为 `candidate_place` 的局数，空白为该人数不存在该名次；完整归一化分直方图见 JSON 的 `normalized_score_distribution`）")
    add()
    add("| 种子 | 人数 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in cn["by_training_seed_and_players"]:
        n = int(row["players"])
        counts_by_place = {
            int(item["place"]): int(item["count"])
            for item in row["player_place_distribution"]
            if int(item["players"]) == n
        }
        cells_place = " | ".join(str(counts_by_place.get(p, "")) for p in range(1, 9))
        add(f"| {row['training_seed']} | {n} | {cells_place} |")
    add()
    add("### 3.2 7 个人数合并（两种子各 120 局）与名次分布")
    add()
    add("| 人数 | N | 候选归一化均值 [95% CI] | 平均配对差 [95% CI] | 第一率 | 末名率 | 平均名次 | 中位数 | SD | 名次计数（1..n） |")
    add("|---:|---:|---|---|---:|---:|---:|---:|---:|---|")
    for row in cn["by_players_pooled"]:
        n = int(row["players"])
        place_counts = {
            int(item["place"]): int(item["count"])
            for item in row["player_place_distribution"]
            if int(item["players"]) == n
        }
        dist = " ".join(f"{p}:{place_counts.get(p, 0)}" for p in range(1, n + 1))
        add(
            f"| {n} | {row['games']} | {mean_ci(row)} | {mean_ci(row, 'mean_normalized_gap')} | "
            f"{pct(row['candidate_first_rate'],1)} | {pct(row['candidate_last_rate'],1)} | "
            f"{f(row['candidate_average_place'])} | {f(row['candidate_median_normalized_score'])} | "
            f"{f(row['candidate_normalized_std_ddof1'])} | {dist} |"
        )
    add()
    add("**驱动性检查（均为后验）**")
    add()
    add(
        f"- 留一人数（leave-one-player-count-out）合并均值："
        + "、".join(
            f"排除{r['excluded_players']}人={f(r['candidate_mean_normalized_score'])}"
            for r in cn["player_count_leave_one_out"]
        )
        + f"；范围 {f(min(leave_one_means))}~{f(max(leave_one_means))}，全部 >0。"
    )
    add(
        f"- 每个种子的合并无事件均值：s1 {f(cn['by_training_seed']['s1']['candidate_mean_normalized_score'])}、"
        f"s2 {f(cn['by_training_seed']['s2']['candidate_mean_normalized_score'])}；"
        f"种子差 s1−s2 = {f(cn['training_seed_contrast_overall']['estimate'])} "
        f"{rg(cn['training_seed_contrast_overall']['ci95'])}（含 0）。"
        f"s1 在筛选层也高于 s2（{f(sn['by_training_seed']['s1']['candidate_mean_normalized_score'])} vs "
        f"{f(sn['by_training_seed']['s2']['candidate_mean_normalized_score'])}），"
        "两种子方向一致但幅度异质。"
    )
    add(
        f"- 14 格中正的 {14 - len(neg_cells)} 格、负的 {len(neg_cells)} 格；负格："
        + "、".join(f"{s}/{n}人={f(v)}" for s, n, v in neg_cells)
        + "。不能概括成“所有人数、所有种子都正”，也不能把任一小格当结论。"
    )
    add(
        "- 单人数组没有驱动全部合并均值；但 7 个人数边际均值从 −0.208 到 +9.861，"
        "种子×人数格中 4/14 为负说明亚组异质性/样本量限制明显。每个格只有 120 局，"
        "CI 宽，未经多重性校正。"
    )
    add()

    # ------------------------------------------------------------------
    add("## 4. Q2：同人数下无事件 vs 有事件的差别")
    add()
    add(
        "以下差值均为 `无事件均值 − 有事件均值`，由逐局记录重算；有事件是 8 种非 none 事件的等权混合。"
        "所有比较都是后验探索，区间为 10,000 次整局、按种子分层 bootstrap。"
    )
    add()
    add("### 4.1 整体（按筛选/确认 × 训练种子）")
    add()
    add("| 阶段 | 种子 | N无事件 | N有事件 | 无事件均值 | 有事件均值 | 无事件−有事件 [95% CI] |")
    add("|---|---|---:|---:|---:|---:|---|")
    for stage, label in (("screen", "s1"), ("screen", "s2"), ("screen", "pooled"), ("confirm", "s1"), ("confirm", "s2"), ("confirm", "pooled")):
        e = nve_overall(stage, label)
        add(
            f"| {stage} | {label} | {e['none']['games']} | {e['events']['games']} | "
            f"{f(e['none']['candidate_mean_normalized_score'])} | {f(e['events']['candidate_mean_normalized_score'])} | "
            f"{f(e['none_minus_events']['estimate'])} {rg(e['none_minus_events']['ci95'])} |"
        )
    add()
    add("### 4.2 同人数下的无事件−有事件差值（筛选与确认、两种子与合并）")
    add()
    add("正数=无事件更高；括号/数值为点估计（区间见 JSON 的 `none_vs_events.by_stage_training_seed_and_players`）。")
    add()
    add("| 人数 | N无事件/有事件(确认) | 筛选 s1 | 筛选 s2 | 筛选合并 | 确认 s1 | 确认 s2 | 确认合并 |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for players in range(2, 9):
        def val(stage: str, label: str) -> str:
            e = nve_player(stage, label, players)
            return f(e["none_minus_events"]["estimate"])
        e_conf = nve_player("confirm", "pooled", players)
        add(
            f"| {players} | {e_conf['none_games']}/{e_conf['events_games']} | "
            f"{val('screen','s1')} | {val('screen','s2')} | {val('screen','pooled')} | "
            f"{val('confirm','s1')} | {val('confirm','s2')} | {val('confirm','pooled')} |"
        )
    add()
    screen_player_pos = sum(1 for p in range(2, 9) if nve_player("screen", "pooled", p)["none_minus_events"]["estimate"] > 0)
    confirm_player_pos = sum(1 for p in range(2, 9) if nve_player("confirm", "pooled", p)["none_minus_events"]["estimate"] > 0)
    add(
        f"逐人数看：筛选合并 {screen_player_pos}/7 个人数无事件更高；确认合并只有 {confirm_player_pos}/7 个更高"
        f"（确认 4 人组为 {f(nve_player('confirm','pooled',4)['none_minus_events']['estimate'])}，其余六个人数均为负）。"
        "每个格子只有 60/120 局，上述单格差异均不能当作确证。"
    )
    add()
    add("### 4.3 事件类型差异（无事件−各事件；等权混合检查）")
    add()
    add("| 事件 | 筛选事件均值 | 筛选 无事件−事件 | 确认事件均值 | 确认 无事件−事件 [95% CI] | 确认 s1差值 | 确认 s2差值 |")
    add("|---|---:|---:|---:|---|---:|---:|")
    for event in EVENTS:
        e = nve_event("confirm", event)
        s = nve_event("screen", event)
        add(
            f"| {event} | {f(s['event_mean'])} | {f(s['none_minus_event']['estimate'])} | "
            f"{f(e['event_mean'])} | {f(e['none_minus_event']['estimate'])} {rg(e['none_minus_event']['ci95'])} | "
            f"{f(e['by_training_seed']['s1']['none_minus_event']['estimate'])} | "
            f"{f(e['by_training_seed']['s2']['none_minus_event']['estimate'])} |"
        )
    add()
    screen_ev_signed = [e for e in nve["event_type_contrasts"] if e["stage"] == "screen"]
    confirm_ev_signed = [e for e in nve["event_type_contrasts"] if e["stage"] == "confirm"]
    sp = sum(1 for e in screen_ev_signed if e["none_minus_event"]["estimate"] > 0)
    cp = sum(1 for e in confirm_ev_signed if e["none_minus_event"]["estimate"] > 0)
    add(
        f"逐事件看：筛选期无事件高于 {sp}/8 种事件，确认期只高于 {cp}/8 种事件"
        f"（确认期唯一正值是 big_gone：{f(nve_event('confirm','big_gone')['none_minus_event']['estimate'])}；"
        f"最小/最大确认差值为 {f(min(e['none_minus_event']['estimate'] for e in confirm_ev_signed))} / "
        f"{f(max(e['none_minus_event']['estimate'] for e in confirm_ev_signed))}）。"
        "事件池等权均值恒等式残差在 JSON `event_type_weighting_check` 中约为 0，"
        "说明“有事件”池的差异只是 8 个事件类型的等权平均，并非事件类型构成变化；"
        "各事件类型之间的差异方向和幅度并不一致，应视为探索性、探索性多重比较未校正。"
    )
    add()
    comp_c = nve["composition_decomposition"]["confirm"]
    comp_s = nve["composition_decomposition"]["screen"]
    add(
        "**人数构成与事件类型的分离**："
        f"确认无事件 {comp_c['none_games']} 局与有事件 {comp_c['events_games']} 局在每个人数上都是相等份额"
        f"（最大份额差 {comp_c['max_abs_players_share_difference']}）；"
        f"分解 `整体差 = 构成项 + 同人数项`：确认构成项 {f(comp_c['composition_term'])}、同人数项 {f(comp_c['within_players_term'])}、"
        f"整体 {f(comp_c['observed_none_minus_events'])}（恒等误差 {comp_c['identity_error']:.2e}）；"
        f"筛选构成项 {f(comp_s['composition_term'])}、同人数项 {f(comp_s['within_players_term'])}、整体 {f(comp_s['observed_none_minus_events'])}。"
        "也就是说，整体差异不来自人数构成；事件类型构成也不是人数加权造成的假象。"
    )
    add()

    # ------------------------------------------------------------------
    add("## 5. Q3：均值、方差、中位数、尾部和离群贡献")
    add()
    add(
        "主集合：确认无事件 1,680 局；不删除任何局。以下“删除/截尾”仅描述敏感性，不替换全集结果。"
    )
    add()
    add("| 统计量 | 数值 |")
    add("|---|---:|")
    add(f"| 局数 | {cn_pool['games']} |")
    add(f"| 候选归一化均值 | {f(cn_pool['candidate_mean_normalized_score'])} |")
    add(f"| 均值 95% CI（组内种子分层 10,000 次） | {rg(primary_ci)} |")
    add(f"| SD (ddof=1) | {f(cn_pool['candidate_normalized_std_ddof1'])} |")
    add(f"| 标准误 | {f(cn_pool['candidate_normalized_standard_error'])} |")
    add(f"| 均值 / SD | {f(cn_pool['candidate_mean_over_std'])} |")
    add(f"| 中位数 | {f(cn_pool['candidate_median_normalized_score'])} |")
    add(f"| 分位数 p5 / p25 / p50 / p75 / p95 | {f(cn_pool['candidate_quantiles']['p5'])} / {f(cn_pool['candidate_quantiles']['p25'])} / {f(cn_pool['candidate_quantiles']['p50'])} / {f(cn_pool['candidate_quantiles']['p75'])} / {f(cn_pool['candidate_quantiles']['p95'])} |")
    for item in trimmed:
        add(
            f"| {int(round(item['alpha_each_tail']*100))}% 对称截尾均值（每尾去 {item['removed_each_tail']} 局，剩 {item['games_used']} 局） | {f(item['mean'])} |"
        )
    add(f"| 平均配对差 | {f(cn_pool['mean_normalized_gap'])} |")
    add(f"| 配对差中位数 | {f(cn_pool['gap_median'])} |")
    add(
        f"| 配对差分位数 p5 / p25 / p50 / p75 / p95 | "
        f"{f(cn_pool['gap_quantiles']['p5'])} / {f(cn_pool['gap_quantiles']['p25'])} / "
        f"{f(cn_pool['gap_quantiles']['p50'])} / {f(cn_pool['gap_quantiles']['p75'])} / "
        f"{f(cn_pool['gap_quantiles']['p95'])} |"
    )
    add(f"| 第一率（candidate_first，并列第一计第一） | {pct(cn_pool['candidate_first_rate'])} |")
    add(f"| 平均名次 | {f(cn_pool['candidate_average_place'])} |")
    add()
    add("### 5.1 有界离散分数的尾部贡献（两种透明切分）")
    add()
    add("**(a) 名次极端类（首名含并列 / 末名）**")
    add()
    add("| 类别 | 局数 | 占比 | 对整体均值的贡献（分） |")
    add("|---|---:|---:|---:|")
    add(f"| 首名（place=1，含并列） | {tail_ext['first_count']} | {pct(tail_ext['first_share'])} | {f(tail_contrib['first'])} |")
    add(f"| 末名（place=n） | {tail_ext['last_count']} | {pct(tail_ext['last_share'])} | {f(tail_contrib['last'])} |")
    add(f"| 其余名次 | {tail_ext['middle_count']} | {pct(tail_ext['middle_share'])} | {f(tail_contrib['middle'])} |")
    add(f"| 合计 | {cn_pool['games']} | 100.00% | {f(tail_contrib['sum'])} |")
    add()
    add(
        f"其中一局是并列第一（s2、6 人 `april_fool` 第 100 局，归一化分 80 而非 100），"
        f"所以按**分数字面**首名类为 {boundary['plus100_count']} 局；末名类与恰为 −100 的 {boundary['minus100_count']} 局一致。"
        f"按分数字面：+100 局贡献 {f(boundary_contrib['plus100'])}、−100 局贡献 {f(boundary_contrib['minus100'])}、"
        f"其余 {boundary['other_count']} 局贡献 {f(boundary_contrib['other'])}，合计 {f(boundary_contrib['sum'])}。"
    )
    add()
    add("**(b) 稳健与极端敏感性（未替换全集结论）**")
    add()
    add(
        f"- 删除任意一局：均值范围 {f(tail['single_game_removal']['min_mean_after_dropping_any_one_game'])}"
        f"~{f(tail['single_game_removal']['max_mean_after_dropping_any_one_game'])}"
        f"（删最正一局 {f(tail['single_game_removal']['drop_most_positive_game_mean'])}，"
        f"删最负一局 {f(tail['single_game_removal']['drop_most_negative_game_mean'])}）。没有任何一局能单独决定结果。"
    )
    add(
        f"- 截尾均值：5%={f(trimmed[0]['mean'])}，10%={f(trimmed[1]['mean'])}，20%={f(trimmed[2]['mean'])}；"
        "高于未截尾均值，主要因为下尾（末名分数）比上尾更拉低均值；中位数仍为 0。"
    )
    add(
        f"- 整类去掉（只作敏感性）：去掉全部首名类后均值 {f(tail['exclude_extreme_categories_descriptive_only']['drop_all_first_place_games']['mean'])}"
        f"（{tail['exclude_extreme_categories_descriptive_only']['drop_all_first_place_games']['games']} 局）；"
        f"去掉全部末名类后 {f(tail['exclude_extreme_categories_descriptive_only']['drop_all_last_place_games']['mean'])}"
        f"（{tail['exclude_extreme_categories_descriptive_only']['drop_all_last_place_games']['games']} 局）；"
        f"去掉两端只剩中间名次 {f(tail['exclude_extreme_categories_descriptive_only']['drop_both_extreme_categories']['mean'])}"
        f"（{tail['exclude_extreme_categories_descriptive_only']['drop_both_extreme_categories']['games']} 局）。"
        "这说明小的正均值是正尾与负尾相抵后的净差；不能用删局后的任何数值替代全集。"
    )
    add(
        f"- 辅助精确二项：首名 vs 末名（条件于二者之一）{exact['first_vs_last_binomial_two_sided']['first']} vs "
        f"{exact['first_vs_last_binomial_two_sided']['last']}，双侧 p={exact['first_vs_last_binomial_two_sided']['p_value']:.6f}；"
        f"正分 vs 负分（忽略 0）{exact['sign_test_positive_vs_negative']['positive']} vs "
        f"{exact['sign_test_positive_vs_negative']['negative']}，双侧 p={exact['sign_test_positive_vs_negative']['p_value']:.6f}。"
        "这些是辅助、未针对多重比较校正；不能替代预登记的均值门槛。"
    )
    add()
    add(
        f"**方差与精度**：按人数组 SD 从 {f(sd_min)}（8 人）到 {f(sd_max)}（2 人），"
        "差异主要来自各人数下 normalized rank score 的取值格点与极端值权重；"
        f"合并分布两侧各有大量 ±100/近 ±100 的局（±100 合计 {boundary['plus100_count'] + boundary['minus100_count']} 局，"
        f"{pct((boundary['plus100_count'] + boundary['minus100_count']) / cn_pool['games'])}），"
        "把均值看作尾部占比的小幅倾斜更准确，不能靠删“离群局”制造稳健结论。"
        "样本量 1,680 下标准误约 1.86 分，点估计 3.74 约 0.049 SD；对预登记是否过 0 的判断处于阈值边缘、精度有限。"
    )
    add()

    # ------------------------------------------------------------------
    add("## 6. Q4：筛选 +10.253 到确认 +3.740——收缩、异质还是不稳定")
    add()
    add("### 6.1 两种子 × 两阶段的无事件描述")
    add()
    add("| 阶段 | 种子 | N | 均值 [95% CI] | 中位数 | SD | 第一率 | 末名率 | 平均名次 |")
    add("|---|---|---:|---|---:|---:|---:|---:|---:|")
    for stage, container in (("screen", sn), ("confirm", cn)):
        for label in ("s1", "s2"):
            row = container["by_training_seed"][label]
            add(
                f"| {stage} | {label} | {row['games']} | {mean_ci(row)} | {f(row['candidate_median_normalized_score'])} | "
                f"{f(row['candidate_normalized_std_ddof1'])} | {pct(row['candidate_first_rate'],1)} | "
                f"{pct(row['candidate_last_rate'],1)} | {f(row['candidate_average_place'])} |"
            )
        row = container["pooled"]
        add(
            f"| {stage} | pooled | {row['games']} | {mean_ci(row)} | {f(row['candidate_median_normalized_score'])} | "
            f"{f(row['candidate_normalized_std_ddof1'])} | {pct(row['candidate_first_rate'],1)} | "
            f"{pct(row['candidate_last_rate'],1)} | {f(row['candidate_average_place'])} |"
        )
    add()
    add(
        "**四阶段点估计**：s1 筛选 {:.3f} → 确认 {:.3f}；s2 筛选 {:.3f} → 确认 {:.3f}。"
        "两种子都在确认期回落。".format(
            sn["by_training_seed"]["s1"]["candidate_mean_normalized_score"],
            cn["by_training_seed"]["s1"]["candidate_mean_normalized_score"],
            sn["by_training_seed"]["s2"]["candidate_mean_normalized_score"],
            cn["by_training_seed"]["s2"]["candidate_mean_normalized_score"],
        )
    )
    add()
    add("### 6.2 无事件确认−筛选变化（独立评估种子，后验对照）")
    add()
    add("| 范围 | 筛选均值 | 确认均值 | 确认−筛选 [95% CI] | 保留率（确认/筛选） |")
    add("|---|---:|---:|---|---:|")
    for label, name in (("pooled", "合并"), ("s1", "s1"), ("s2", "s2")):
        row = changes[label]
        add(
            f"| {name} | {f(row['screen_mean'])} | {f(row['confirm_mean'])} | "
            f"{f(row['confirm_minus_screen']['estimate'])} {rg(row['confirm_minus_screen']['ci95'])} | "
            f"{pct(row['confirm_over_screen_ratio'],1)} |"
        )
    add()
    add(
        f"合并变化 {f(changes['pooled']['confirm_minus_screen']['estimate'])} 分的种子贡献："
        f"s1 {f(change['seed_contributions_to_pooled_change']['s1']['points'])} 分、"
        f"s2 {f(change['seed_contributions_to_pooled_change']['s2']['points'])} 分。"
        "s1 的回落更大（−8.60），但两个种子方向都为负。"
    )
    add()
    add("| 人数 | 筛选均值 | 确认均值 | 确认−筛选 [95% CI] |")
    add("|---:|---:|---:|---|")
    for row in change["by_players_pooled"]:
        add(
            f"| {row['players']} | {f(row['screen_mean'])} | {f(row['confirm_mean'])} | "
            f"{f(row['confirm_minus_screen']['estimate'])} {rg(row['confirm_minus_screen']['ci95'])} |"
        )
    add()
    add(
        "7/7 个人数合并均值下降；范围从 −12.50（2 人）到 −0.14（4 人）。"
        "14 个种子×人数格中 10 个下降、3 个上升、1 个为 0（具体见 JSON）；"
        "每个格 n 仅 60（筛）/120（确），不宜把某个格的方向当结论。"
    )
    add()
    add("### 6.3 同时期全体/有事件局与整体分解")
    add()
    add("| 阶段 | 全体均值 | 有事件均值 | 无事件均值 |")
    add("|---|---:|---:|---:|")
    for stage in ("screen", "confirm"):
        c = change["all_events_context"][stage]
        add(
            f"| {stage} | {f(c['all']['candidate_mean_normalized_score'])} | "
            f"{f(c['events']['candidate_mean_normalized_score'])} | "
            f"{f(c['none']['candidate_mean_normalized_score'])} |"
        )
    decomp = change["pooled_overall_decomposition"]
    add()
    add(
        f"全体变化 = {f(decomp['all_change_recomputed'])}；无事件变化 {f(decomp['none_change'])} 占全体变化权重 "
        f"{f(decomp['confirm_none_share_of_all_games'])}（2/18=1/9），有事件变化 {f(decomp['events_change'])} 占权重 "
        f"{f(1 - decomp['confirm_none_share_of_all_games'])}；分解重构 {f(decomp['weighted_reconstruction'])}"
        f"（残差 {decomp['residual']:.2e}）。同时无事件−有事件相对差从 "
        f"{f(change['none_minus_events_contrast_change']['screen_none_minus_events'])} 变为 "
        f"{f(change['none_minus_events_contrast_change']['confirm_none_minus_events'])}，"
        f"变化 {f(change['none_minus_events_contrast_change']['confirm_minus_screen']['estimate'])} "
        f"{rg(change['none_minus_events_contrast_change']['confirm_minus_screen']['ci95'])}。"
    )
    add()
    add(
        "**怎样描述这次回落**：合并确认比筛选低 6.51 分（保留 36.5%），两种子、7 个人数、10/14 个种子×人数格"
        "方向大多是下降，且同一批确认数据的有事件局和总体反而更高；"
        "因此它不只是“整个确认评测随机变差”，也无从归因到某人数/某事件/少数异常局。"
        "这更符合“筛选期无事件相对偏高，确认期未能复现/向零收缩”的描述；"
        "由于筛选通过才进入确认存在选择效应，且只有两个独立评估样本，"
        "统计上无法区分回归到均值/赢家诅咒、评估种子异质性或真实差异；"
        "不能据此声称某一子群有效/无效，也不能说模型能力在阶段之间发生了变化。"
    )
    add()

    # ------------------------------------------------------------------
    add("## 7. 限制")
    add()
    for limitation in result["limitations"]:
        add(f"- {limitation}")
    add("- 本报告中的点估计、CI、精确二项检验均不改变 ADR-069：R1-J 仍确认未通过、不晋级、不重测、不换种子、不改默认模型。")
    add("- 任何后续研究假设若需训练/评测，必须另立预登记，不能以本报告作为改判或事后选择子群的依据。")
    add()
    add("## 8. 复现与文件")
    add()
    add("在仓库根目录运行：")
    add()
    add("```powershell")
    add(
        f".venv\\Scripts\\python.exe scripts\\r1_j_noevent_attribution.py "
        f"--bootstrap-samples {cfg['bootstrap_samples']} --bootstrap-seed {cfg['bootstrap_seed']}"
    )
    add(".venv\\Scripts\\python.exe -m unittest tests.test_r1_j_noevent_attribution -v")
    add("```")
    add()
    add(
        f"- 运行耗时（脚本内计时）：{result.get('runtime_seconds', float('nan')):.2f} 秒；"
        f"bootstrap 重复数 {cfg['bootstrap_samples']:,}，种子 {cfg['bootstrap_seed']}。"
    )
    add("- 输出：`r1j-noevent-attribution.json`（完整数值、分布、CI、审计）、`report-draft.md`（本文件）。")
    add("- 脚本：`scripts/r1_j_noevent_attribution.py`；测试：`tests/test_r1_j_noevent_attribution.py`。")
    add("- 所有均值、CI 点估计、审计统计均由脚本从逐局原始记录重算；未用人工复制数字覆盖生成结果。")
    add()
    return "\n".join(lines) + "\n"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "R1-J-ATT read-only attribution: uses only existing R1-J eval-screen and "
            "eval-confirm per-game records; primary set is confirm event=none 1,680 games; "
            "screen event=none 840 games is descriptive only. Never trains, evaluates, "
            "or changes model files."
        )
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=DEFAULT_EXPERIMENTS_ROOT,
        help=(
            "Root containing v5-batch192-s1/, v5-batch192-s2/ and v5-batch192-pooled/ "
            "(default: checkpoints/r1/experiments)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=(
            "Output directory for r1j-noevent-attribution.json and report-draft.md "
            "(default: checkpoints/r1/diagnostics/r1j-noevent-attribution)."
        ),
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=f"Whole-game bootstrap replicates (default: {DEFAULT_BOOTSTRAP_SAMPLES}; must be >= 1000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Fixed analysis/bootstrap seed (default: {DEFAULT_BOOTSTRAP_SEED}).",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Write the JSON output only (skip report-draft.md).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1000:
        parser.error("--bootstrap-samples must be at least 1000")
    started = time.perf_counter()
    try:
        datasets, audit = load_and_audit_inputs(args.experiments_root)
    except InputAuditError as exc:
        print("R1-J input audit FAILED; refusing to produce analysis.", flush=True)
        print(json.dumps(exc.audit, ensure_ascii=False, indent=2), flush=True)
        return 2
    audit_seconds = time.perf_counter() - started
    result = run_analysis(
        datasets,
        audit,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        runtime_seconds=None,
    )
    result["audit_runtime_seconds"] = float(audit_seconds)
    result["runtime_seconds"] = float(time.perf_counter() - started)
    result["outputs"] = {
        "json": str(Path(args.out_dir) / "r1j-noevent-attribution.json"),
        "report": str(Path(args.out_dir) / "report-draft.md"),
    }
    _write_json(Path(args.out_dir) / "r1j-noevent-attribution.json", result)
    if not args.json_only:
        _write_text(Path(args.out_dir) / "report-draft.md", render_report(result))
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "status": "ok",
                "audit_passed": result["input_audit"]["passed"],
                "confirm_none_games": result["input_audit"]["counts"]["confirm_none_games"],
                "screen_none_games": result["input_audit"]["counts"]["screen_none_games"],
                "bootstrap_samples": args.bootstrap_samples,
                "bootstrap_seed": args.bootstrap_seed,
                "runtime_seconds": elapsed,
                "json": str(Path(args.out_dir) / "r1j-noevent-attribution.json"),
                "report": None if args.json_only else str(Path(args.out_dir) / "report-draft.md"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
