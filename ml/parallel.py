"""Linux fork-based parallel rollout collection for CPU training.

The PPO update stays in the main process.  Each worker runs one independent
game with its own rule-engine subprocess and returns an on-policy rollout
batch.  Tasks are seeded up front, so the sampled games do not depend on which
worker happens to execute them.
"""

from __future__ import annotations

import copy
import multiprocessing
from typing import Any

import numpy as np
import torch

from .credit_assignment import validate_gae_options
from .engine import EngineClient
from .features import SUPPORTED_FEATURE_VERSIONS
from .league import collect_checkpoint_league, collect_league
from .mixed_league import collect_mixed_league
from .model import PolicyValueNet
from .rollout import RolloutBatch, collect_selfplay, merge_batches

_WORKER_MODEL: PolicyValueNet | None = None
_WORKER_CHECKPOINT_MODELS: list[PolicyValueNet] = []


def _worker_initializer() -> None:
    torch.set_num_threads(1)


def _run_task(task: dict[str, Any]) -> tuple[RolloutBatch, dict[str, Any], str]:
    global _WORKER_MODEL
    if _WORKER_MODEL is None:
        raise RuntimeError("并行采集 worker 没有继承到模型")
    seed = int(task["rng_seed"])
    numpy_rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    client = EngineClient()
    try:
        if task["kind"] == "selfplay":
            batch, stats = collect_selfplay(
                client,
                _WORKER_MODEL,
                numpy_rng,
                games=1,
                player_choices=task["player_choices"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                normalize_returns_by_player_count=bool(
                    task["normalize_returns_by_player_count"]
                ),
                gae_lambda=task.get("gae_lambda"),
                gae_gamma=float(task.get("gae_gamma", 1.0)),
            )
        elif task["kind"] == "league":
            batch, stats = collect_league(
                client,
                _WORKER_MODEL,
                numpy_rng,
                games=1,
                player_choices=task["player_choices"],
                opponents=task["opponents"],
                model_seats=task["model_seats"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                normalize_returns_by_player_count=bool(
                    task["normalize_returns_by_player_count"]
                ),
                gae_lambda=task.get("gae_lambda"),
                gae_gamma=float(task.get("gae_gamma", 1.0)),
            )
        elif task["kind"] == "checkpoint_league":
            if not _WORKER_CHECKPOINT_MODELS:
                raise RuntimeError("并行采集 worker 没有继承到对手检查点")
            opponent = _WORKER_CHECKPOINT_MODELS[int(task["opponent_index"])]
            batch, stats = collect_checkpoint_league(
                client,
                _WORKER_MODEL,
                opponent,
                numpy_rng,
                games=1,
                player_choices=task["player_choices"],
                model_seats=task["model_seats"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                normalize_returns_by_player_count=bool(
                    task["normalize_returns_by_player_count"]
                ),
                gae_lambda=task.get("gae_lambda"),
                gae_gamma=float(task.get("gae_gamma", 1.0)),
            )
        elif task["kind"] == "mixed_population":
            if not _WORKER_CHECKPOINT_MODELS:
                raise RuntimeError("并行采集 worker 没有继承到种群对手")
            batch, stats = collect_mixed_league(
                client,
                _WORKER_MODEL,
                _WORKER_CHECKPOINT_MODELS,
                numpy_rng,
                games=1,
                player_choices=task["player_choices"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                normalize_returns_by_player_count=bool(
                    task["normalize_returns_by_player_count"]
                ),
                gae_lambda=task.get("gae_lambda"),
                gae_gamma=float(task.get("gae_gamma", 1.0)),
            )
        else:
            raise ValueError(f"未知采集任务类型：{task['kind']!r}")
    finally:
        client.close()
    return batch, stats, str(task["kind"])


def plan_rollout_tasks(
    rng: np.random.Generator,
    *,
    games: int,
    league_fraction: float,
    player_choices: tuple[int, ...],
    event_choices: tuple[str, ...],
    opponents: tuple[str, ...],
    model_seats: int,
    temperature: float,
    max_steps: int,
    iteration: int,
    checkpoint_opponent_probability: float = 0.0,
    checkpoint_opponent_count: int = 0,
    normalize_returns_by_player_count: bool = False,
    gae_lambda: float | None = None,
    gae_gamma: float = 1.0,
) -> list[dict[str, Any]]:
    """Plans per-game tasks and consumes seeds in one deterministic place."""
    if games < 1:
        raise ValueError("games 必须为正数")
    if not 0.0 <= league_fraction <= 1.0:
        raise ValueError("league_fraction 必须在 0~1 之间")
    if not 0.0 <= checkpoint_opponent_probability <= 1.0:
        raise ValueError("checkpoint_opponent_probability 必须在 0~1 之间")
    if checkpoint_opponent_probability > 0 and checkpoint_opponent_count < 1:
        raise ValueError("启用检查点对手时至少需要一个对手检查点")
    if gae_lambda is not None:
        validate_gae_options(gae_lambda=gae_lambda, gamma=gae_gamma)
    league_games = int(round(games * league_fraction))
    selfplay_games = games - league_games
    tasks: list[dict[str, Any]] = []

    def base_task(kind: str) -> dict[str, Any]:
        return {
            "kind": kind,
            "rng_seed": int(rng.integers(0, 2**31 - 1)),
            "player_choices": tuple(player_choices),
            "event_choices": tuple(event_choices),
            "temperature": float(temperature),
            "max_steps": int(max_steps),
            "seed_prefix": f"iter{iteration}-{kind}",
            "normalize_returns_by_player_count": bool(
                normalize_returns_by_player_count
            ),
            "gae_lambda": gae_lambda,
            "gae_gamma": float(gae_gamma),
        }

    for _ in range(selfplay_games):
        tasks.append(base_task("selfplay"))
    for _ in range(league_games):
        if rng.random() < checkpoint_opponent_probability:
            task = base_task("checkpoint_league")
            task["opponent_index"] = int(
                rng.integers(0, checkpoint_opponent_count)
            )
            task["model_seats"] = int(model_seats)
        else:
            task = base_task("league")
            task["opponents"] = tuple(opponents)
            task["model_seats"] = int(model_seats)
        tasks.append(task)
    order = rng.permutation(len(tasks))
    return [tasks[int(index)] for index in order]


def _validate_parallel_model(
    model: PolicyValueNet,
    *,
    workers: int,
    checkpoint_opponents: list[PolicyValueNet] | None,
) -> list[PolicyValueNet]:
    if workers < 2:
        raise ValueError("并行采集需要至少 2 个 worker")
    if model.config.feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError("并行采集只支持当前特征版本")
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("并行采集只支持 CPU 模型")
    if not hasattr(multiprocessing, "get_context"):
        raise RuntimeError("当前平台不支持 fork 并行采集")
    opponent_models = list(checkpoint_opponents or [])
    for opponent in opponent_models:
        if next(opponent.parameters()).device.type != "cpu":
            raise ValueError("并行采集的对手检查点必须位于 CPU")
        if opponent.config.action_dim != model.config.action_dim:
            raise ValueError("对手检查点的行动空间与训练模型不一致")
    return opponent_models


def _summarize_results(
    results: list[tuple[RolloutBatch, dict[str, Any], str]],
    workers: int,
) -> tuple[RolloutBatch, dict[str, Any]]:
    batches = [batch for batch, _, _ in results]
    stats: dict[str, Any] = {
        "games": 0,
        "samples": 0,
        "average_steps": 0.0,
        "mean_return": 0.0,
        "events": {},
        "selfplay_games": 0,
        "league_games": 0,
        "greedy_league_games": 0,
        "checkpoint_league_games": 0,
        "mixed_population_games": 0,
        "workers": workers,
    }
    for batch, task_stats, kind in results:
        stats["games"] += int(task_stats["games"])
        stats["samples"] += int(task_stats["samples"])
        stats["average_steps"] += (
            float(task_stats["average_steps"]) * int(task_stats["games"])
        )
        stats["mean_return"] += (
            float(task_stats["mean_return"]) * int(task_stats["samples"])
        )
        if kind == "selfplay":
            stats["selfplay_games"] += int(task_stats["games"])
        else:
            stats["league_games"] += int(task_stats["games"])
            if kind == "mixed_population":
                stats["mixed_population_games"] += int(task_stats["games"])
                stats.setdefault("mixed_tables", 0)
                stats["mixed_tables"] += int(task_stats.get("mixed_tables", 0))
                counts = task_stats.get("opponent_seat_counts", [])
                seat_totals = stats.setdefault(
                    "opponent_seat_counts", [0 for _ in counts]
                )
                for index, value in enumerate(counts):
                    seat_totals[index] += int(value)
            elif kind == "checkpoint_league":
                stats["checkpoint_league_games"] += int(task_stats["games"])
            else:
                stats["greedy_league_games"] += int(task_stats["games"])
        for key, count in task_stats.get("events", {}).items():
            stats["events"][key] = stats["events"].get(key, 0) + int(count)
    if stats["games"]:
        stats["average_steps"] /= stats["games"]
    if stats["samples"]:
        stats["mean_return"] /= stats["samples"]
    return merge_batches(batches), stats


class PersistentRolloutPool:
    """Reuses fork workers across training iterations.

    The learner weights used by workers live in a separate shared-memory copy.
    Call ``sync_model`` between a PPO update and the next ``collect`` so every
    worker sees the latest parameters.  The original model and its optimizer
    are not modified or shared.
    """

    def __init__(
        self,
        model: PolicyValueNet,
        *,
        workers: int,
        checkpoint_opponents: list[PolicyValueNet] | None = None,
    ) -> None:
        opponent_models = _validate_parallel_model(
            model,
            workers=workers,
            checkpoint_opponents=checkpoint_opponents,
        )
        try:
            self._context = multiprocessing.get_context("fork")
        except ValueError as error:
            raise RuntimeError("当前平台不支持 fork 并行采集") from error
        self.workers = int(workers)
        self._rollout_model = copy.deepcopy(model).eval()
        self._rollout_model.share_memory()
        self._checkpoint_models = opponent_models
        self._pool = None
        self._closed = False
        global _WORKER_MODEL
        global _WORKER_CHECKPOINT_MODELS
        _WORKER_MODEL = self._rollout_model
        _WORKER_CHECKPOINT_MODELS = self._checkpoint_models
        try:
            self._pool = self._context.Pool(
                processes=self.workers,
                initializer=_worker_initializer,
            )
        except Exception:
            _WORKER_MODEL = None
            _WORKER_CHECKPOINT_MODELS = []
            raise

    def sync_model(self, model: PolicyValueNet) -> None:
        """Copies the learner's latest parameters into the shared rollout copy."""
        if self._closed or self._pool is None:
            raise RuntimeError("持久 worker 池已关闭")
        with torch.no_grad():
            self._rollout_model.load_state_dict(model.state_dict())

    def collect(
        self,
        rng: np.random.Generator,
        *,
        games: int,
        league_fraction: float,
        player_choices: tuple[int, ...],
        event_choices: tuple[str, ...],
        opponents: tuple[str, ...],
        model_seats: int,
        temperature: float,
        iteration: int,
        max_steps: int = 5000,
        checkpoint_opponent_probability: float = 0.0,
        normalize_returns_by_player_count: bool = False,
        gae_lambda: float | None = None,
        gae_gamma: float = 1.0,
    ) -> tuple[RolloutBatch, dict[str, Any]]:
        """Collects one iteration on the already-running worker pool."""
        if self._closed or self._pool is None:
            raise RuntimeError("持久 worker 池已关闭")
        tasks = plan_rollout_tasks(
            rng,
            games=games,
            league_fraction=league_fraction,
            player_choices=player_choices,
            event_choices=event_choices,
            opponents=opponents,
            model_seats=model_seats,
            temperature=temperature,
            max_steps=max_steps,
            iteration=iteration,
            checkpoint_opponent_probability=checkpoint_opponent_probability,
            checkpoint_opponent_count=len(self._checkpoint_models),
            normalize_returns_by_player_count=normalize_returns_by_player_count,
            gae_lambda=gae_lambda,
            gae_gamma=gae_gamma,
        )
        results = self._pool.map(_run_task, tasks, chunksize=1)
        return _summarize_results(results, self.workers)

    def collect_evolution(
        self,
        rng: np.random.Generator,
        *,
        games: int,
        selfplay_fraction: float,
        player_choices: tuple[int, ...],
        event_choices: tuple[str, ...],
        temperature: float,
        iteration: int,
        max_steps: int = 5000,
        normalize_returns_by_player_count: bool = False,
        gae_lambda: float | None = None,
        gae_gamma: float = 1.0,
    ) -> tuple[RolloutBatch, dict[str, Any]]:
        """Collects a mixed population-league iteration on this worker pool."""
        if self._closed or self._pool is None:
            raise RuntimeError("持久 worker 池已关闭")
        if games < 1 or not 0.0 <= selfplay_fraction <= 1.0:
            raise ValueError("games 必须为正且 selfplay_fraction 位于 0~1")
        if not self._checkpoint_models:
            raise ValueError("共同进化采集需要至少一个冻结种群对手")
        if gae_lambda is not None:
            validate_gae_options(gae_lambda=gae_lambda, gamma=gae_gamma)
        selfplay_games = int(round(games * selfplay_fraction))
        tasks: list[dict[str, Any]] = []

        def task(kind: str) -> dict[str, Any]:
            return {
                "kind": kind,
                "rng_seed": int(rng.integers(0, 2**31 - 1)),
                "player_choices": tuple(player_choices),
                "event_choices": tuple(event_choices),
                "temperature": float(temperature),
                "max_steps": int(max_steps),
                "seed_prefix": f"iter{iteration}-{kind}",
                "normalize_returns_by_player_count": bool(
                    normalize_returns_by_player_count
                ),
                "gae_lambda": gae_lambda,
                "gae_gamma": float(gae_gamma),
            }

        for _ in range(selfplay_games):
            tasks.append(task("selfplay"))
        for _ in range(games - selfplay_games):
            tasks.append(task("mixed_population"))
        order = rng.permutation(len(tasks))
        ordered = [tasks[int(index)] for index in order]
        results = self._pool.map(_run_task, ordered, chunksize=1)
        return _summarize_results(results, self.workers)

    def close(self) -> None:
        """Stops workers and clears the process-global fork bindings."""
        if self._closed:
            return
        self._closed = True
        pool = self._pool
        self._pool = None
        try:
            if pool is not None:
                pool.terminate()
                pool.join()
        finally:
            global _WORKER_MODEL
            global _WORKER_CHECKPOINT_MODELS
            if _WORKER_MODEL is self._rollout_model:
                _WORKER_MODEL = None
            if _WORKER_CHECKPOINT_MODELS is self._checkpoint_models:
                _WORKER_CHECKPOINT_MODELS = []

    def __enter__(self) -> "PersistentRolloutPool":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def collect_parallel_iteration(
    model: PolicyValueNet,
    rng: np.random.Generator,
    *,
    games: int,
    league_fraction: float,
    player_choices: tuple[int, ...],
    event_choices: tuple[str, ...],
    opponents: tuple[str, ...],
    model_seats: int,
    temperature: float,
    workers: int,
    iteration: int,
    max_steps: int = 5000,
    checkpoint_opponents: list[PolicyValueNet] | None = None,
    checkpoint_opponent_probability: float = 0.0,
    normalize_returns_by_player_count: bool = False,
    gae_lambda: float | None = None,
    gae_gamma: float = 1.0,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """Collects one iteration's games with fork-based CPU workers."""
    opponent_models = _validate_parallel_model(
        model,
        workers=workers,
        checkpoint_opponents=checkpoint_opponents,
    )
    if not 0.0 <= checkpoint_opponent_probability <= 1.0:
        raise ValueError("checkpoint_opponent_probability 必须在 0~1 之间")
    if checkpoint_opponent_probability > 0 and not opponent_models:
        raise ValueError("启用检查点对手时至少需要一个对手检查点")
    try:
        context = multiprocessing.get_context("fork")
    except ValueError as error:
        raise RuntimeError("当前平台不支持 fork 并行采集") from error

    tasks = plan_rollout_tasks(
        rng,
        games=games,
        league_fraction=league_fraction,
        player_choices=player_choices,
        event_choices=event_choices,
        opponents=opponents,
        model_seats=model_seats,
        temperature=temperature,
        max_steps=max_steps,
        iteration=iteration,
        checkpoint_opponent_probability=checkpoint_opponent_probability,
        checkpoint_opponent_count=len(opponent_models),
        normalize_returns_by_player_count=normalize_returns_by_player_count,
        gae_lambda=gae_lambda,
        gae_gamma=gae_gamma,
    )
    was_training = model.training
    model.eval()
    global _WORKER_MODEL
    global _WORKER_CHECKPOINT_MODELS
    _WORKER_MODEL = model
    _WORKER_CHECKPOINT_MODELS = opponent_models
    try:
        with context.Pool(
            processes=min(workers, len(tasks)),
            initializer=_worker_initializer,
        ) as pool:
            results = pool.map(_run_task, tasks, chunksize=1)
    finally:
        _WORKER_MODEL = None
        _WORKER_CHECKPOINT_MODELS = []
        model.train(was_training)

    return _summarize_results(results, workers)
