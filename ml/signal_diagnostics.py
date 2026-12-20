"""Read-only parallel rollout sampler for learning-signal diagnostics."""

from __future__ import annotations

import multiprocessing
from typing import Any

import numpy as np
import torch

from .engine import EngineClient
from .league import collect_checkpoint_league, collect_league
from .model import PolicyValueNet
from .mixed_league import collect_mixed_league
from .parallel import plan_rollout_tasks
from .rollout import collect_selfplay

_SIGNAL_WORKER_MODEL: PolicyValueNet | None = None
_SIGNAL_WORKER_CHECKPOINTS: list[PolicyValueNet] = []


def _signal_worker_initializer() -> None:
    torch.set_num_threads(1)


def _run_signal_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Runs one game and returns only scalar decision records."""
    global _SIGNAL_WORKER_MODEL
    global _SIGNAL_WORKER_CHECKPOINTS
    if _SIGNAL_WORKER_MODEL is None:
        raise RuntimeError("诊断 worker 没有继承到模型")
    seed = int(task["rng_seed"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    records: list[dict[str, Any]] = []
    client = EngineClient()
    try:
        kind = str(task["kind"])
        if kind == "selfplay":
            _, stats = collect_selfplay(
                client,
                _SIGNAL_WORKER_MODEL,
                rng,
                games=1,
                player_choices=task["player_choices"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                diagnostic_records=records,
            )
            controller = "selfplay"
            opponent_index = -1
        elif kind == "league":
            _, stats = collect_league(
                client,
                _SIGNAL_WORKER_MODEL,
                rng,
                games=1,
                player_choices=task["player_choices"],
                opponents=task["opponents"],
                model_seats=task["model_seats"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                diagnostic_records=records,
            )
            controller = "greedy"
            opponent_index = -1
        elif kind == "checkpoint_league":
            opponent_index = int(task["opponent_index"])
            opponent = _SIGNAL_WORKER_CHECKPOINTS[opponent_index]
            _, stats = collect_checkpoint_league(
                client,
                _SIGNAL_WORKER_MODEL,
                opponent,
                rng,
                games=1,
                player_choices=task["player_choices"],
                model_seats=task["model_seats"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                diagnostic_records=records,
            )
            controller = "checkpoint"
        elif kind == "mixed_population":
            _, stats = collect_mixed_league(
                client,
                _SIGNAL_WORKER_MODEL,
                _SIGNAL_WORKER_CHECKPOINTS,
                rng,
                games=1,
                player_choices=task["player_choices"],
                temperature=task["temperature"],
                max_steps=task["max_steps"],
                seed_prefix=task["seed_prefix"],
                event_choices=task["event_choices"],
                diagnostic_records=records,
            )
            controller = "mixed_population"
            opponent_index = -1
        else:
            raise ValueError(f"未知诊断任务类型：{kind!r}")
    finally:
        client.close()
    if not records:
        raise RuntimeError("诊断对局没有产生任何模型决策")
    for record in records:
        record["controller"] = controller
        record["opponent_index"] = opponent_index
    return records


class SignalDiagnosticPool:
    """Persistent read-only fork workers; no model updates are performed."""

    def __init__(
        self,
        model: PolicyValueNet,
        *,
        checkpoint_opponents: list[PolicyValueNet],
        workers: int,
    ) -> None:
        if workers < 1:
            raise ValueError("workers 必须为正数")
        if torch.device(next(model.parameters()).device).type != "cpu":
            raise ValueError("学习信号诊断只支持 CPU 模型")
        if any(
            torch.device(next(opponent.parameters()).device).type != "cpu"
            for opponent in checkpoint_opponents
        ):
            raise ValueError("学习信号诊断的对手必须位于 CPU")
        if any(
            opponent.config.action_dim != model.config.action_dim
            for opponent in checkpoint_opponents
        ):
            raise ValueError("对手检查点的行动空间与诊断模型不一致")
        try:
            context = multiprocessing.get_context("fork")
        except ValueError as error:
            raise RuntimeError("学习信号诊断只支持具备 fork 的 Linux CPU 环境") from error
        self.workers = int(workers)
        self._model = model.eval()
        self._opponents = [opponent.eval() for opponent in checkpoint_opponents]
        self._closed = False
        global _SIGNAL_WORKER_MODEL
        global _SIGNAL_WORKER_CHECKPOINTS
        _SIGNAL_WORKER_MODEL = self._model
        _SIGNAL_WORKER_CHECKPOINTS = self._opponents
        try:
            self._pool = context.Pool(
                processes=self.workers,
                initializer=_signal_worker_initializer,
            )
        except Exception:
            _SIGNAL_WORKER_MODEL = None
            _SIGNAL_WORKER_CHECKPOINTS = []
            raise

    def collect(
        self,
        rng: np.random.Generator,
        *,
        batch_index: int,
        games: int,
        league_fraction: float,
        player_choices: tuple[int, ...],
        event_choices: tuple[str, ...],
        opponents: tuple[str, ...],
        model_seats: int,
        temperature: float,
        checkpoint_opponent_probability: float,
    ) -> list[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("诊断 worker 池已关闭")
        tasks = plan_rollout_tasks(
            rng,
            games=games,
            league_fraction=league_fraction,
            player_choices=player_choices,
            event_choices=event_choices,
            opponents=opponents,
            model_seats=model_seats,
            temperature=temperature,
            max_steps=5000,
            iteration=batch_index,
            checkpoint_opponent_probability=checkpoint_opponent_probability,
            checkpoint_opponent_count=len(self._opponents),
        )
        results = self._pool.map(_run_signal_task, tasks, chunksize=1)
        flattened: list[dict[str, Any]] = []
        for task_index, batch_records in enumerate(results):
            game_id = batch_index * games + task_index
            for record in batch_records:
                record["batch"] = int(batch_index)
                record["game_id"] = int(game_id)
                record["task_index"] = int(task_index)
                flattened.append(record)
        return flattened

    def collect_evolution(
        self,
        rng: np.random.Generator,
        *,
        iteration: int,
        games: int,
        selfplay_fraction: float,
        player_choices: tuple[int, ...],
        event_choices: tuple[str, ...],
        temperature: float,
        max_steps: int = 5000,
    ) -> list[dict[str, Any]]:
        """Read-only diagnostic twin of the coevolution rollout task plan.

        The task mix mirrors ``PersistentRolloutPool.collect_evolution``: a
        self-play/ mixed-population split followed by one shuffled task order.
        Each task returns only scalar decision records; no optimizer is used.
        """

        if self._closed:
            raise RuntimeError("诊断 worker 池已关闭")
        if games < 1 or not 0.0 <= selfplay_fraction <= 1.0:
            raise ValueError("games 必须为正且 selfplay_fraction 位于 0~1")
        if not self._opponents:
            raise ValueError("共同进化诊断需要至少一个冻结种群对手")
        selfplay_games = int(round(games * selfplay_fraction))

        def task(kind: str) -> dict[str, Any]:
            return {
                "kind": kind,
                "rng_seed": int(rng.integers(0, 2**31 - 1)),
                "player_choices": tuple(player_choices),
                "event_choices": tuple(event_choices),
                "temperature": float(temperature),
                "max_steps": int(max_steps),
                "seed_prefix": f"iter{iteration}-{kind}",
            }

        tasks = [task("selfplay") for _ in range(selfplay_games)]
        tasks += [task("mixed_population") for _ in range(games - selfplay_games)]
        ordered = [tasks[int(index)] for index in rng.permutation(len(tasks))]
        results = self._pool.map(_run_signal_task, ordered, chunksize=1)
        flattened: list[dict[str, Any]] = []
        for task_index, batch_records in enumerate(results):
            game_id = iteration * games + task_index
            for record in batch_records:
                record["batch"] = int(iteration)
                record["game_id"] = int(game_id)
                record["task_index"] = int(task_index)
                flattened.append(record)
        return flattened

    def close(self) -> None:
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
            global _SIGNAL_WORKER_MODEL
            global _SIGNAL_WORKER_CHECKPOINTS
            if _SIGNAL_WORKER_MODEL is self._model:
                _SIGNAL_WORKER_MODEL = None
            if _SIGNAL_WORKER_CHECKPOINTS is self._opponents:
                _SIGNAL_WORKER_CHECKPOINTS = []

    def __enter__(self) -> "SignalDiagnosticPool":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
