"""Explicit turn-scoped batching; episode owns pools and scoring decisions."""

from __future__ import annotations

from concurrent.futures import Executor, Future
from typing import Any, Callable

from harness_rl.reward import skill_consistency


class BatchItemFuture:
    """Expose one ordered item without capturing a mutable loop index."""

    def __init__(self, future: Future, index: int) -> None:
        self.future = future
        self.index = index

    def result(self, timeout: float | None = None) -> Any:
        return self.future.result(timeout=timeout)[self.index]

    def done(self) -> bool:
        return self.future.done()


class JudgeQueue:
    """Batch turn snapshots and retain the reward object each answer belongs to."""

    def __init__(self, pool: Executor | None, score: Callable, *, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("judge batch size must be positive")
        self.pool = pool
        self.score = score
        self.batch_size = batch_size
        self.pending: list[tuple[Any, dict]] = []
        self.futures: list[tuple[Any, Any]] = []

    def append(self, reward: Any, entry: dict) -> None:
        self.pending.append((reward, dict(entry)))
        if len(self.pending) == self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        if self.pool is None:
            raise RuntimeError("Cannot submit without a judge executor")
        pending, self.pending = self.pending, []
        future = self.pool.submit(self.score, [entry for _, entry in pending])
        self.futures.extend(
            (reward, BatchItemFuture(future, index)) for index, (reward, _) in enumerate(pending)
        )

    def consistency(
        self,
        reward: Any,
        *,
        turn: int,
        spoken: str,
        context: str,
        formal: bool,
        modality: str,
        stage: str,
        goals: str,
    ) -> None:
        """Schedule eligible skill checks before patient generation."""
        if self.pool is None:
            return
        reward.skill_consistency_required = True
        if not reward.format_ok or not reward.skill_valid:
            return
        if formal:
            self.append(
                reward,
                dict(
                    _turn=turn,
                    dialogue=context,
                    spoken=spoken,
                    skills=reward.skills_atomic,
                    modality=modality,
                    stage=stage,
                    goals=goals,
                ),
            )
        else:
            self.futures.append(
                (
                    reward,
                    self.pool.submit(
                        skill_consistency.score_turn,
                        context,
                        spoken,
                        reward.skills_atomic,
                        modality=modality,
                        stage=stage,
                        goals=goals,
                    ),
                )
            )
