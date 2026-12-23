"""Close a training wave only after its fixed-order quota winners are immutable."""

from contextlib import contextmanager
from contextvars import ContextVar
import asyncio
import fcntl
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, Mapping

from harness_rl.r19_curriculum import DEFAULT, LEVELS, select_groups

logger = logging.getLogger(__name__)


class WaveComplete(Exception):
    """Leave the finite native loop through its normal domain cleanup."""


class WaveDecision:
    def __init__(
        self,
        plans: list[dict[str, Any]],
        outcomes: Mapping[int, bool],
        target: Mapping[str, int],
        directory: Path,
        timeout: float = DEFAULT["wave_timeout_s"],
        *,
        scheduling_enabled: bool = False,
    ) -> None:
        self.plans = plans
        self.outcomes = dict(outcomes)
        self.pending_plans: dict[int, dict[str, Any]] = {}
        self.completed_groups: dict[int, list[Any]] = {}
        self.target = target
        self.directory = directory
        self.deadline = time.monotonic() + timeout
        self.scheduling_enabled = scheduling_enabled
        self._refill_lock = asyncio.Lock()

        self.refill: Callable[[], Awaitable[list[list[Any]]]] | None = None
        self.last_refill_probe = -1

    async def take_refill(self) -> list[list[Any]]:
        async with self._refill_lock:
            if self.refill is None or self.last_refill_probe == len(self.outcomes):
                return []
            require_open_wave(self.directory)
            if time.monotonic() >= self.deadline:
                raise TimeoutError("R19 wave timeout before refill probe")
            self.last_refill_probe = len(self.outcomes)
            started = time.monotonic()
            extra = await self.refill()
            # A close during asynchronous preparation must never admit new work.
            require_open_wave(self.directory)
            logger.info(
                "R19 refill probe outcomes=%d groups=%d seconds=%.6f",
                self.last_refill_probe,
                len(extra),
                time.monotonic() - started,
            )
            return extra

    def order_pending(self, groups: list[list[Any]]) -> list[list[Any]]:
        """Reorder only work not yet handed to the native prepare domain."""
        valid = {i for i, ok in self.outcomes.items() if ok}
        undecided = {p["group_index"] for p in self.plans if p["group_index"] not in self.outcomes}
        preferred = set(select_groups(self.plans, valid | undecided, self.target))
        plans = {p["group_index"]: p for p in self.plans}
        first_wave = min(p["wave"] for p in self.plans)
        buckets: dict[tuple[int, str], list[list[Any]]] = {}
        seen = set()
        for group in groups:
            index = group[0].group_index
            if index in seen or index not in self.pending_plans or index in self.outcomes:
                raise ValueError("R19 pending queue contains duplicate or undispatched group")
            seen.add(index)
            plan = plans[index]
            priority = 0 if index in preferred else (1 if plan["wave"] > first_wave else 2)
            buckets.setdefault((priority, plan["difficulty"]), []).append(group)
        ordered = []
        for priority in range(3):
            rows = [
                sorted(buckets.get((priority, level), []), key=lambda g: g[0].group_index)
                for level in LEVELS
            ]
            for slot in range(max(map(len, rows), default=0)):
                ordered.extend(row[slot] for row in rows if slot < len(row))
        return ordered

    def settled(self) -> bool:
        valid = {i for i, ok in self.outcomes.items() if ok}
        best = {p["group_index"] for p in self.plans if p["group_index"] not in self.outcomes}
        winners = select_groups(self.plans, valid, self.target)
        # Even a partial selection is final for this wave if every remaining
        # candidate would leave its fixed-order winners unchanged.
        return winners == select_groups(self.plans, valid | best, self.target)

    def finished(self, group: int, valid: bool) -> None:
        self.outcomes[group] = valid
        if len(self.outcomes) == len(self.plans) or not self.settled():
            return
        (self.directory / "closing").touch()
        # After publishing closing, later registrants cannot pass their admission
        # check. Only leases already visible at this point can have admitted HTTP.
        for lease in self.directory.glob("active-*"):
            wait_for_judge(lease, self.deadline)
        (self.directory / "closed").touch()
        raise WaveComplete()


decision: ContextVar[WaveDecision | None] = ContextVar("r19_wave_decision", default=None)


# POSIX record locks are process-scoped. Include a nonce as well as the PID
# because different nodes (or PID namespaces) can use the same process ID.
_PROCESS_NONCE = uuid.uuid4().hex


def _lease_prefix() -> str:
    return f"active-{_PROCESS_NONCE}-{os.getpid()}-"


def _poll_before(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("R19 wave timeout waiting for a live judge")
    time.sleep(0.05)


def wait_for_judge(lease: Path, deadline: float) -> None:
    if lease.name.startswith(_lease_prefix()):
        # Opening and closing our own inode would release its process lock.
        while lease.exists():
            _poll_before(deadline)
        return
    try:
        stream = lease.open("r+")
    except FileNotFoundError:
        return
    with stream:
        # GPFS POSIX locks are released on close/process exit, including SIGKILL.
        # A leftover filename without an owner is immediately acquirable.
        while True:
            try:
                fcntl.lockf(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                _poll_before(deadline)


def require_open_wave(directory: Path | None) -> None:
    if directory is not None and (
        (directory / "closing").exists() or (directory / "closed").exists()
    ):
        raise RuntimeError("R19 surplus wave closed before judge submission")


@contextmanager
def judge_guard(directory: Path | None) -> Iterator[None]:
    if directory is None:
        yield
        return
    lease = directory / (_lease_prefix() + uuid.uuid4().hex)
    with lease.open("x+") as stream:
        try:
            fcntl.lockf(stream, fcntl.LOCK_EX)
            require_open_wave(directory)
            yield
        finally:
            lease.unlink(missing_ok=True)
