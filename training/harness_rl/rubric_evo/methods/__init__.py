"""Method components. Each owns its configuration, state, recovery and tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, TypeVar

from harness_rl.rubric_evo.contracts import GroupInput, GroupOutcome
from harness_rl.rubric_evo.scoring import Chat

T = TypeVar("T")


@dataclass(frozen=True)
class Ports:
    """Explicit external dependencies; tests inject stand-ins, production binds services."""

    proposer: Chat | None = None
    judge: Chat | None = None
    embedder: Any = None
    generator: Any = None
    generator_trainer: Any = None
    reviser: Any = None
    workers: int = 8


class Method(Protocol):
    name: str
    requires_payload: bool

    def process(self, group: GroupInput) -> GroupOutcome: ...

    def snapshot(self) -> dict[str, Any]: ...


def per_sample(fn: Callable[[Any], T], samples: Sequence[Any], workers: int) -> list[T]:
    """Run one bounded judge call per sample concurrently; first failure propagates."""
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(samples)))) as pool:
        return list(pool.map(fn, samples))


def require(config: Mapping[str, Any], key: str, kind: type, default: Any) -> Any:
    value = config.get(key, default)
    if kind is float and type(value) is int:
        value = float(value)
    if type(value) is not kind:
        raise ValueError(f"method_config.{key} must be {kind.__name__}")
    return value
