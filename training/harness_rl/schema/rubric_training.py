"""Pure C7 contracts. Runtime artifacts and model clients belong to consumers."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping

FAMILIES = frozenset("QUTOL")
FACTORS = frozenset("QUTOLD")


def finite_number(value: object, name: str, lower: float = 0, upper: float = 1) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"invalid {name}")
    return float(value)


def content_hash(value: object) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FactorInputs:
    protocol: float
    readability: float
    rubric: Mapping[str, float]
    emotion: float
    risk: float
    technique: float
    completion: float
    longitudinal: float
    length: float

    def __post_init__(self) -> None:
        if set(self.rubric) != set("QUTO"):
            raise ValueError("required rubric factors are Q/U/T/O")
        for key in (
            "protocol",
            "readability",
            "emotion",
            "risk",
            "technique",
            "completion",
            "longitudinal",
            "length",
        ):
            finite_number(getattr(self, key), key)
        for key, value in self.rubric.items():
            finite_number(value, key)
        object.__setattr__(self, "rubric", MappingProxyType(dict(self.rubric)))


@dataclass(frozen=True)
class RewardBundle:
    """A frozen *group* configuration; dynamic IDs must already be applicable.

    Admission evidence is verified by the runtime before this math-only object
    is accepted for training. No item is selected based on its generated score.
    """

    gamma: float = 2
    length_weight: float = 1
    mixing: float = 0.1
    dynamic_items: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    version: str = "r18-alpha-v1"

    def __post_init__(self) -> None:
        if type(self.gamma) not in (int, float) or self.gamma not in (1, 2):
            raise ValueError("gamma must be a preregistered candidate")
        if type(self.length_weight) not in (int, float) or self.length_weight not in (0.5, 1):
            raise ValueError("length_weight must be a preregistered candidate")
        finite_number(self.mixing, "mixing", 0, 0.2)
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("bundle version is required")
        ids: list[str] = []
        frozen = {}
        for family, members in self.dynamic_items.items():
            if (
                family not in FAMILIES
                or not isinstance(members, (list, tuple))
                or not 1 <= len(members) <= 5
            ):
                raise ValueError("invalid dynamic family or active count")
            if any(not isinstance(i, str) or not i for i in members):
                raise ValueError("invalid dynamic item identity")
            ids.extend(members)
            frozen[family] = tuple(members)
        if len(ids) > 20 or len(ids) != len(set(ids)):
            raise ValueError("duplicate dynamic item or active limit exceeded")
        object.__setattr__(self, "dynamic_items", MappingProxyType(frozen))

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "gamma": self.gamma,
            "length_weight": self.length_weight,
            "mixing": self.mixing,
            "dynamic_items": {k: list(v) for k, v in self.dynamic_items.items()},
        }

    @property
    def sha256(self) -> str:
        return content_hash(self.as_dict())


@dataclass(frozen=True)
class AggregationResult:
    reward: float
    factors: Mapping[str, float]
    log_contributions: Mapping[str, float]
    effective_mixing: Mapping[str, float]
    bundle_sha256: str


def rubric_definition_hash(definition: Mapping[str, object]) -> str:
    """Lifecycle transitions do not change semantic identity or invalidate shadow evidence."""
    return content_hash({key: value for key, value in definition.items() if key != "lifecycle"})
