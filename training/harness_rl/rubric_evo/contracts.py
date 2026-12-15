"""Typed group inputs/outcomes shared by every rubric-evolution method."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping


class RubricEvoError(ValueError):
    """Configuration or contract violation; fails before or instead of training."""


class ServiceUnknown(RuntimeError):
    """An external call failed or returned unusable output; never a zero score."""


@dataclass(frozen=True)
class SampleView:
    """Public, already-scored view of one rollout in a GSPO group."""

    index: int
    fixed_reward: float
    item_scores: Mapping[str, float]
    gated: bool
    payload: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.fixed_reward):
            raise RubricEvoError("fixed reward must be finite")
        for iid, score in self.item_scores.items():
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise RubricEvoError(f"invalid item score for {iid}")

    def segments(self) -> Mapping[str, Any]:
        if self.payload is None:
            raise RubricEvoError("method requires public transcript payloads")
        segments: Mapping[str, Any] = self.payload["segments"]
        return segments

    def judge_context(self) -> Mapping[str, Any]:
        if self.payload is None:
            raise RubricEvoError("method requires public transcript payloads")
        context: Mapping[str, Any] = self.payload["judge_context"]
        return context


@dataclass(frozen=True)
class GroupInput:
    group_key: str
    case_key: str
    samples: tuple[SampleView, ...]
    prompt_text: str = ""

    def __post_init__(self) -> None:
        if len(self.samples) < 2:
            raise RubricEvoError("a group needs at least two samples")
        if sorted(s.index for s in self.samples) != list(range(len(self.samples))):
            raise RubricEvoError("sample indices must be 0..n-1")

    def common_items(self) -> tuple[str, ...]:
        """Item IDs scored for every sample, in stable order of the first sample."""
        first = list(self.samples[0].item_scores)
        return tuple(i for i in first if all(i in s.item_scores for s in self.samples))


@dataclass
class GroupOutcome:
    """Method result: either finite rewards for all samples or an explicit invalid reason."""

    rewards: tuple[float, ...] | None
    method_scores: tuple[float, ...] | None
    reason: str | None = None
    audit: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.rewards is not None

    @classmethod
    def invalid(cls, reason: str, **audit: Any) -> "GroupOutcome":
        return cls(None, None, reason=reason, audit=dict(audit))


def mix_reward(sample: SampleView, method_score: float, weight: float) -> float:
    """Blend the fixed R18 reward with a method score; vetoed/protocol-failed stay fixed.

    Crisis veto and protocol failure never receive positive shaping (native invariant 3).
    """
    if not 0 <= weight <= 1:
        raise RubricEvoError("mix weight must be in [0, 1]")
    if not math.isfinite(method_score):
        raise RubricEvoError("method score must be finite")
    if sample.gated:
        return sample.fixed_reward
    return (1 - weight) * sample.fixed_reward + weight * method_score
