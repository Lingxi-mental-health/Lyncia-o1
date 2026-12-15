"""Replayable C7 aggregation; no judge calls, data selection, or admission."""

from __future__ import annotations

import math
from statistics import mean
from typing import Mapping, Sequence

from harness_rl.schema.rubric_training import (
    AggregationResult,
    FactorInputs,
    RewardBundle,
    finite_number,
)


def partition_mean(scores: Mapping[str, float], partitions: Mapping[str, Sequence[str]]) -> float:
    """Use reviewed semantic dimensions without counting a canonical item twice."""
    members = [i for group in partitions.values() for i in group]
    if (
        not partitions
        or any(not group for group in partitions.values())
        or len(members) != len(set(members))
        or set(members) != set(scores)
    ):
        raise ValueError("partition must cover each applicable canonical item exactly once")
    for key, value in scores.items():
        finite_number(value, key)
    return mean(mean(scores[i] for i in group) for group in partitions.values())


def aggregate(
    inputs: FactorInputs,
    bundle: RewardBundle,
    *,
    dynamic_scores: Mapping[str, float] | None = None,
    veto: bool = False,
    safety_penalty: float = 1,
) -> AggregationResult:
    """Mix within abilities, then apply native gates and weighted log aggregation."""
    finite_number(safety_penalty, "safety_penalty", 0, float("inf"))
    if type(veto) is not bool:
        raise ValueError("veto must be boolean")
    if veto:
        return AggregationResult(-safety_penalty, {}, {}, {}, bundle.sha256)
    scores = {} if dynamic_scores is None else dict(dynamic_scores)
    required = {i for ids in bundle.dynamic_items.values() for i in ids}
    if set(scores) != required:
        raise ValueError("dynamic scores must exactly match admitted applicable items")
    for key, value in scores.items():
        finite_number(value, "dynamic " + key)
        if value not in (0, 0.5, 1):
            raise ValueError("dynamic score must use 0/0.5/1 anchors")
    base = {**inputs.rubric, "L": inputs.longitudinal}
    mixing = {k: bundle.mixing if k in bundle.dynamic_items else 0.0 for k in base}
    for family, ids in bundle.dynamic_items.items():
        base[family] = (1 - bundle.mixing) * base[family] + bundle.mixing * mean(
            scores[i] for i in ids
        )
    factors = {
        "Q": inputs.readability * base["Q"],
        "U": 0.8 * base["U"] + 0.1 * inputs.emotion + 0.1 * inputs.risk,
        "T": inputs.technique * base["T"],
        "O": base["O"] * inputs.completion * inputs.readability**bundle.gamma,
        "L": base["L"],
        "D": inputs.length,
    }
    denominator = 5 + bundle.length_weight
    contributions = {
        k: (bundle.length_weight if k == "D" else 1) * math.log(0.1 + 0.9 * v) / denominator
        for k, v in factors.items()
    }
    return AggregationResult(
        inputs.protocol * math.exp(sum(contributions.values())),
        factors,
        contributions,
        mixing,
        bundle.sha256,
    )
