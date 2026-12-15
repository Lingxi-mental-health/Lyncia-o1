"""Relax's group-level dynamic filter: never optimize infra-failure placeholders."""

from __future__ import annotations
import math
import os


def group_is_valid(samples):
    return bool(samples) and all(
        isinstance(s.metadata, dict)
        and s.metadata.get("r16_valid") == 1
        and s.metadata.get("episode_valid", 1) == 1
        and type(s.reward) in (float, int)
        and math.isfinite(s.reward)
        for s in samples
    )


def filter_group(args, samples, **kwargs):
    from relax.engine.filters.base_types import DynamicFilterOutput

    keep = group_is_valid(samples)
    if keep and os.environ.get("HARNESS_C7") == "1":
        from harness_rl.reward.c7 import validate_policy_group

        actual_version = validate_policy_group(samples)
        for sample in samples:
            sample.metadata["c7_actual_weight_version"] = actual_version
    if getattr(args, "agentic_drain_admitted", False):
        from harness_rl.c7_drain import record_group

        record_group(args, samples, keep=keep)
    reason = (
        "r16_context_budget_group"
        if any(
            s.metadata.get("r16_context_overflow") for s in samples if isinstance(s.metadata, dict)
        )
        else "r16_infra_error_group"
    )
    return DynamicFilterOutput(keep=keep, reason=None if keep else reason)
