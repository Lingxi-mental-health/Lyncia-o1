"""R16 retry budgets count retries AFTER the initial attempt."""

import os
from harness_rl.util.judge_defaults import C3_JUDGE_RETRIES, JUDGE_RETRY_STAGES


def formal():
    return os.environ.get("HARNESS_REWARD_MODE") == "r16_v5"


def attempts(legacy_total, *, validation=False):
    if os.environ.get("HARNESS_R19") == "1":
        return 1  # Durable R19 executor owns the single retry budget.
    name = "HARNESS_JUDGE_RETRIES" if validation else "HARNESS_REQUEST_RETRIES"
    raw = os.environ.get(name)
    if raw is None and not formal():
        return max(1, legacy_total)
    retries = int(raw or "0")
    if retries < 0:
        raise ValueError(name + " must be nonnegative")
    return 1 + retries


def sdk_retries():
    # Outer transport policy owns retries in R16; never nest SDK retries.
    return 0 if formal() or "HARNESS_REQUEST_RETRIES" in os.environ else 2


def judge_transport_retries():
    """Judge-only retry override; None preserves the general request policy."""
    raw = os.getenv("HARNESS_JUDGE_TRANSPORT_RETRIES")
    if raw is None and formal() and os.getenv("HARNESS_CURRICULUM") in JUDGE_RETRY_STAGES:
        raw = str(C3_JUDGE_RETRIES)
    if raw is None:
        return None
    retries = int(raw)
    if retries < 0:
        raise ValueError("HARNESS_JUDGE_TRANSPORT_RETRIES must be nonnegative")
    return retries
