"""Numeric episode telemetry for validation; no scoring or training dependencies."""

from collections import defaultdict
import math
from statistics import mean, median


def metadata_metrics(samples, dataset):
    """Match training's present-value aggregation, including failure-rate fields.

    Missing factors (e.g. safety veto short-circuit) are not fabricated. Counts
    expose each metric's denominator. The curriculum gate has separate rules.
    """
    values = defaultdict(list)
    invalid = 0
    for sample in samples:
        for key, value in (sample.metadata or {}).items():
            if not isinstance(key, str) or not key or key.startswith("_"):
                continue
            if not isinstance(value, (int, float)):
                continue
            if not math.isfinite(value):
                invalid += 1
                continue
            values[key].append(float(value))
    output = {}
    for key, items in values.items():
        for stat, value in dict(
            mean=mean(items), median=median(items), min=min(items), max=max(items), count=len(items)
        ).items():
            output[f"eval/{dataset}/{key}/{stat}"] = value
    output[f"eval/{dataset}/metadata_nonfinite_count"] = invalid
    return output
