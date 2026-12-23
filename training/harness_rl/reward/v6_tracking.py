"""Relax rollout log hook: benchmark-scale metrics, no extra judge requests.

Public hook contract: relax.distributed.ray.rollout._log_rollout_data. Returning
False preserves the engine's standard rollout/performance logs.
"""

from __future__ import annotations
import math
from collections import defaultdict
from statistics import mean

PREFIXES = ("psycheval/", "counsel-omnipsyeval/")
_DEFINED_RUN = None


def rollout_metrics(samples):
    values = defaultdict(list)
    for sample in samples:
        metadata = sample.metadata or {}
        if metadata.get("r16_valid") != 1:
            continue
        for key, value in metadata.items():
            if not key.startswith(PREFIXES):
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid benchmark metric " + key)
            if not key.endswith("_items") and not 0 <= value <= 1:
                raise ValueError("benchmark reward/coverage outside [0,1]")
            values[key].append(value)
    result = {key: mean(vals) for key, vals in values.items()}
    for key, vals in values.items():
        if not key.endswith(("_items", "_coverage")):
            result[key + "_samples"] = len(vals)
    return result


def _log(rollout_id, args, samples, extra_metrics, split):
    metrics = rollout_metrics(samples)
    scope = "rollout" if split == "train" else "eval"
    # R16's MetricsService owns a separate W&B run and only registers rollout/*
    # and eval/* axes. Stay within those namespaces; no Relax patch is required.
    metrics = {f"{scope}/benchmarks/{key}": value for key, value in metrics.items()}
    metrics.update(
        {f"{scope}/timing/{key}": value for key, value in timing_metrics(samples).items()}
    )
    if not metrics:
        return False
    from relax.utils.metrics.metric_utils import compute_rollout_step

    step = compute_rollout_step(args, rollout_id)
    axis = "rollout/step" if split == "train" else "eval/step"
    # Groups are metric namespaces in one run, not W&B's single run-group field.
    if getattr(args, "use_wandb", False):
        import wandb

        global _DEFINED_RUN
        run = wandb.run
        if run is not None and _DEFINED_RUN is not run:
            for prefix in PREFIXES:
                for part, step_key in [("rollout", "rollout/step"), ("eval", "eval/step")]:
                    wandb.define_metric(part + "/benchmarks/" + prefix + "*", step_metric=step_key)
            _DEFINED_RUN = run
    if extra_metrics is not None:
        extra_metrics.update(metrics)
    else:
        from relax.utils import tracking_utils

        tracking_utils.log(args, {**metrics, axis: step}, step_key=axis)
    return False


def log_rollout(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    if rollout_extra_metrics is not None:
        rollout_extra_metrics["rollout/timing/rollout_wall_seconds"] = rollout_time
    else:
        from relax.utils import tracking_utils
        from relax.utils.metrics.metric_utils import compute_rollout_step

        tracking_utils.log(
            args,
            {
                "rollout/timing/rollout_wall_seconds": rollout_time,
                "rollout/step": compute_rollout_step(args, rollout_id),
            },
            step_key="rollout/step",
        )
    return _log(rollout_id, args, samples, rollout_extra_metrics, "train")


def timing_metrics(samples):
    values = defaultdict(list)
    for sample in samples:
        metadata = sample.metadata or {}
        for session in metadata.get("agentic_trace", {}).get("harness_sessions", []):
            for key in (
                "episode_seconds",
                "dialogue_seconds",
                "first_policy_wait_seconds",
                "policy_seconds",
                "patient_seconds",
                "scoring_tail_seconds",
            ):
                value = session.get(key)
                if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                    values[key].append(value)
            for kind, row in session.get("judges", {}).items():
                for key in ("calls", "total_seconds", "max_seconds"):
                    value = row.get(key)
                    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                        values[f"judges/{kind}/{key}"].append(value)
    result = {key + "_mean": mean(v) for key, v in values.items()}
    result.update({key + "_max": max(v) for key, v in values.items() if key.endswith("seconds")})
    return result


def log_eval(rollout_id, args, data, extra_metrics=None):
    from harness_rl.reward.eval_reporting import metadata_metrics

    samples = []
    merged = extra_metrics if extra_metrics is not None else {}
    for name, record in data.items():
        if record.get("samples") is None:
            raise ValueError("validation sample metadata missing: " + name)
        samples.extend(record["samples"])
        merged.update(metadata_metrics(record["samples"], name))
    # Relax uses `extra_metrics or {}` for eval, so an empty dict is safe to fill
    # here before the engine adds its standard metrics and flushes the same step.
    if extra_metrics is None:
        # A caller without a shared dictionary still needs the custom metrics.
        from relax.utils import tracking_utils
        from relax.utils.metrics.metric_utils import compute_rollout_step

        _log(rollout_id, args, samples, merged, "validation")
        merged["eval/step"] = compute_rollout_step(args, rollout_id)
        tracking_utils.log(args, merged, step_key="eval/step")
        return False
    return _log(rollout_id, args, samples, merged, "validation")
