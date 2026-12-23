"""Patient observations and shared outcome factors for admitted R19 training groups."""

from __future__ import annotations

from statistics import mean, median
from typing import Any, Mapping, Sequence

from harness_rl.reward.r19 import Candidate, Item, unit
from harness_rl.reward.r19_patient_judge import K_ITEMS


def state_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: state[key] if _point(state.get(key)) else None
        for key in ("alliance", "emotion_negativity")
    }


def _point(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= 100


def summarize(trace: dict[str, Any], *, required: bool) -> dict[str, Any]:
    initial = trace.get("initial", {})
    events = trace.get("turns", [])
    replies = [event for event in events if event.get("kind", "reply") == "reply"]
    count = len(replies)
    tail = [row.get("emotion_negativity") for row in replies[-3:]]
    start = initial.get("emotion_negativity")
    complete = len(events) == trace.get("turn_count") and all(
        e.get("turn") == i for i, e in enumerate(events)
    )
    reason = ""
    if (
        not complete
        or not _point(start)
        or not all(_point(row.get("emotion_negativity")) for row in replies)
    ):
        reason = "missing_or_invalid_state"
    elif count < 3:
        reason = "short_session"
    stats = dict(
        N0=start if _point(start) else None,
        N_tail=tail,
        replies=count,
        J=None if reason else start - median(tail),
        J_missing=reason,
    )
    if not required:
        return stats
    if not complete or trace.get("ended_by") not in {
        "context_budget",
        "patient_end",
        "patient_farewell",
        "turn_cap",
        "counselor_end",
    }:
        raise ValueError("incomplete patient trace")
    alliance = initial.get("alliance")
    if not _point(alliance):
        raise ValueError("missing initial alliance")
    run = longest = 0
    previous_distress = False
    distress = False
    for i, event in enumerate(events):
        kind = event.get("kind", "reply")
        if kind in ("format_retry", "close"):
            if kind == "close" and (i != len(events) - 1 or trace["ended_by"] != "counselor_end"):
                raise ValueError("invalid counselor termination")
            run = 0
            previous_distress = False
            continue
        delta = event.get("deltas")
        if (
            kind != "reply"
            or type(event.get("format_ok")) is not bool
            or not _point(event.get("alliance"))
            or not isinstance(delta, (list, tuple))
            or len(delta) != 3
            or not all(type(x) is int and -10 <= x <= 10 for x in delta)
        ):
            raise ValueError("invalid patient reply observation")
        a, r, n = delta
        rupture = event["format_ok"] and a <= -2 and r >= 2
        run = run + 1 if rupture else 0
        longest = max(run, longest)
        distressed = rupture and n >= 2
        distress |= previous_distress and distressed
        previous_distress = distressed
    if not events or (trace["ended_by"] == "counselor_end" and events[-1].get("kind") != "close"):
        raise ValueError("missing patient termination event")
    if (
        trace["ended_by"] in ("patient_end", "patient_farewell")
        and events[-1].get("kind", "reply") != "reply"
    ):
        raise ValueError("missing terminal patient reply")
    if count < 3 and trace["ended_by"] == "context_budget":
        raise ValueError("truncated short patient trace")
    gain = (
        None
        if count < 3
        else max(0, min(1, (median(e["alliance"] for e in replies[-3:]) - alliance) / 10))
    )
    return {**stats, "P": -min(1, max(0, longest - 1) / 2), "E": -int(distress), "G": gain}


def patient_factors(
    records: Sequence[dict[str, Any]],
    candidates: Sequence[Candidate],
    items: Mapping[str, Item],
    common: Sequence[str],
) -> list[dict[str, Any]]:
    clusters = [[i for i in common if items[i].cluster == cluster] for cluster in ("O2", "O3")]
    stats = [row["patient_observation"] for row in records]
    for observation in stats:
        if not isinstance(observation, dict) or observation.get("invalid"):
            raise ValueError("invalid patient collection")
        count = observation["replies"]
        if type(count) is not int or count < 0 or (observation["G"] is None) != (count < 3):
            raise ValueError("invalid patient observation count or gain")
        if observation["G"] is not None:
            unit(observation["G"])
        if (
            type(observation["P"]) not in (int, float)
            or observation["P"] not in (0, -0.5, -1)
            or type(observation["E"]) is not int
            or observation["E"] not in (0, -1)
            or (observation["E"] and not observation["P"])
        ):
            raise ValueError("invalid P/E observation")
    short = any(s["G"] is None for s in stats)
    h_reason = "short_session" if short else "" if any(clusters) else "no_collaboration_cluster"
    keys = set(K_ITEMS)
    for row in records:
        if set(row.get("k_scores", {})) != keys:
            raise ValueError("missing or extra K item")
    retained = []
    for key in sorted(keys):
        statuses = set()
        for row in records:
            obs = row["k_scores"][key]
            status = obs["status"]
            raw = obs["raw_score"]
            if (
                obs["evidence_valid"] is not True
                or not isinstance(obs["reason"], str)
                or not obs["reason"].strip()
            ):
                raise ValueError("invalid K evidence")
            if status == "scored":
                if type(raw) is not int or raw not in (0, 1, 2) or obs["opportunity"] is not True:
                    raise ValueError("invalid K score or opportunity")
            elif status != "na" or raw is not None or obs["opportunity"] is not False:
                raise ValueError("invalid K score or opportunity")
            statuses.add(status)
        if len(statuses) != 1:
            raise ValueError("mixed K applicability")
        if "scored" in statuses:
            retained.append(key)
    result = []
    for row, c, s in zip(records, candidates, stats):
        h = None
        if not h_reason:
            collaboration = mean(
                mean(items[i].normalize(c.scores[i].raw_score) for i in cluster)
                for cluster in clusters
                if cluster
            )  # type: ignore[arg-type]
            h = unit(row["components"]["completion"]) * collaboration * s["G"]
        k = mean(row["k_scores"][key]["raw_score"] / 2 for key in retained) if retained else None
        available = [v for v in (h, k) if v is not None]
        y = mean(available) if available else None
        gate = 1 + 0.20 * s["P"] + 0.05 * s["E"]
        result.append(
            dict(
                **s,
                H=h,
                H_missing=h_reason,
                K=k,
                K_items=retained,
                Y=y,
                g=gate,
                gY=None if y is None else gate * y,
            )
        )
    return result


def compose_patient(
    protocol: float, native_unit_protocol: float, count: int, patient: float
) -> float:
    """Restore the product of smoothed native factors from their unit-protocol mean."""
    return unit(protocol) * (native_unit_protocol**count * (0.1 + 0.9 * unit(patient))) ** (
        1 / (count + 1)
    )
