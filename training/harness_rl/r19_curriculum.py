"""Counter-based difficulty curriculum: no process RNG or completion-order state."""

from __future__ import annotations

from itertools import product
from math import prod
import hashlib
import json
from typing import Any, Mapping

FORMAL_UPDATES = dict(C1=50, C2=100, C3=100, C4=200, C5=200, C6=200)
LEVELS = ("easy", "medium", "hard")
VERSION = "r19-difficulty/1"
DEFAULT: dict[str, Any] = {
    "version": VERSION,
    "seed": 1904,
    "max_waves": 4,
    "wave_timeout_s": 7200,
    "schedule": {
        "C1": [[0, [50, 40, 10]]],
        "C2": [[0, [50, 40, 10]]],
        "C3": [[0, [50, 40, 10]], [25, [30, 50, 20]]],
        "C4": [[0, [30, 50, 20]], [75, [25, 50, 25]], [175, [20, 50, 30]]],
        "C5": [[0, [20, 50, 30]], [75, [20, 40, 40]]],
        "C6": [[0, [20, 40, 40]], [75, [20, 30, 50]]],
    },
}


def formal_turn_cap(stage: str, completed_updates: int) -> int:
    """Single-session limit for the next formal rollout at this stage."""
    if type(completed_updates) is not int or completed_updates < 0:
        raise ValueError("invalid formal curriculum update")
    if stage == "C4":
        return 24 if completed_updates < 100 else 36
    if stage == "C5":
        return 36 if completed_updates < 100 else 45
    from harness_rl.schema.curriculum import R18_CURRICULUM

    return R18_CURRICULUM[stage]["max_turns"]


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def validate(config: Mapping[str, Any]) -> None:
    if set(config) != set(DEFAULT) or config["version"] not in (VERSION, "r19-difficulty/c6-s299"):
        raise ValueError("unsupported difficulty configuration")
    for key, low, high in (
        ("seed", 0, 2**32 - 1),
        ("max_waves", 1, 100),
        ("wave_timeout_s", 1, 86400),
    ):
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError("invalid difficulty " + key)
    if set(config["schedule"]) != set(DEFAULT["schedule"]):
        raise ValueError("difficulty requires C1-C6 schedule")
    for stage, entries in config["schedule"].items():
        previous = -1
        for start, weights in entries:
            if type(start) is not int or start <= previous or start >= FORMAL_UPDATES[stage]:
                raise ValueError("invalid difficulty boundary")
            if (
                len(weights) != 3
                or any(type(w) is not int or w < 0 for w in weights)
                or sum(weights) != 100
            ):
                raise ValueError("difficulty weights must sum to 100")
            previous = start
        if not entries or entries[0][0] != 0:
            raise ValueError("difficulty schedule must start at zero")


def quotas(config: Mapping[str, Any], stage: str, update: int, groups: int = 24) -> dict[str, Any]:
    """Recompute integer credit carry exactly; checkpoint needs only the bound counter."""
    validate(config)
    if type(groups) is not int or groups <= 0:
        raise ValueError("invalid group quota")
    if stage not in config["schedule"] or type(update) is not int or update < 0:
        raise ValueError("invalid difficulty stage/update")
    limit = (
        300
        if stage == "C6" and config["version"] == "r19-difficulty/c6-s299"
        else FORMAL_UPDATES[stage]
    )
    if update >= limit:
        raise ValueError("difficulty update outside stage")
    credits = [0, 0, 0]
    counts = [0, 0, 0]
    for step in range(update + 1):
        weights = next(w for start, w in reversed(config["schedule"][stage]) if start <= step)
        credits = [c + groups * w for c, w in zip(credits, weights)]
        counts = [0, 0, 0]
        for _ in range(groups):
            k = max(range(3), key=lambda i: (credits[i], -i))
            counts[k] += 1
            credits[k] -= 100
    return {"counts": dict(zip(LEVELS, counts)), "credits": credits, "completed_updates": update}


def refill_demand(
    missing: Mapping[str, int], rates: Mapping[str, float], confidence: float
) -> dict[str, int]:
    """Bounded binomial capacity model; union bound allocates risk across strata."""
    from math import comb

    if not 0 < confidence < 1:
        raise ValueError("invalid refill confidence")
    active = sum(n > 0 for n in missing.values())
    target = 1 - (1 - confidence) / max(1, active)
    result = {}
    for level, needed in missing.items():
        result[level] = 0
        if not needed:
            continue
        p = rates[level]
        for n in range(needed, 31):
            failure = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(needed))
            if failure <= 1 - target:
                break
        result[level] = n
    return result


def wave_plan(
    config: Mapping[str, Any],
    stage: str,
    update: int,
    wave: int,
    missing: Mapping[str, int],
    dataset_size: int,
    *,
    legacy_full_wave: bool = False,
    pass_rates: Mapping[str, float] | None = None,
    refill_confidence: float | None = None,
) -> list[dict[str, Any]]:
    """Bounded candidates; randomize slots while preserving difficulty replenishment."""
    validate(config)
    quotas(config, stage, update)
    if type(wave) is not int or not 0 <= wave < config["max_waves"] or dataset_size <= 0:
        raise ValueError("invalid difficulty wave/dataset")
    if set(missing) != set(LEVELS) or any(type(n) is not int or n < 0 for n in missing.values()):
        raise ValueError("invalid missing quotas")
    slots = [level for level in LEVELS for _ in range(missing[level])]
    if not slots or len(slots) > 24:
        raise ValueError("wave requires 1-24 missing groups")
    # Thirty candidates at most, retaining oversampling only in requested strata.
    size = 30 if legacy_full_wave else (5 * len(slots) + 3) // 4
    demand = dict(missing)
    if wave and pass_rates is not None:
        from math import ceil

        if set(pass_rates) != set(LEVELS) or not all(0 < p <= 1 for p in pass_rates.values()):
            raise ValueError("invalid refill pass rates")
        demand = (
            refill_demand(missing, pass_rates, refill_confidence)
            if refill_confidence is not None
            else {k: ceil(missing[k] / pass_rates[k]) for k in LEVELS}
        )
        size = min(30, sum(demand.values()))
    while len(slots) < size:
        level = max(
            (k for k in LEVELS if missing[k]), key=lambda k: demand[k] / (slots.count(k) + 1)
        )
        slots.append(level)
    key = [config["seed"], stage, update, wave]
    slots = [
        level for _, level in sorted((digest([key, i]), level) for i, level in enumerate(slots))
    ]
    result = []
    for slot, level in enumerate(slots):
        draw = (update * config["max_waves"] + wave) * 30 + slot
        result.append(
            {
                "group_index": draw,
                "draw_id": draw,
                "stage": stage,
                "update": update,
                "wave": wave,
                "difficulty": level,
                "row_index": int(digest([key, slot, "case"]), 16) % dataset_size,
            }
        )
    return result


def select_groups(
    plans: list[dict[str, Any]], valid: set[int], target: Mapping[str, int]
) -> list[int]:
    """Select by frozen candidate order, never by completion speed."""
    counts = dict.fromkeys(LEVELS, 0)
    selected = []
    for row in sorted(plans, key=lambda x: x["group_index"]):
        level = row["difficulty"]
        if row["group_index"] in valid and counts[level] < target[level]:
            selected.append(row["group_index"])
            counts[level] += 1
    return selected


def certain_refill(
    config: Mapping[str, Any],
    stage: str,
    update: int,
    next_wave: int,
    dataset_size: int,
    plans: list[dict[str, Any]],
    outcomes: Mapping[int, bool],
    target: Mapping[str, int],
    *,
    full_wave: bool = False,
    pass_rates: Mapping[str, float] | None = None,
    refill_confidence: float | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Intersect the canonical next wave across all reachable deficit vectors."""
    valid = dict.fromkeys(LEVELS, 0)
    pending = dict.fromkeys(LEVELS, 0)
    for plan in plans:
        index, level = plan["group_index"], plan["difficulty"]
        if index not in outcomes:
            pending[level] += 1
        elif outcomes[index]:
            valid[level] += 1
    upper = {k: max(0, target[k] - valid[k]) for k in LEVELS}
    lower = {k: max(0, upper[k] - pending[k]) for k in LEVELS}
    ranges = [range(lower[k], upper[k] + 1) for k in LEVELS]
    combinations = prod(map(len, ranges))
    if diagnostics is not None:
        diagnostics.update(lower=lower, upper=upper, combinations=combinations)
    # High uncertainty is inexpensive to revisit after the next group completes.
    if not any(lower.values()) or combinations > 32:
        if diagnostics is not None:
            diagnostics["reason"] = (
                "no_certain_deficit" if not any(lower.values()) else "combination_limit"
            )
        return []
    common = None
    for vector in product(*ranges):
        candidates = wave_plan(
            config,
            stage,
            update,
            next_wave,
            dict(zip(LEVELS, vector)),
            dataset_size,
            legacy_full_wave=full_wave,
            pass_rates=pass_rates,
            refill_confidence=refill_confidence,
        )
        rows = {p["group_index"]: p for p in candidates if lower[p["difficulty"]]}
        if common is None:
            common = rows
        else:
            common = {i: p for i, p in common.items() if rows.get(i) == p}
        if not common:
            break
    if diagnostics is not None:
        diagnostics.update(
            reason="proven" if common else "no_common_identity", groups=len(common or {})
        )
    return list((common or {}).values())
