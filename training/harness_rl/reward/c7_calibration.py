"""Selection over externally reviewed, fixed-score calibration comparisons."""

from __future__ import annotations

from statistics import mean
from typing import Any, Mapping, Sequence

from harness_rl.schema.rubric_training import finite_number


def choose_configuration(
    candidates: Sequence[Mapping[str, Any]], *, calibration_cases: Sequence[str]
) -> dict[str, Any]:
    """Choose highest calibration accuracy; ties prefer the fewest changes.

    The caller owns blinded labels, case splitting and preregistered ability
    floors. This pure function does not manufacture expert evidence.
    """
    cases = set(calibration_cases)
    if len(cases) < 32 or len(cases) != len(calibration_cases):
        raise ValueError("at least 32 independent calibration cases are required")
    if not 1 <= len(candidates) <= 8:
        raise ValueError("calibration grid must contain one to eight candidates")
    names = [c["name"] for c in candidates]
    if len(names) != len(set(names)) or "baseline" not in names:
        raise ValueError("unique candidates including the baseline are required")
    results = []
    for candidate in candidates:
        changes = candidate["changes"]
        if (
            type(changes) is not int
            or changes < 0
            or (candidate["name"] == "baseline" and changes != 0)
        ):
            raise ValueError("invalid change count")
        outcomes = candidate["outcomes"]
        if set(outcomes) != cases:
            raise ValueError("candidate outcomes must use exactly the frozen calibration cases")
        for score in outcomes.values():
            finite_number(score, "preference accuracy")
            if score not in (0, 0.5, 1):
                raise ValueError("invalid preference agreement")
        if type(candidate["floors_passed"]) is not bool:
            raise ValueError("ability floor verdict is required")
        results.append(
            {
                "name": candidate["name"],
                "accuracy": mean(outcomes.values()),
                "changes": changes,
                "floors_passed": candidate["floors_passed"],
            }
        )
    eligible = [r for r in results if r["floors_passed"]]
    baseline = next(r for r in results if r["name"] == "baseline")
    if not baseline["floors_passed"]:
        raise ValueError("baseline floors failed; protocol requires reconciliation")
    selected = min(eligible, key=lambda r: (-r["accuracy"], r["changes"], r["name"]))
    return {
        "selected": selected["name"],
        "candidates": results,
        "independent_cases": len(cases),
        "split": "calibration",
    }
