"""Read-only native R18 inventory and restricted evidence resolution.

The legacy filename/session conventions below are verified against Relax
6d9ecdf and the R18 producer. Unknown or ambiguous identities are excluded
from update/group claims, never inferred from file order or mtime.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, pvariance
from typing import Any, Mapping

from harness_rl.schema.rubric_training import finite_number
from harness_rl.util.atomic_io import contained_path


def resolve_artifact(
    root: Path, ref: Mapping[str, str], splits: Mapping[str, str]
) -> dict[str, Any]:
    if (
        ref.get("split") not in ("train", "mining", "calibration")
        or splits.get(ref.get("case_id", "")) != ref["split"]
    ):
        raise ValueError("artifact split is not allowed")
    path = contained_path(root, ref["path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("artifact hash mismatch")
    data = json.loads(raw)
    if data.get("case_id") != ref["case_id"]:
        raise ValueError("artifact case mismatch")
    segments = data["public_segments"]
    if not isinstance(segments, dict) or any(
        not re.fullmatch(r"t[0-9]+\.[cp]", key)
        or set(value) != {"role", "text"}
        or value["role"] != ("counselor" if key.endswith(".c") else "patient")
        or not isinstance(value["text"], str)
        for key, value in segments.items()
    ):
        raise ValueError("artifact is not a strict public projection")
    return segments


def _read_bound(root: Path, path: Path, inventory: list[dict[str, Any]]) -> dict[str, Any]:
    relative = str(path.relative_to(root))
    raw = contained_path(root, relative).read_bytes()
    inventory.append(
        {"path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    )
    return json.loads(raw)


def _admission_updates(root: Path, inventory: list[dict[str, Any]]) -> dict[str, int]:
    groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for path in sorted((root / "admissions").glob("*.json")):
        row = _read_bound(root, path, inventory)
        match = re.fullmatch(r"agentic_session_[0-9]+_([0-9]+)_([0-9]+)", row.get("session_id", ""))
        update = row.get("completed_updates")
        if match and type(update) is int and update >= 0:
            groups[match[1]].append((int(match[2]), update))
    return {
        group: rows[0][1]
        for group, rows in groups.items()
        if len(rows) == 8
        and {r[0] for r in rows} == set(range(8))
        and len({r[1] for r in rows}) == 1
    }


def _item_scores(metrics: Mapping[str, Any]) -> dict[str, float | None]:
    result = {}
    for name, applicable in metrics.items():
        if not name.startswith("r16_item_") or not name.endswith("_applicable"):
            continue
        key = name[: -len("_applicable")]
        if type(applicable) is not int or applicable not in (0, 1):
            raise ValueError("invalid historical applicability")
        value = metrics.get(key) if applicable else None
        if value is not None:
            finite_number(value, key)
            if value not in (0, 0.5, 1):
                raise ValueError("invalid historical anchor")
        result[key[len("r16_item_") :]] = value
    return result


def inspect_native_history(root: Path, *, expected_stage: str = "C6") -> dict[str, Any]:
    """Inventory one explicit run; return aggregate data and hashes, no raw speech.

    This is historical diagnosis only. It does not relabel train as calibration,
    generate an admitted bundle, or supply historical samples to an optimizer.
    """
    root = root.resolve()
    inventory: list[dict[str, Any]] = []
    config = _read_bound(root, root / "resolved_config.json", inventory)
    if (
        expected_stage != "C6"
        or config.get("HARNESS_CURRICULUM") != "C6"
        or config.get("HARNESS_R18") != "1"
    ):
        raise ValueError("historical source must be verified R18 C6")
    updates = _admission_updates(root, inventory)
    groups: dict[tuple[str, str], list[dict[str, float | None]]] = defaultdict(list)
    item_counts: dict[str, Counter] = defaultdict(Counter)
    factor_values: dict[str, list[float]] = defaultdict(list)
    per_update: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    group_cases: dict[str, set[str]] = defaultdict(set)
    cases = set()
    missing = Counter()
    versions = Counter()
    for path in sorted((root / "episodes").glob("train_*.json")):
        try:
            row = _read_bound(root, path, inventory)
        except json.JSONDecodeError:
            missing["malformed_episode_json"] += 1
            continue
        audit = row.get("r16_audit", {})
        if audit.get("stage") != "C6" or not audit.get("version"):
            missing["stage_or_reward_identity"] += 1
            continue
        case = row.get("persona_id")
        match = re.fullmatch(r"train_([0-9]+)_(.+)_[a-zA-Z0-9]+\.json", path.name)
        if not match or match[2] != case:
            missing["case_or_group_identity"] += 1
            continue
        versions[audit["version"]] += 1
        cases.add(case)
        scores = _item_scores(row.get("metrics", {}))
        if not scores:
            missing["item_scores"] += 1
        for key, value in scores.items():
            item_counts[key]["unscored" if value is None else str(float(value))] += 1
        for key, value in row.get("r16_factors", {}).items():
            finite_number(value, key)
            factor_values[key].append(value)
        group = match[1]
        if group not in updates:
            missing["unambiguous_admission"] += 1
            continue
        groups[(group, audit["version"])].append(scores)
        group_cases[group].add(case)
        for key, value in scores.items():
            if value is not None:
                per_update[audit["version"]][updates[group]][key].append(value)
    complete = tied = 0
    comparable: Counter = Counter()
    variable: Counter = Counter()
    group_versions: Counter = Counter(group for group, _ in groups)
    missing["mixed_case_groups"] = sum(len(cases) != 1 for cases in group_cases.values())
    observed_updates = sorted({update for series in per_update.values() for update in series})
    for (group, _), rows in groups.items():
        if len(rows) != 8 or group_versions[group] != 1 or len(group_cases[group]) != 1:
            continue
        complete += 1
        common = set.intersection(*(set(row) for row in rows)) if rows else set()
        variances = []
        for item in common:
            values = [row[item] for row in rows]
            if any(v is None for v in values):
                continue
            variance = pvariance(values)
            comparable[item] += 1
            variable[item] += variance > 1e-8
            variances.append(variance)
        tied += bool(variances) and all(v <= 1e-8 for v in variances)
    return {
        "source_run": root.name,
        "stage": "C6",
        "source_split": "historical_train",
        "independent_cases": len(cases),
        "reward_versions": dict(versions),
        "update_range": [min(observed_updates), max(observed_updates)]
        if observed_updates
        else None,
        "observed_updates": observed_updates,
        "missing": dict(missing),
        "groups": {"observed": len(groups), "complete": complete, "all_tied": tied},
        "items": {
            key: {
                "scores": {"0": c["0.0"], "0.5": c["0.5"], "1": c["1.0"]},
                "unscored": c["unscored"],
                "comparable_groups": comparable[key],
                "variable_groups": variable[key],
            }
            for key, c in item_counts.items()
        },
        "factor_means": {key: mean(values) for key, values in factor_values.items()},
        "per_version_update_item_means": {
            version: {
                str(update): {
                    key: {"mean": mean(values), "n": len(values)} for key, values in items.items()
                }
                for update, items in series.items()
            }
            for version, series in per_update.items()
        },
        "actual_advantages": "unknown",
        "policy_sync_identity": "not_saved_per_episode",
        "limitations": [
            "No individual session-to-transcript join; exactly-eight groups only.",
            "Historical train is not independent calibration.",
            "Missing/NA cannot always be separated in legacy metrics.",
            "Mixed-case means are descriptive, not causal progress or mastery.",
        ],
        "inventory": inventory,
    }
