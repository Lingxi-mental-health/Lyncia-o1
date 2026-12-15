"""Grouped signal diagnostics. Missingness is never a numerical reward."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean, pvariance
from typing import Any, Mapping, Sequence

from harness_rl.schema.rubric_training import content_hash, finite_number


def summarize_groups(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    seen: dict[tuple[str, str, str], str] = {}
    duplicates = 0
    for record in records:
        for field in (
            "run_id",
            "group_id",
            "rollout_id",
            "case_id",
            "bundle_sha256",
            "behavior_policy",
        ):
            if not isinstance(record.get(field), str) or not record[field]:
                raise ValueError(f"missing {field}")
        if type(record.get("update")) is not int or record["update"] < 0:
            raise ValueError("missing actual update identity")
        if record.get("group_size") != 8 or type(record.get("valid")) is not bool:
            raise ValueError("invalid group size/validity")
        key = (record["run_id"], record["group_id"], record["rollout_id"])
        digest = content_hash(record)
        if key in seen:
            if seen[key] != digest:
                raise ValueError("conflicting rollout identity")
            duplicates += 1
            continue
        seen[key] = digest
        groups[key[:2]].append(record)
    item_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    item_groups: dict[str, list[list[float]]] = defaultdict(list)
    incomplete = invalid = 0
    for rows in groups.values():
        identities = {
            (r["case_id"], r["update"], r["bundle_sha256"], r["behavior_policy"]) for r in rows
        }
        if len(identities) != 1:
            raise ValueError("group identity drift between workers")
        if len(rows) > 8:
            raise ValueError("too many group members")
        complete = len(rows) == 8
        incomplete += not complete
        valid = all(r["valid"] for r in rows)
        invalid += not valid
        items = set().union(*(r["items"] for r in rows))
        for item in items:
            entries = [r["items"].get(item, {"status": "missing", "score": None}) for r in rows]
            for entry in entries:
                status = entry.get("status")
                score = entry.get("score")
                if status not in ("scored", "not_applicable", "error", "missing"):
                    raise ValueError("unknown item status")
                if status == "scored":
                    finite_number(score, "item score")
                    if score not in (0, 0.5, 1):
                        raise ValueError("noncanonical item score")
                elif score is not None:
                    raise ValueError("unscored item cannot carry a score")
            item_rows[item].extend(entries)
            if complete and valid and all(e["status"] == "scored" for e in entries):
                item_groups[item].append([e["score"] for e in entries])
    summaries = {}
    for item, entries in item_rows.items():
        scores = [e["score"] for e in entries if e["status"] == "scored"]
        comparable = item_groups[item]
        summaries[item] = {
            "observations": len(entries),
            "scored": len(scores),
            "scored_mean": mean(scores) if scores else None,
            "status_counts": {
                s: sum(e["status"] == s for e in entries)
                for s in ("scored", "not_applicable", "error", "missing")
            },
            "score_counts": {str(s): scores.count(s) for s in (0, 0.5, 1)},
            "comparable_groups": len(comparable),
            "all_zero_groups": sum(all(v == 0 for v in g) for g in comparable),
            "all_half_groups": sum(all(v == 0.5 for v in g) for g in comparable),
            "all_one_groups": sum(all(v == 1 for v in g) for g in comparable),
            "nonzero_variance_groups": sum(pvariance(g) > 1e-8 for g in comparable),
            "mean_group_variance": mean(pvariance(g) for g in comparable) if comparable else None,
        }
    return {
        "groups": len(groups),
        "incomplete_groups": incomplete,
        "invalid_groups": invalid,
        "independent_cases": len({r["case_id"] for rows in groups.values() for r in rows}),
        "duplicates": duplicates,
        "items": summaries,
    }


def saturation_status(batches: Sequence[Mapping[str, bool]]) -> str:
    """A screen is not mastery; three disjoint batches trigger independent audit."""
    if len(batches) != 3 or any(len(batch) < 32 for batch in batches):
        return "insufficient"
    cases = [case for batch in batches for case in batch]
    if len(cases) != len(set(cases)):
        return "insufficient"
    if any(type(value) is not bool for batch in batches for value in batch.values()):
        raise ValueError("saturation batch requires boolean complete-group judgments")
    return (
        "audit_required"
        if all(sum(b.values()) / len(b) >= 0.9 for b in batches)
        else "not_triggered"
    )
