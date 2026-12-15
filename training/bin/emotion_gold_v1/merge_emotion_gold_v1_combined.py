#!/usr/bin/env python3
"""Merge combined blind reviews field-by-field without forcing unresolved votes."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
SEVERE_FLAGS = {"mixed_emotions", "unnatural", "privacy_risk", "label_unclear"}


def latest_ok(path: Path) -> dict[str, dict]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("status") == "ok": result[row["id"]] = row
    return result


def majority(values: list) -> tuple[bool, object | None]:
    counts = Counter(json.dumps(v, ensure_ascii=False, sort_keys=True) for v in values)
    value, count = counts.most_common(1)[0]
    agreed = count >= 2 or len(values) == 2 and count == 2
    return agreed, json.loads(value) if agreed else None


def compact(row: dict) -> dict:
    return {key: row[key] for key in ("annotation", "provider", "model", "prompt_version",
                                      "usage", "attempts", "status") if key in row}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=BASE / "raw_candidates_terra_review.plan.json")
    ap.add_argument("--gemini", type=Path,
                    default=BASE / "raw_candidates_prescreen.gemini37.canonical.jsonl")
    ap.add_argument("--terra", type=Path,
                    default=BASE / "raw_candidates_terra_combined.canonical.jsonl")
    ap.add_argument("--sol", type=Path, default=BASE / "raw_candidates_sol_combined.jsonl")
    ap.add_argument("--sol-canonical", type=Path,
                    default=BASE / "raw_candidates_sol_combined.canonical.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "raw_candidates_combined.merged.jsonl")
    ap.add_argument("--stats", type=Path, default=BASE / "raw_candidates_combined.stats.json")
    ap.add_argument("--human-queue", type=Path,
                    default=BASE / "raw_candidates_combined.human_review.jsonl")
    ap.add_argument("--rejected", type=Path,
                    default=BASE / "raw_candidates_combined.rejected.jsonl")
    args = ap.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    source = {r["id"]: r for r in plan["rows"]}
    gemini, terra, sol = latest_ok(args.gemini), latest_ok(args.terra), latest_ok(args.sol)
    with args.sol_canonical.open("w", encoding="utf-8") as fh:
        for key in sorted(sol): fh.write(json.dumps(sol[key], ensure_ascii=False) + "\n")

    rows = []
    for key in sorted(source):
        votes = [("gemini37", gemini[key]), ("terra", terra[key])]
        if key in sol: votes.append(("sol", sol[key]))
        anns = [row["annotation"] for _, row in votes]
        ga, ta = gemini[key]["annotation"], terra[key]["annotation"]
        sa = sol[key]["annotation"] if key in sol else None
        label_ok, label = majority([a["emotion"]["label"] for a in anns])
        single_ok, single = majority([a["emotion"]["is_single_emotion"] for a in anns])
        # Product rule: Sol is authoritative for demographic/scenario disagreements.
        # Rows without a Sol vote had no such disagreement and keep the agreed dual-review value.
        field_source = sa or ga
        age = field_source["demographics"]["age"]
        age_group = field_source["demographics"]["age_group"]
        gender = field_source["demographics"]["gender"]
        case = field_source["case_scenario"]["scenario"]
        utterance = field_source["utterance_scenario"]["scenario"]
        reasons = []
        if not label_ok: reasons.append("no_majority_emotion_label")
        supporters = [a for a in anns if label is not None and a["emotion"]["label"] == label]
        high_support = sum(a["emotion"]["confidence"] == "high" for a in supporters)
        flags = sorted(set().union(*(set(a["emotion"]["quality_flags"]) for a in supporters)))
        audit_warnings = []
        if ga["emotion"]["label"] != ta["emotion"]["label"]:
            audit_warnings.append("dual_emotion_label_disagreement_resolved_by_sol")
        if not single_ok or single is False: audit_warnings.append("not_suitable_as_single_label")
        if high_support < 2: audit_warnings.append("fewer_than_two_high_confidence_supporters")
        if SEVERE_FLAGS & set(flags): audit_warnings.append("supporting_vote_quality_risk")

        if not label_ok:
            status = "rejected"
        elif not single_ok or single is False:
            status = "rejected"
        elif reasons:
            status = "needs_human_review"
        else:
            status = "accepted_candidate"
        preferred = next((a for a in reversed(anns) if a["emotion"]["label"] == label), anns[0])
        resolved = {"label": label, "age": age, "age_group": age_group,
                    "gender": gender, "case_scenario": case, "utterance_scenario": utterance,
                    "is_single_emotion": single, "supporting_high_confidence_votes": high_support,
                    "quality_flags": flags}
        clean_source = dict(source[key]); clean_source.pop("review_stage", None)
        rows.append({"id": key, "status": status, "review_reasons": reasons,
                     "audit_warnings": audit_warnings,
                     "resolved": resolved, "source": clean_source,
                     "votes": {name: compact(row) for name, row in votes}})

    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows: fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with args.human_queue.open("w", encoding="utf-8") as fh:
        for row in rows:
            if row["status"] == "needs_human_review":
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with args.rejected.open("w", encoding="utf-8") as fh:
        for row in rows:
            if row["status"] == "rejected":
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {"total": len(rows), "status": dict(Counter(r["status"] for r in rows)),
             "resolved_labels": dict(Counter(r["resolved"]["label"] for r in rows)),
             "review_reasons": dict(Counter(x for r in rows for x in r["review_reasons"])),
             "audit_warnings": dict(Counter(x for r in rows for x in r["audit_warnings"])),
             "sol_votes": sum("sol" in r["votes"] for r in rows)}
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
