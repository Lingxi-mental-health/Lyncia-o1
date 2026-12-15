#!/usr/bin/env python3
"""Classify grounded candidates after independent review without mutating candidates."""

import json
from collections import Counter
from pathlib import Path


BASE = Path("artifacts/emotion_gold_set_v1")
CANDIDATES = BASE / "event_card_dialogue_full382.sol.jsonl"
REVIEWS = BASE / "event_card_dialogue_full382.gemini37.review.jsonl"
OUT = BASE / "event_card_dialogue_full382.disposition.jsonl"
STATS = BASE / "event_card_dialogue_full382.disposition.stats.json"


def main() -> None:
    candidates = {row["id"]: row for row in map(json.loads, CANDIDATES.read_text().splitlines())}
    reviews = {row["id"]: row for row in map(json.loads, REVIEWS.read_text().splitlines()) if row.get("status") == "ok"}
    rows = []
    for candidate_id, candidate in candidates.items():
        audit = reviews[candidate_id]["review"]
        if audit["decision"] == "pass":
            disposition = "keep"
            reason = "independent_review_pass"
        elif (audit["observed_label"] != candidate["label"] or not audit["is_current_emotion"]
              or not audit["is_single_emotion"] or audit["forbidden_addition_detected"]):
            disposition = "replace_event_card"
            reason = "emotion_or_forbidden_fact_failure"
        else:
            disposition = "remap_or_rework"
            reason = "demographic_event_card_or_local_quality_failure"
        rows.append({"id": candidate_id, "label": candidate["label"], "speaker": candidate["speaker"],
                     "source_candidate_id": candidate["source_candidate_id"], "disposition": disposition,
                     "reason": reason, "gemini_decision": audit["decision"], "gemini_issues": audit["issues"]})
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    stats = {"total": len(rows), "disposition": dict(Counter(row["disposition"] for row in rows)),
             "gemini_decision": dict(Counter(row["gemini_decision"] for row in rows))}
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
