#!/usr/bin/env python3
"""Prepare all 82 non-pass demographic/life-stage cases for repair."""

import json
from pathlib import Path

BASE = Path("artifacts/emotion_gold_set_v1")


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def target(row):
    return {key: row[key] for key in ("label", "speaker", "target_scenario", "interaction_style",
                                      "difficulty", "challenge_type", "confusable_label", "lexical_mode")}


def main():
    synthetic = {row["id"]: row for row in load(BASE / "event_card_dialogue_full382.sol.jsonl")}
    synthetic_reviews = {row["id"]: row["review"] for row in
                         load(BASE / "event_card_dialogue_full382.gemini37.review.jsonl")
                         if row.get("status") == "ok" and row["review"]["decision"] != "pass"}
    adapted_pool = {}
    for path in (BASE / "adapted_pilot_30.template_heavy.sol.jsonl", BASE / "adapted_difficulty_720.sol.jsonl"):
        for row in load(path):
            if row.get("status") == "ok":
                adapted_pool[row["id"]] = row
    adapted_reviews = {row["id"]: row["review"] for row in
                       load(BASE / "adapted_748.gemini37.demographic_review.jsonl")
                       if row.get("status") == "ok" and row["review"]["decision"] != "pass"}
    rows = []
    for item_id, audit in synthetic_reviews.items():
        row = synthetic[item_id]
        rows.append({"id": item_id, "method": "synthetic", "target": target(row),
                     "current": row["adapted"], "event_card": row["source"]["event_card"], "audit": audit,
                     "source_candidate_id": row["source_candidate_id"], "split_group": row["split_group"]})
    for item_id, audit in adapted_reviews.items():
        row = adapted_pool[item_id]
        rows.append({"id": item_id, "method": "adapted", "target": target(row),
                     "current": row["adapted"], "original_source": row["source"], "audit": audit,
                     "source_candidate_id": row["source_candidate_id"], "split_group": row["split_group"]})
    if len(rows) != 82 or len({row["id"] for row in rows}) != 82:
        raise ValueError(f"expected 82 unique repair rows, got {len(rows)}")
    out = BASE / "demographic_repair_full82.plan.json"
    out.write_text(json.dumps({"version": "emotion-gold-v1-demographic-repair-full82-1",
                               "total": len(rows), "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"rows={len(rows)} synthetic={len(synthetic_reviews)} adapted={len(adapted_reviews)} out={out}")


if __name__ == "__main__": main()
