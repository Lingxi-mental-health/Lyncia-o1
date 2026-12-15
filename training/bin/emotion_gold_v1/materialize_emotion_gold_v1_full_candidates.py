#!/usr/bin/env python3
"""Materialize and merge the 1,500-row emotion-gold-v1 candidate set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
AGE_TARGET = {"13-17": 150, "18-24": 300, "25-39": 375, "40-59": 450, "60+": 225}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def materialize_synthetic(row: dict) -> dict:
    generated = row["adapted"]
    source = row["source"]
    event_card = source["event_card"]
    return {
        "id": row["id"],
        "text": generated["text"],
        "label": row["label"],
        "speaker": row["speaker"],
        "context": generated["context"],
        "background": generated["background"],
        "case_scenario": {"scenario": generated["case_scenario"]},
        "utterance_scenario": {"scenario": row["target_scenario"]},
        "target_scenario": row["target_scenario"],
        "construction": {
            "method": "synthetic",
            "subtype": "source_grounded",
            "text_modified": True,
            "source_candidate_id": source["source_candidate_id"],
            "event_card_support_level": event_card["support_level"],
            "event_card": event_card,
            "change_summary": generated["change_summary"],
            "interaction_style": row["interaction_style"],
            "difficulty": row["difficulty"],
            "challenge_type": row["challenge_type"],
            "confusable_label": row["confusable_label"],
            "lexical_mode": row["lexical_mode"],
            "provider": row["provider"],
            "model": row["model"],
            "prompt_version": row["prompt_version"],
            "usage": row["usage"],
        },
        "source": {
            "corpus": source["corpus"],
            "dialog_id": source["dialog_id"],
            "source_candidate_id": source["source_candidate_id"],
            "source_content_exposed_to_generator": False,
        },
        "split_group": row["split_group"],
        "review": {
            "gold_status": "pending_independent_review",
            "generation_validation": {
                "schema_valid": True,
                "target_demographics_valid": True,
                "context_roles_valid": True,
                "implicit_lexical_gate_valid": True,
            },
        },
    }


def validate(rows: list[dict]) -> dict:
    if len(rows) != 1500:
        raise ValueError(f"expected 1500 rows, got {len(rows)}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate candidate ids")
    if len({row["split_group"] for row in rows}) != len(rows):
        raise ValueError("duplicate split_group")
    required = ("id", "text", "label", "speaker", "context", "background", "case_scenario",
                "utterance_scenario", "target_scenario", "construction", "source", "split_group", "review")
    for row in rows:
        missing = [key for key in required if key not in row or row[key] is None]
        if missing:
            raise ValueError(f"{row.get('id')} missing fields: {missing}")
        if not 0 <= len(row["context"]) <= 5:
            raise ValueError(f"{row['id']} unexpected context length: {len(row['context'])}")
    labels = Counter(row["label"] for row in rows)
    if len(labels) != 15 or set(labels.values()) != {100}:
        raise ValueError(f"invalid label quota: {labels}")
    genders = Counter(row["speaker"]["gender"] for row in rows)
    if genders != {"female": 750, "male": 750}:
        raise ValueError(f"invalid gender quota: {genders}")
    ages = Counter(row["speaker"]["age_group"] for row in rows)
    if ages != AGE_TARGET:
        raise ValueError(f"invalid age quota: {ages}")
    for label in labels:
        subset = [row for row in rows if row["label"] == label]
        if Counter(row["speaker"]["gender"] for row in subset) != {"female": 50, "male": 50}:
            raise ValueError(f"invalid per-label gender quota: {label}")
        if Counter(row["speaker"]["age_group"] for row in subset) != {
                "13-17": 10, "18-24": 20, "25-39": 25, "40-59": 30, "60+": 15}:
            raise ValueError(f"invalid per-label age quota: {label}")
    return {"total": len(rows), "labels": dict(labels), "genders": dict(genders),
            "age_groups": dict(ages), "scenarios": dict(Counter(row["target_scenario"] for row in rows)),
            "methods": dict(Counter(row["construction"]["method"] for row in rows)),
            "synthetic_subtypes": dict(Counter(row["construction"].get("subtype", "none") for row in rows
                                                if row["construction"]["method"] == "synthetic")),
            "review_status": dict(Counter(row["review"]["gold_status"] for row in rows))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE / "materialized_candidates.after_combined_review.jsonl")
    ap.add_argument("--adapted", type=Path, default=BASE / "adapted_difficulty_720.after_human_review.candidates.jsonl")
    ap.add_argument("--synthetic", type=Path, default=BASE / "event_card_dialogue_full382.sol.jsonl")
    ap.add_argument("--downselect", type=Path, default=BASE / "no_emotion_downselect_4.json")
    ap.add_argument("--out", type=Path, default=BASE / "emotion_gold_set_v1.candidates.jsonl")
    ap.add_argument("--stats", type=Path, default=BASE / "emotion_gold_set_v1.candidates.stats.json")
    args = ap.parse_args()
    drops = {row["id"] for row in json.loads(args.downselect.read_text(encoding="utf-8"))["rows"]}
    retained = [row for row in jsonl(args.base) + jsonl(args.adapted) if row["id"] not in drops]
    synthetic = [materialize_synthetic(row) for row in jsonl(args.synthetic) if row.get("status") == "ok"]
    rows = retained + synthetic
    stats = validate(rows)
    stats.update({"version": "emotion-gold-v1-candidates-materialized-1",
                  "downselected_ids": sorted(drops), "candidate_not_final_gold": True})
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
