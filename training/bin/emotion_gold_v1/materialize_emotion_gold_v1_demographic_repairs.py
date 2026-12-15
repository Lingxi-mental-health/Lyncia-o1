#!/usr/bin/env python3
"""Apply 82 independently accepted repairs into a new 1,500-row candidate artifact."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

BASE = Path("artifacts/emotion_gold_set_v1")
SOURCE = BASE / "emotion_gold_set_v1.candidates.jsonl"
REPAIRS = BASE / "demographic_repair_full82.sol.jsonl"
REVIEWS = BASE / "demographic_repair_full82.gemini37.review.jsonl"
OUT = BASE / "emotion_gold_set_v1.candidates.demographic_repaired.jsonl"
STATS = BASE / "emotion_gold_set_v1.candidates.demographic_repaired.stats.json"
ROLES = ["Supporter", "Seeker", "Supporter", "Seeker", "Supporter"]


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def distribution(rows):
    return {
        "labels": Counter(row["label"] for row in rows),
        "methods": Counter(row["construction"]["method"] for row in rows),
        "ages": Counter(row["speaker"]["age_group"] for row in rows),
        "genders": Counter(row["speaker"]["gender"] for row in rows),
        "scenarios": Counter(row["target_scenario"] for row in rows),
    }


def main():
    original = load(SOURCE)
    repairs = {row["id"]: row for row in load(REPAIRS) if row.get("status") == "ok"}
    reviews = {row["id"]: row for row in load(REVIEWS) if row.get("status") == "ok"}
    if len(repairs) != 82 or set(repairs) != set(reviews):
        raise ValueError("expected the same 82 successful repairs and reviews")
    output = []
    for source_row in original:
        if source_row["id"] not in repairs:
            output.append(source_row)
            continue
        repair, review_row = repairs[source_row["id"]], reviews[source_row["id"]]
        audit = review_row["review"]
        if audit["decision"] != "pass" or audit["observed_label"] != source_row["label"]:
            raise ValueError(f"unaccepted repair: {source_row['id']}")
        target, value = repair["target"], repair["repaired"]
        if (target["label"] != source_row["label"] or target["speaker"] != source_row["speaker"]
                or target["target_scenario"] != source_row["target_scenario"]):
            raise ValueError(f"slot changed: {source_row['id']}")
        row = deepcopy(source_row)
        row.update({"text": value["text"], "background": value["background"], "context": value["context"],
                    "case_scenario": {"scenario": value["case_scenario"]},
                    "utterance_scenario": {"scenario": target["target_scenario"]}})
        construction = row["construction"]
        if construction["method"] == "synthetic" and "event_card" in construction:
            construction["source_event_card"] = construction.pop("event_card")
            construction["event_card_demographic_policy"] = (
                "Original source-card demographic and life-stage details may be superseded by the target slot; "
                "non-demographic event core and forbidden additions remain binding.")
        construction["pre_repair_generation"] = {key: construction.get(key) for key in
                                                   ("provider", "model", "prompt_version", "usage")}
        construction.update({"change_summary": value["change_summary"],
                             "demographic_adaptation": value["demographic_adaptation"],
                             "repair_provider": repair["provider"], "repair_model": repair["model"],
                             "repair_prompt_version": repair["prompt_version"], "repair_usage": repair["usage"]})
        row["review"]["demographic_repair"] = {
            "status": "accepted", "prior_audit": repair["audit_basis"], "acceptance": audit,
            "provider": review_row["provider"], "model": review_row["model"],
            "prompt_version": review_row["prompt_version"], "usage": review_row["usage"]}
        output.append(row)
    if len(output) != 1500 or len({row["id"] for row in output}) != 1500:
        raise ValueError("candidate count/id invariant failed")
    if distribution(original) != distribution(output):
        raise ValueError("quota distribution changed")
    for row in output:
        if row["id"] in repairs and [turn["speaker"] for turn in row["context"]] != ROLES:
            raise ValueError(f"invalid context roles: {row['id']}")
    if len({row["text"] for row in output}) < len({row["text"] for row in original}):
        raise ValueError("new duplicate target text introduced by repair")
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
    d = distribution(output)
    stats = {"total": len(output), "repaired": len(repairs),
             **{key: dict(value) for key, value in d.items()}}
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"total={len(output)} repaired={len(repairs)} out={OUT}")


if __name__ == "__main__": main()
