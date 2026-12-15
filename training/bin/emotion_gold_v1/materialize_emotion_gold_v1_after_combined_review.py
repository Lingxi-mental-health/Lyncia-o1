#!/usr/bin/env python3
"""Materialize reviewed direct slots while preserving the 127 locked candidates."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def scenario(value: dict) -> dict:
    return {"scenario": value["scenario"], "population_tags": value.get("population_tags", []),
            "life_event": value.get("life_event", ""),
            "scenario_evidence": value.get("scenario_evidence", value.get("evidence", "")),
            "confidence": value["confidence"]}


def build(slot: dict, reviewed: dict) -> dict:
    source = slot["source"]
    return {"id": slot["id"], "text": source["text"], "label": slot["label"],
            "speaker": slot["speaker"], "context": source.get("context", []),
            "background": source.get("background"),
            "case_scenario": scenario(slot["source_case_scenario"]),
            "utterance_scenario": scenario(slot["source_utterance_scenario"]),
            "target_scenario": slot["target_scenario"],
            "construction": {"method": "direct", "source_candidate_id": slot["source_candidate_id"],
                             "text_modified": False},
            "source": {key: source.get(key) for key in ("corpus", "dialog_id", "turn_id", "turn_index",
                                                          "context_window_version")},
            "split_group": slot["split_group"],
            "review": {"gold_status": "model_reviewed_candidate",
                       "source_disposition": "direct_candidate",
                       "resolution": reviewed["resolved"], "model_votes": reviewed["votes"],
                       "manual_review": None}}


def validate(rows: list[dict], expected: int, require_context: bool = False) -> None:
    errors = []
    if len(rows) != expected: errors.append(f"expected {expected}, got {len(rows)}")
    if len({r["id"] for r in rows}) != len(rows): errors.append("duplicate ids")
    if len({r["split_group"] for r in rows}) != len(rows): errors.append("duplicate split groups")
    for row in rows:
        if row["construction"]["method"] == "direct" and row["construction"]["text_modified"]:
            errors.append(f"{row['id']}: direct text modified")
        if row["target_scenario"] != row["utterance_scenario"]["scenario"]:
            errors.append(f"{row['id']}: target scenario mismatch")
        speaker = row["speaker"]
        if not isinstance(speaker.get("age"), int) or speaker.get("gender") not in {"female", "male"}:
            errors.append(f"{row['id']}: invalid explicit demographics")
        if not row.get("text") or not row.get("background") or (require_context and not row.get("context")):
            errors.append(f"{row['id']}: missing content")
    if errors: raise ValueError("\n".join(errors))


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path,
                    default=BASE / "gap_plan.after_combined_review.provisional.json")
    ap.add_argument("--merged", type=Path, default=BASE / "raw_candidates_combined.merged.jsonl")
    ap.add_argument("--locked", type=Path, default=BASE / "u18_locked_candidates.jsonl")
    ap.add_argument("--new-direct-out", type=Path,
                    default=BASE / "direct_candidates.after_combined_review.new275.jsonl")
    ap.add_argument("--direct-out", type=Path,
                    default=BASE / "direct_candidates.after_combined_review.jsonl")
    ap.add_argument("--all-out", type=Path,
                    default=BASE / "materialized_candidates.after_combined_review.jsonl")
    args = ap.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    merged = {r["id"]: r for r in jsonl(args.merged)}
    locked = {r["id"]: r for r in jsonl(args.locked)}
    completed_ids = {r["id"] for r in plan["rows"] if r["status"] == "completed_candidate"}
    if completed_ids != set(locked):
        raise ValueError(f"locked/plan mismatch: locked={len(locked)} plan={len(completed_ids)}")

    new_direct = []
    for slot in plan["rows"]:
        if slot["method"] != "direct" or slot["status"] != "ready": continue
        reviewed = merged[slot["source_candidate_id"]]
        if reviewed["status"] != "accepted_candidate":
            raise ValueError(f"{slot['id']}: source is not accepted")
        new_direct.append(build(slot, reviewed))
    locked_direct = [locked[r["id"]] for r in plan["rows"]
                     if r["status"] == "completed_candidate" and r["method"] == "direct"]
    locked_all = [locked[r["id"]] for r in plan["rows"] if r["status"] == "completed_candidate"]
    direct = locked_direct + new_direct
    materialized = locked_all + new_direct
    validate(new_direct, 275, require_context=True); validate(direct, 372); validate(materialized, 402)
    write(args.new_direct_out, new_direct); write(args.direct_out, direct); write(args.all_out, materialized)
    print(json.dumps({"new_direct": len(new_direct), "all_direct": len(direct),
                      "all_materialized": len(materialized),
                      "labels": dict(Counter(r["label"] for r in direct)),
                      "corpora": dict(Counter(r["source"]["corpus"] for r in direct))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
