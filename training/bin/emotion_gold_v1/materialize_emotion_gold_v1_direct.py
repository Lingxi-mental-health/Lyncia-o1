#!/usr/bin/env python3
"""Materialize direct quota assignments into the canonical gold-v1 candidate schema."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def materialize(plan: dict, pool_rows: list[dict]) -> list[dict]:
    pool = {row["id"]: row for row in pool_rows}
    output = []
    for slot in plan["rows"]:
        if slot["method"] != "direct":
            continue
        source_row = pool[slot["source_candidate_id"]]
        source = source_row["source"]
        output.append({
            "id": slot["id"],
            "text": source["text"],
            "label": slot["label"],
            "speaker": slot["speaker"],
            "context": source.get("context", []),
            "background": source.get("background"),
            "case_scenario": source_row["case_scenario"],
            "utterance_scenario": source_row["utterance_scenario"],
            "target_scenario": slot["target_scenario"],
            "construction": {
                "method": "direct",
                "source_candidate_id": source_row["id"],
                "text_modified": False,
            },
            "source": {
                "corpus": source["corpus"],
                "dialog_id": source["dialog_id"],
                "turn_id": source["turn_id"],
                "turn_index": source.get("turn_index"),
                "context_window_version": source.get("context_window_version"),
            },
            "split_group": slot["split_group"],
            "review": {
                "gold_status": "pending_human_review",
                "source_disposition": source_row["disposition"],
                "model_votes": source_row["votes"],
                "manual_review": source_row.get("review"),
            },
        })
    return output


def validate(rows: list[dict], expected: int) -> None:
    errors = []
    if len(rows) != expected:
        errors.append(f"expected {expected} rows, got {len(rows)}")
    if len({row["id"] for row in rows}) != len(rows):
        errors.append("duplicate output id")
    if len({row["construction"]["source_candidate_id"] for row in rows}) != len(rows):
        errors.append("duplicate source candidate")
    required = ("text", "label", "speaker", "case_scenario", "utterance_scenario",
                "target_scenario", "source", "split_group", "review")
    for row in rows:
        missing = [key for key in required if row.get(key) in (None, "")]
        if missing:
            errors.append(f"{row['id']}: missing {','.join(missing)}")
        if row["review"]["gold_status"] != "pending_human_review":
            errors.append(f"{row['id']}: invalid gold status")
        if row["construction"]["text_modified"]:
            errors.append(f"{row['id']}: direct text marked modified")
        if row["target_scenario"] != row["utterance_scenario"]["scenario"]:
            errors.append(f"{row['id']}: target scenario differs from utterance scenario")
    if errors:
        raise ValueError("\n".join(errors))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=BASE / "gap_plan.json")
    ap.add_argument("--pool", type=Path, default=BASE / "raw_pool.consolidated.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "direct_candidates.jsonl")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    rows = materialize(plan, load_jsonl(args.pool))
    expected = sum(row["method"] == "direct" for row in plan["rows"])
    validate(rows, expected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")
    print(json.dumps({
        "output": str(args.out),
        "total": len(rows),
        "gold_status": dict(Counter(row["review"]["gold_status"] for row in rows)),
        "labels": dict(Counter(row["label"] for row in rows)),
        "corpora": dict(Counter(row["source"]["corpus"] for row in rows)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
