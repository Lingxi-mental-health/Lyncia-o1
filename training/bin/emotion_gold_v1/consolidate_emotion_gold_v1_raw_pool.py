#!/usr/bin/env python3
"""Consolidate automatic and Codex-reviewed raw candidates into one pool."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
SPEC = importlib.util.spec_from_file_location(
    "remaining_review", REPO / "bin/emotion_gold_v1/review_emotion_gold_v1_raw_remaining.py")
review_helpers = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(review_helpers)


def speaker_metadata(source: dict) -> dict:
    """Extract only explicit adult demographic metadata; never infer it."""
    background = str(source.get("background") or "")
    # Some SMILE rows state demographics in the opening text because the corpus
    # has no separate background field.
    text = f"{background}\n{str(source.get('text') or '')[:160]}"
    ages = [int(x) for x in review_helpers.AGE_RE.findall(text)]
    age = next((x for x in ages if 18 <= x <= 100), None)
    female = bool(review_helpers.FEMALE_RE.search(text))
    male = bool(review_helpers.MALE_RE.search(text))
    gender = "female" if female and not male else ("male" if male and not female else None)
    if age is not None:
        age_group = "18-24" if age <= 24 else ("25-39" if age <= 39 else
                    ("40-59" if age <= 59 else "60+"))
    else:
        age_group = None
    return {"gender": gender, "age": age, "age_group": age_group,
            "metadata_status": "explicit" if gender is not None and age is not None else "missing"}


def read_index(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in
            (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, default=BASE / "raw_candidates.merged.jsonl")
    ap.add_argument("--mandatory-review", type=Path, default=BASE / "raw_mandatory.codex_review.jsonl")
    ap.add_argument("--remaining-review", type=Path, default=BASE / "raw_remaining.codex_review.jsonl")
    ap.add_argument("--context-plan", type=Path,
                    default=BASE / "raw_candidates_750.context5.plan.json",
                    help="same candidates re-read from raw corpora with the current context window")
    ap.add_argument("--scenarios", type=Path, default=BASE / "raw_scenarios.jsonl")
    ap.add_argument("--case-scenarios", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=BASE / "raw_pool.consolidated.jsonl")
    ap.add_argument("--stats", type=Path, default=BASE / "raw_pool.consolidated.stats.json")
    args = ap.parse_args()
    mandatory, remaining = read_index(args.mandatory_review), read_index(args.remaining_review)
    reviews = {**mandatory, **remaining}
    context_rows = json.loads(args.context_plan.read_text(encoding="utf-8"))["rows"]
    context_by_source = {
        (r["source"]["corpus"], r["source"]["dialog_id"], r["source"]["turn_id"]): r
        for r in context_rows
    }
    scenarios = read_index(args.scenarios)
    case_scenarios = read_index(args.case_scenarios) if args.case_scenarios else {}
    output = []
    for original in (json.loads(x) for x in args.merged.read_text(encoding="utf-8").splitlines() if x.strip()):
        review = reviews.get(original["id"])
        label = review["label"] if review else original["resolved_label"]
        source = dict(original["source"])
        source_key = (source["corpus"], source["dialog_id"], source["turn_id"])
        fresh = context_by_source.get(source_key)
        if fresh is None:
            raise SystemExit(f"context source missing: {source_key}")
        source["context"] = fresh["context"]
        source["context_window_version"] = fresh["context_window_version"]
        if original["status"] == "rejected" or (review and review["decision"] == "reject"):
            disposition = "rejected"
        elif review and review["decision"] == "accept_for_adaptation":
            disposition = "adaptation_source"
        elif len(source["text"]) > 200 or not review_helpers.explicit_adult_demographic(source):
            disposition = "adaptation_source"
        else:
            disposition = "direct_candidate"
        scenario = scenarios.get(original["id"])
        case_scenario = case_scenarios.get(original["id"])
        if disposition != "rejected" and scenario is None:
            raise SystemExit(f"scenario missing for usable row {original['id']}")
        output.append({"id": original["id"], "label": label, "disposition": disposition,
                       "speaker": speaker_metadata(source),
                       "source": source, "split_group": f"source:{source['corpus']}:{source['dialog_id']}",
                       "utterance_scenario": scenario["classification"] if scenario else None,
                       "utterance_scenario_meta": ({"provider": scenario["provider"], "model": scenario["model"],
                                          "prompt_version": scenario["prompt_version"]}
                                         if scenario else None),
                       "case_scenario": case_scenario["classification"] if case_scenario else None,
                       "case_scenario_meta": ({"provider": case_scenario["provider"],
                                               "model": case_scenario["model"],
                                               "prompt_version": case_scenario["prompt_version"]}
                                              if case_scenario else None),
                       "review": review, "votes": original["votes"]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    usable = [r for r in output if r["disposition"] != "rejected"]
    stats = {"n": len(output), "disposition": dict(Counter(r["disposition"] for r in output)),
             "usable_labels": dict(Counter(r["label"] for r in usable)),
             "usable_corpora": dict(Counter(r["source"]["corpus"] for r in usable)),
             "usable_utterance_scenarios": dict(Counter(r["utterance_scenario"]["scenario"] for r in usable)),
             "direct_labels": dict(Counter(r["label"] for r in output
                                           if r["disposition"] == "direct_candidate"))}
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
