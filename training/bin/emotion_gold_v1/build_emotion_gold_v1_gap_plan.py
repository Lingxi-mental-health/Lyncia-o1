#!/usr/bin/env python3
"""Assign independent raw candidates to final demographic quota slots."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
PLAN_SPEC = importlib.util.spec_from_file_location(
    "gold_plan", REPO / "bin/emotion_gold_v1/build_emotion_gold_v1_plan.py")
gold_plan = importlib.util.module_from_spec(PLAN_SPEC)
assert PLAN_SPEC.loader is not None
PLAN_SPEC.loader.exec_module(gold_plan)
REVIEW_SPEC = importlib.util.spec_from_file_location(
    "raw_review", REPO / "bin/emotion_gold_v1/review_emotion_gold_v1_raw_remaining.py")
raw_review = importlib.util.module_from_spec(REVIEW_SPEC)
assert REVIEW_SPEC.loader is not None
REVIEW_SPEC.loader.exec_module(raw_review)
SCENARIOS = ("学业校园", "职场就业", "亲密关系", "婚姻家庭", "亲子育儿", "原生家庭",
             "社交人际", "健康疾病", "丧失哀伤", "经济生活", "自我评价", "其他")


def profile(source: dict) -> tuple[str | None, int | None, str | None]:
    text = f"{source.get('background', '')}\n{source.get('text', '')[:120]}"
    ages = [int(x) for x in raw_review.AGE_RE.findall(text)]
    age = next((x for x in ages if 18 <= x <= 100), None)
    female = bool(raw_review.FEMALE_RE.search(text))
    male = bool(raw_review.MALE_RE.search(text))
    gender = "female" if female and not male else ("male" if male and not female else None)
    return gender, age, gold_plan.age_group(age) if age is not None else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=BASE / "raw_pool.consolidated.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "gap_plan.json")
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.pool.read_text(encoding="utf-8").splitlines() if x.strip()]
    direct = defaultdict(list)
    adapt = defaultdict(list)
    for row in rows:
        if row["disposition"] == "direct_candidate":
            gender, age, group = profile(row["source"])
            if gender and group:
                direct[(row["label"], gender, group)].append((row, age))
        elif row["disposition"] == "adaptation_source":
            adapt[row["label"]].append(row)

    output = []
    used = set()
    for label in gold_plan.LABELS:
        serial = 0
        for gi, (group, total) in enumerate(gold_plan.AGE_QUOTA):
            li = gold_plan.LABELS.index(label)
            female_n = gold_plan.female_count(li, gi, total)
            genders = ["female"] * female_n + ["male"] * (total - female_n)
            ages = gold_plan.slot_ages(group, total)
            for gender, target_age in zip(genders, ages):
                serial += 1
                source_row = None
                actual_age = None
                cell = direct[(label, gender, group)]
                while cell and source_row is None:
                    candidate, candidate_age = cell.pop(0)
                    if candidate["id"] not in used:
                        source_row, actual_age = candidate, candidate_age
                method = "direct"
                if source_row is None:
                    while adapt[label] and source_row is None:
                        candidate = adapt[label].pop(0)
                        if candidate["id"] not in used:
                            source_row = candidate
                    method = "adapted" if source_row else "synthetic"
                if source_row:
                    used.add(source_row["id"])
                output.append({"id": f"egv1-{gold_plan.LABEL_SLUGS[label]}-{serial:03d}",
                               "label": label,
                               "speaker": {"gender": gender,
                                           "age": actual_age if method == "direct" else target_age,
                                           "age_group": group},
                               "method": method,
                               "source_candidate_id": source_row["id"] if source_row else None,
                               "source_speaker": source_row["speaker"] if source_row else None,
                               "source": source_row["source"] if source_row else None,
                               "source_utterance_scenario": (source_row["utterance_scenario"]
                                                             if source_row else None),
                               "source_case_scenario": source_row["case_scenario"] if source_row else None,
                               "target_scenario": (source_row["utterance_scenario"]["scenario"]
                                                   if source_row else None),
                               "scenario_assignment": "inherited" if source_row else "planned",
                               "split_group": source_row["split_group"] if source_row else
                                              f"synthetic:{label}:{gender}:{group}",
                               "status": "ready" if method == "direct" else "planned"})
    for label in gold_plan.LABELS:
        label_rows = [r for r in output if r["label"] == label]
        scene_counts = Counter(r["target_scenario"] for r in label_rows if r["target_scenario"])
        for row in (r for r in label_rows if r["target_scenario"] is None):
            scene = min(SCENARIOS, key=lambda x: (scene_counts[x], SCENARIOS.index(x)))
            row["target_scenario"] = scene
            scene_counts[scene] += 1

    counts = Counter(r["method"] for r in output)
    plan = {"version": "emotion-gold-v1-gap-plan-1", "total": len(output),
            "methods": dict(counts), "rows": output}
    errors = gold_plan.validate({"rows": output})
    if errors:
        raise SystemExit("\n".join(errors))
    args.out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total": len(output), "methods": dict(counts),
                      "by_label_method": {label: dict(Counter(r["method"] for r in output
                                                              if r["label"] == label))
                                          for label in gold_plan.LABELS},
                      "by_label_scenario": {label: dict(Counter(r["target_scenario"] for r in output
                                                                if r["label"] == label))
                                            for label in gold_plan.LABELS}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
