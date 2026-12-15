#!/usr/bin/env python3
"""Build exact post-review quota gaps and match them to unused real backgrounds."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
SCENARIOS = ("学业校园", "职场就业", "亲密关系", "婚姻家庭", "亲子育儿", "原生家庭",
             "社交人际", "健康疾病", "丧失哀伤", "经济生活", "自我评价", "其他")
AGE_VALUES = {"13-17": (14, 15, 16, 17), "18-24": (18, 20, 22, 24),
              "25-39": (27, 30, 34, 38), "40-59": (42, 47, 52, 58), "60+": (62, 66, 71, 76)}
INTERACTION_STYLES = ("叙述事件时自然流露", "回应开放式追问", "回应细节追问", "回应咨询师总结",
                      "纠正咨询师理解", "主动补充信息", "描述身体或行为反应", "表达判断或评价",
                      "对比前后变化", "表达决定或倾向")
CONFUSABLE = {"恐惧": "焦虑", "愤怒": "厌恶", "羞耻": "内疚", "内疚": "羞耻",
              "抑郁": "悲伤", "孤独": "悲伤", "麻木": "无情绪表达",
              "平静": "无情绪表达", "厌恶": "愤怒"}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def scenario_value(value) -> str | None:
    return value.get("scenario") if isinstance(value, dict) else value


def usable_background(text: str) -> bool:
    text = (text or "").strip()
    return 12 <= len(text) <= 800 and text not in {"（无）", "未知"} and "ppc" not in text.lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", type=Path, default=BASE / "materialized_candidates.after_combined_review.jsonl")
    ap.add_argument("--adapted", type=Path, default=BASE / "adapted_difficulty_720.after_human_review.candidates.jsonl")
    ap.add_argument("--base-plan", type=Path, default=BASE / "gap_plan.after_combined_review.provisional.json")
    ap.add_argument("--downselect", type=Path, default=BASE / "no_emotion_downselect_4.json")
    ap.add_argument("--out", type=Path, default=BASE / "grounded_generation_382.plan.json")
    args = ap.parse_args()

    base = json.loads(args.base_plan.read_text(encoding="utf-8"))["rows"]
    target_cells = Counter((r["label"], r["speaker"]["gender"], r["speaker"]["age_group"]) for r in base)
    removed = {r["id"] for r in json.loads(args.downselect.read_text(encoding="utf-8"))["rows"]}
    current = [r for r in jsonl(args.current) + jsonl(args.adapted) if r["id"] not in removed]
    current_cells = Counter((r["label"], r["speaker"]["gender"], r["speaker"]["age_group"]) for r in current)
    current_scenes = defaultdict(Counter)
    for row in current:
        current_scenes[row["label"]][row["target_scenario"]] += 1

    slots = []
    for cell, target in target_cells.items():
        label, gender, age_group = cell
        missing = target - current_cells[cell]
        if missing < 0:
            raise ValueError(f"overfull cell after downselect: {cell} {current_cells[cell]}/{target}")
        for _ in range(missing):
            scenario = min(SCENARIOS, key=lambda s: (current_scenes[label][s], SCENARIOS.index(s)))
            idx = len(slots)
            ages = AGE_VALUES[age_group]
            age = ages[sum(1 for x in slots if x["age_group"] == age_group) % len(ages)]
            slots.append({"slot_id": f"egv1-grounded-gap-{idx + 1:03d}", "label": label,
                          "gender": gender, "age": age, "age_group": age_group,
                          "target_scenario": scenario})
            current_scenes[label][scenario] += 1

    used_groups = {r["split_group"] for r in current}
    sources = []
    for row in jsonl(BASE / "unused_background_seeds.jsonl"):
        if row["split_group"] in used_groups or not usable_background(row["background"]):
            continue
        demo = row["source_demographics"]
        sources.append({"source_candidate_id": row["seed_id"], "split_group": row["split_group"],
                        "corpus": row["source"]["corpus"], "dialog_id": row["source"]["dialog_id"],
                        "background": row["background"], "context": row.get("context_excerpt", []),
                        "scenario_hints": row["scenario_hints"], "event_evidence": row["event_evidence"],
                        "source_gender": demo["gender"], "source_age_group": demo["age_group"],
                        "source_pool": "full_unused_dialogue_backgrounds"})

    corpus_used, selected_groups = Counter(), set()
    for slot_index, slot in enumerate(slots):
        def score(src: dict) -> tuple:
            scenario_penalty = 0 if slot["target_scenario"] in src["scenario_hints"] else 1
            demo_penalty = (0 if src["source_gender"] == slot["gender"] else 1) + \
                           (0 if src["source_age_group"] == slot["age_group"] else 1)
            return (scenario_penalty, demo_penalty, corpus_used[src["corpus"]], src["split_group"])
        available = [s for s in sources if s["split_group"] not in selected_groups]
        if not available:
            raise ValueError("insufficient unique background sources")
        source = min(available, key=score)
        selected_groups.add(source["split_group"]); corpus_used[source["corpus"]] += 1
        band = slot_index % 10
        slot["difficulty"] = "easy" if band < 2 else "medium" if band < 7 else "hard"
        slot["interaction_style"] = INTERACTION_STYLES[slot_index % len(INTERACTION_STYLES)]
        slot["challenge_type"] = ("clear_appraisal" if slot["difficulty"] == "easy" else
                                  "contextual_cue" if slot["difficulty"] == "medium" else
                                  "confusable_boundary")
        slot["confusable_label"] = CONFUSABLE[slot["label"]]
        # Human smoke review found even natural explicit labels too easy for this
        # residual set, so all grounded-generation targets use implicit evidence.
        slot["lexical_mode"] = "implicit"
        slot["source"] = source
        slot["demographics_transformed"] = not (
            source["source_gender"] == slot["gender"] and source["source_age_group"] == slot["age_group"])
        slot["scenario_transformed"] = slot["target_scenario"] not in source["scenario_hints"]

    by_label = Counter(x["label"] for x in slots)
    result = {"version": "emotion-gold-v1-grounded-generation-plan-1", "total": len(slots),
              "downselected_ids": sorted(removed), "current_retained": len(current),
              "available_unique_backgrounds": len(sources), "selected_corpora": dict(corpus_used),
              "by_label": dict(by_label), "rows": slots}
    if len(slots) != 382 or len(selected_groups) != len(slots):
        raise ValueError(f"expected 382 unique grounded slots, got {len(slots)}")
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("total", "current_retained", "available_unique_backgrounds",
                                             "selected_corpora", "by_label")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
