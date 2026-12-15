#!/usr/bin/env python3
"""Rebuild the quota plan using locked work plus strictly accepted combined reviews."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
SCENARIOS = ("学业校园", "职场就业", "亲密关系", "婚姻家庭", "亲子育儿", "原生家庭",
             "社交人际", "健康疾病", "丧失哀伤", "经济生活", "自我评价", "其他")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def scenario_object(candidate: dict, field: str, resolved: str) -> dict:
    for name in ("sol", "terra", "gemini37"):
        vote = candidate["votes"].get(name)
        if vote and vote["annotation"][field]["scenario"] == resolved:
            return vote["annotation"][field]
    raise ValueError(f"missing scenario support: {candidate['id']} {field} {resolved}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-plan", type=Path, default=BASE / "gap_plan.json")
    ap.add_argument("--merged", type=Path, default=BASE / "raw_candidates_combined.merged.jsonl")
    ap.add_argument("--out", type=Path,
                    default=BASE / "gap_plan.after_combined_review.provisional.json")
    args = ap.parse_args()
    plan = json.loads(args.base_plan.read_text(encoding="utf-8"))
    candidates = [r for r in jsonl(args.merged) if r["status"] == "accepted_candidate"]
    used_groups = {r["split_group"] for r in plan["rows"] if r["status"] == "completed_candidate"}
    used_ids = set()
    scene_counts = defaultdict(Counter)
    for row in plan["rows"]:
        if row["status"] == "completed_candidate": scene_counts[row["label"]][row["target_scenario"]] += 1

    direct = defaultdict(list)
    adaptable = defaultdict(list)
    for row in candidates:
        split_group = row["source"].get("split_group")
        if not split_group or split_group in used_groups: continue
        label = row["resolved"]["label"]
        adaptable[label].append(row)
        if row["resolved"]["age_group"] and row["resolved"]["gender"]:
            direct[(label, row["resolved"]["gender"], row["resolved"]["age_group"])].append(row)

    output = [dict(r) for r in plan["rows"]]
    open_rows = [r for r in output if r["status"] != "completed_candidate"]

    def choose(pool: list[dict], label: str) -> dict | None:
        available = [r for r in pool if r["id"] not in used_ids and
                     r["source"].get("split_group") not in used_groups]
        if not available: return None
        return min(available, key=lambda r: (scene_counts[label][r["resolved"]["utterance_scenario"]], r["id"]))

    def assign(slot: dict, candidate: dict, method: str) -> None:
        resolved, src = candidate["resolved"], candidate["source"]
        split_group = src["split_group"]
        used_ids.add(candidate["id"]); used_groups.add(split_group)
        utterance = scenario_object(candidate, "utterance_scenario", resolved["utterance_scenario"])
        case = scenario_object(candidate, "case_scenario", resolved["case_scenario"])
        slot.update({"method": method, "source_candidate_id": candidate["id"],
                     "source_speaker": {"gender": resolved["gender"], "age": resolved["age"],
                                        "age_group": resolved["age_group"],
                                        "metadata_status": "explicit" if resolved["age"] is not None and resolved["gender"] else "missing"},
                     "source": {**src["source"], "text": src["text"], "background": src.get("background"),
                                "context": src.get("context", []),
                                "context_window_version": src.get("context_window_version")},
                     "source_utterance_scenario": utterance, "source_case_scenario": case,
                     "target_scenario": resolved["utterance_scenario"], "scenario_assignment": "inherited",
                     "split_group": split_group, "status": "ready" if method == "direct" else "planned",
                     "combined_review_status": candidate["status"]})
        if method == "direct": slot["speaker"] = {"gender": resolved["gender"], "age": resolved["age"],
                                                   "age_group": resolved["age_group"]}
        scene_counts[slot["label"]][slot["target_scenario"]] += 1

    # Preserve natural demographic metadata whenever it exactly fills an open cell.
    for slot in open_rows:
        key = (slot["label"], slot["speaker"]["gender"], slot["speaker"]["age_group"])
        picked = choose(direct[key], slot["label"])
        if picked: assign(slot, picked, "direct")
    # Reuse remaining high-quality same-label dialogues as controlled adaptation sources.
    for slot in open_rows:
        if slot.get("combined_review_status"): continue
        picked = choose(adaptable[slot["label"]], slot["label"])
        if picked: assign(slot, picked, "adapted")
    # Only true residual gaps remain synthetic; allocate their target scenes evenly per label.
    for slot in open_rows:
        if slot.get("combined_review_status"): continue
        scene = min(SCENARIOS, key=lambda s: (scene_counts[slot["label"]][s], SCENARIOS.index(s)))
        slot.update({"method": "synthetic", "source_candidate_id": None, "source_speaker": None,
                     "source": None, "source_utterance_scenario": None, "source_case_scenario": None,
                     "target_scenario": scene, "scenario_assignment": "planned", "split_group":
                     f"synthetic:{slot['label']}:{slot['speaker']['gender']}:{slot['speaker']['age_group']}",
                     "status": "planned"})
        scene_counts[slot["label"]][scene] += 1

    methods = Counter(r["method"] for r in output)
    result = {"version": "emotion-gold-v1-gap-after-combined-review-provisional-1",
              "note": "needs_human_review rows are excluded until manual confirmation",
              "total": len(output), "methods": dict(methods), "rows": output}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total": len(output), "methods": dict(methods),
                      "by_label_method": {label: dict(Counter(r["method"] for r in output if r["label"] == label))
                                          for label in dict.fromkeys(r["label"] for r in output)}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
