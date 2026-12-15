#!/usr/bin/env python3
"""Select a deterministic, demographically varied adapted-data pilot."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
SPEC = importlib.util.spec_from_file_location("gold_plan", REPO / "bin/emotion_gold_v1/build_emotion_gold_v1_plan.py")
gold_plan = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(gold_plan)

INTERACTION_STYLES = (
    "直接询问感受", "回应复述或共情", "叙述事件时自然流露", "回应建议或行动方案",
    "纠正咨询师理解", "回答想法或判断", "回答行为或身体反应", "主动转折或补充新情况",
    "回应温和质疑或重新框定", "在咨询师确认后继续展开",
)


def choose(rows: list[dict], per_label: int = 2) -> list[dict]:
    selected = []
    for label in gold_plan.LABELS:
        candidates = [row for row in rows if row["method"] == "adapted" and row["label"] == label]
        chosen = []
        for gender in gold_plan.GENDERS:
            options = [row for row in candidates if row["speaker"]["gender"] == gender]
            options.sort(key=lambda row: (
                row["speaker"]["age_group"] == (chosen[0]["speaker"]["age_group"] if chosen else ""),
                row["speaker"]["age_group"], row["id"]))
            if options:
                chosen.append(options[0])
            if len(chosen) == per_label:
                break
        if len(chosen) < per_label:
            chosen_ids = {row["id"] for row in chosen}
            chosen.extend(row for row in candidates if row["id"] not in chosen_ids)
        if len(chosen) < per_label:
            raise ValueError(f"{label}: cannot select {per_label} adapted rows")
        chosen = chosen[:per_label]
        selected.extend(chosen)

    # Some sparse labels only have female adapted slots. Compensate in labels that
    # have unused male slots so the 30-row pilot remains balanced overall.
    target_female = len(selected) // 2
    while sum(row["speaker"]["gender"] == "female" for row in selected) > target_female:
        swapped = False
        for index, current in enumerate(selected):
            if current["speaker"]["gender"] != "female":
                continue
            used_ids = {row["id"] for row in selected}
            replacement = next((row for row in rows
                                if row["method"] == "adapted"
                                and row["label"] == current["label"]
                                and row["speaker"]["gender"] == "male"
                                and row["id"] not in used_ids), None)
            if replacement:
                selected[index] = replacement
                swapped = True
                break
        if not swapped:
            raise ValueError("cannot balance adapted pilot genders")
    selected = [{**row, "interaction_style": INTERACTION_STYLES[index % len(INTERACTION_STYLES)]}
                for index, row in enumerate(selected)]
    return selected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=BASE / "gap_plan.json")
    ap.add_argument("--out", type=Path, default=BASE / "adapted_pilot_30.plan.json")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    rows = choose(plan["rows"])
    payload = {"version": "emotion-gold-v1-adapted-pilot-1", "total": len(rows), "rows": rows}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total": len(rows), "output": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
