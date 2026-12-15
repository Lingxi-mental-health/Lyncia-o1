#!/usr/bin/env python3
"""Build the full adapted-data execution plan while preserving approved pilot styles."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
STYLES = (
    "直接询问感受", "回应复述或共情", "叙述事件时自然流露", "回应建议或行动方案",
    "纠正咨询师理解", "回答想法或判断", "回答行为或身体反应", "主动转折或补充新情况",
    "回应温和质疑或重新框定", "在咨询师确认后继续展开",
)


def assign(rows: list[dict], pilot_rows: list[dict]) -> list[dict]:
    adapted = [{**row} for row in rows if row["method"] == "adapted"]
    pilot_styles = {row["id"]: row["interaction_style"] for row in pilot_rows}
    global_counts = Counter(pilot_styles.values())
    label_counts: dict[str, Counter] = defaultdict(Counter)
    for row in adapted:
        if row["id"] in pilot_styles:
            style = pilot_styles[row["id"]]
            row["interaction_style"] = style
            row["batch"] = "pilot-30"
            label_counts[row["label"]][style] += 1
    for row in adapted:
        if row["id"] in pilot_styles:
            continue
        label = row["label"]
        style = min(STYLES, key=lambda item: (
            global_counts[item], label_counts[label][item], STYLES.index(item)))
        row["interaction_style"] = style
        row["batch"] = "remaining"
        global_counts[style] += 1
        label_counts[label][style] += 1
    return adapted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap-plan", type=Path, default=BASE / "gap_plan.json")
    ap.add_argument("--pilot-plan", type=Path, default=BASE / "adapted_pilot_30.plan.json")
    ap.add_argument("--out", type=Path, default=BASE / "adapted_full.plan.json")
    args = ap.parse_args()
    gap = json.loads(args.gap_plan.read_text(encoding="utf-8"))
    pilot = json.loads(args.pilot_plan.read_text(encoding="utf-8"))
    rows = assign(gap["rows"], pilot["rows"])
    expected = sum(row["method"] == "adapted" for row in gap["rows"])
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError(f"expected {expected} unique adapted rows")
    styles = Counter(row["interaction_style"] for row in rows)
    if max(styles.values()) - min(styles.values()) > 1:
        raise ValueError(f"unbalanced styles: {styles}")
    scenarios = Counter(row["target_scenario"] for row in rows)
    by_label_scenario = {
        label: dict(Counter(row["target_scenario"] for row in rows if row["label"] == label))
        for label in dict.fromkeys(row["label"] for row in rows)
    }
    pilot_n = sum(row["batch"] == "pilot-30" for row in rows)
    payload = {"version": "emotion-gold-v1-adapted-full-u18-2", "total": len(rows),
               "pilot": pilot_n, "remaining": len(rows) - pilot_n, "interaction_styles": dict(styles),
               "scenarios": dict(scenarios), "by_label_scenario": by_label_scenario,
               "rows": rows}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("total", "pilot", "remaining", "interaction_styles", "scenarios")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
