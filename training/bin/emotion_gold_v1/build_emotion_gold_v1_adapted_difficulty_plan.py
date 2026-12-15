#!/usr/bin/env python3
"""Build the 720-row adapted plan with balanced difficulty and dialogue form."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
DIFFICULTIES = ("easy", "medium", "hard")
RATIOS = {"easy": .20, "medium": .50, "hard": .30}
STYLES = ("直接询问感受", "回应复述或共情", "叙述事件时自然流露", "回应建议或行动方案",
          "纠正咨询师理解", "回答想法或判断", "回答行为或身体反应", "主动转折或补充新情况",
          "回应温和质疑或重新框定", "在咨询师确认后继续展开")
CHALLENGES = {
    "easy": ("concrete_reaction", "explicit_but_natural", "clear_appraisal"),
    "medium": ("context_disambiguation", "indirect_appraisal", "behavioral_cue", "somatic_cue", "understatement"),
    "hard": ("confusable_boundary", "pragmatic_implication", "negation_or_contrast", "sparse_but_sufficient", "context_shift"),
}
CONFUSABLE = {"恐惧":"焦虑", "愤怒":"厌恶", "焦虑":"恐惧", "羞耻":"内疚", "内疚":"羞耻",
              "悲伤":"抑郁", "抑郁":"悲伤", "无望":"抑郁", "孤独":"悲伤", "困惑":"焦虑",
              "麻木":"抑郁", "无情绪表达":"平静", "平静":"无情绪表达", "积极":"平静", "厌恶":"愤怒"}


def round_robin(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows: groups[row["label"]].append(row)
    output = []
    while any(groups.values()):
        for label in sorted(groups):
            if groups[label]: output.append(groups[label].pop(0))
    return output


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap-plan", type=Path,
                    default=BASE / "gap_plan.after_combined_review.provisional.json")
    ap.add_argument("--out", type=Path, default=BASE / "adapted_difficulty_720.plan.json")
    ap.add_argument("--smoke-out", type=Path, default=BASE / "adapted_difficulty_smoke15.plan.json")
    args = ap.parse_args()
    gap = json.loads(args.gap_plan.read_text(encoding="utf-8"))
    rows = [dict(r) for r in gap["rows"] if r["method"] == "adapted" and r["status"] == "planned"]
    if len(rows) != 720: raise ValueError(f"expected 720 planned adapted rows, got {len(rows)}")
    targets = {"easy": 144, "medium": 360, "hard": 216}
    counts = Counter(); label_counts = defaultdict(Counter); style_counts = Counter(); challenge_counts = defaultdict(Counter)
    for index, row in enumerate(round_robin(sorted(rows, key=lambda r: (r["label"], r["id"])))):
        available = [d for d in DIFFICULTIES if counts[d] < targets[d]]
        difficulty = min(available, key=lambda d: (label_counts[row["label"]][d] / RATIOS[d],
                                                   counts[d] / targets[d], DIFFICULTIES.index(d)))
        challenges = CHALLENGES[difficulty]
        challenge = min(challenges, key=lambda c: (challenge_counts[difficulty][c], challenges.index(c)))
        style = min(STYLES, key=lambda s: (style_counts[s], STYLES.index(s)))
        lexical_mode = "explicit" if difficulty == "easy" and label_counts[row["label"]]["easy"] % 2 == 0 else "implicit"
        row.update({"difficulty": difficulty, "challenge_type": challenge,
                    "confusable_label": CONFUSABLE[row["label"]], "lexical_mode": lexical_mode,
                    "interaction_style": style, "generation_batch": "adapted-difficulty-720-v1"})
        counts[difficulty] += 1; label_counts[row["label"]][difficulty] += 1
        style_counts[style] += 1; challenge_counts[difficulty][challenge] += 1
    output_rows = sorted(rows, key=lambda r: r["id"])
    assert Counter(r["difficulty"] for r in output_rows) == Counter(targets)
    assert len({r["source_candidate_id"] for r in output_rows}) == 720
    payload = {"version":"emotion-gold-v1-adapted-difficulty-720-v1", "total":720,
               "difficulty":dict(counts), "lexical_mode":dict(Counter(r["lexical_mode"] for r in output_rows)),
               "interaction_styles":dict(style_counts),
               "challenge_types":dict(Counter(r["challenge_type"] for r in output_rows)),
               "by_label_difficulty":{label:dict(Counter(r["difficulty"] for r in output_rows if r["label"]==label))
                                      for label in dict.fromkeys(r["label"] for r in output_rows)},
               "rows":output_rows}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    labels = list(dict.fromkeys(r["label"] for r in output_rows))
    smoke_difficulty = ["easy" if i in {0, 5, 10} else "hard" if i in {1, 4, 7, 9, 12}
                        else "medium" for i in range(len(labels))]
    smoke = [next(r for r in output_rows if r["label"] == label and r["difficulty"] == difficulty)
             for label, difficulty in zip(labels, smoke_difficulty)]
    args.smoke_out.write_text(json.dumps({"version":"emotion-gold-v1-adapted-difficulty-smoke15-v1",
                                          "total":len(smoke), "rows":smoke},
                                         ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:payload[k] for k in ("total","difficulty","lexical_mode","interaction_styles","challenge_types")},ensure_ascii=False))
    return 0


if __name__ == "__main__": raise SystemExit(main())
