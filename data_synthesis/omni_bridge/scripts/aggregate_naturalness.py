"""按臂聚合 naturalness 指标（mean）。"""
from typing import Dict, List
from collections import defaultdict

_KEYS = ("question_turn_ratio", "declarative_ratio", "empathy_template_turn_ratio",
         "avg_therapist_chars", "glitch_turns", "duplicate_therapist_turns")


def aggregate(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["arm"]].append(r)
    out = {}
    for arm, rs in buckets.items():
        out[arm] = {}
        for k in _KEYS:
            vals = [r[k] for r in rs if k in r]
            if vals:
                out[arm][k] = sum(vals) / len(vals)
    return out
