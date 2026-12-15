#!/usr/bin/env python3
"""Recorded Codex review for all raw-pool numbness/disgust candidates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"

DIRECT = {
    "raw-0056", "raw-0280", "raw-0511", "raw-0517", "raw-0520", "raw-0524",
    "raw-0531", "raw-0542", "raw-0634", "raw-0709", "raw-0714", "raw-0721",
    "raw-0728", "raw-0745", "raw-0746",
}
ADAPT = {
    "raw-0501": "同轮同时表达重新感受到情绪的积极体验与独处麻木，需改成单一麻木",
    "raw-0543": "医学症状和困惑过多且文本过长，只抽取解离、感觉不到自我的素材",
    "raw-0544": "文本过长且混有陌生、愤怒和关系回避，只保留感受关闭主线",
    "raw-0703": "同时有厌恶、烦躁、疲惫和求助困惑，需收束为单一厌恶",
    "raw-0718": "同时包含反感、逃离和心死，需缩短并去除无望混淆",
    "raw-0723": "友情受伤叙事过长并混有愤怒委屈，需提炼当下嫌恶反应",
    "raw-0740": "厌恶边界清楚但年龄只有大学阶段，需补成明确成年人口设定",
}
REJECT = {
    "raw-0086": "厌恶、烦躁发火和不知道怎么办同等突出，不满足单标签",
    "raw-0528": "明确为15岁，违反只覆盖成年人的硬约束",
    "raw-0712": "在咨询师追问下量化过去记录中的厌恶，不是说话当下情绪",
    "raw-0725": "详细性经历含隐私风险且厌恶、困惑、悲伤混合，不直接改造",
    "raw-0733": "明确为高二学生，无法确认成年且大概率未成年",
    "raw-0748": "对过度监管的反感核心是边界受侵犯后的愤怒，不作为厌恶样本",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=BASE / "raw_candidates.merged.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "raw_mandatory.codex_review.jsonl")
    args = ap.parse_args()
    target = DIRECT | set(ADAPT) | set(REJECT)
    rows = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] not in target:
            continue
        if row["id"] in DIRECT:
            decision, reason = "accept_direct", "当前轮单一情绪边界清楚，证据支持仲裁标签"
        elif row["id"] in ADAPT:
            decision, reason = "accept_for_adaptation", ADAPT[row["id"]]
        else:
            decision, reason = "reject", REJECT[row["id"]]
        rows.append({"id": row["id"], "label": row["resolved_label"], "decision": decision,
                     "reason": reason, "reviewer_type": "codex_manual",
                     "review_version": "raw-mandatory-v1", "source": row["source"]})
    if {r["id"] for r in rows} != target:
        missing = target - {r["id"] for r in rows}
        raise SystemExit(f"missing mandatory rows: {sorted(missing)}")
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(dict(Counter(r["decision"] for r in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
