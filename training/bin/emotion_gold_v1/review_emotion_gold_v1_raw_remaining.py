#!/usr/bin/env python3
"""Conservative Codex review for non-mandatory raw boundary candidates."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
SEVERE = {"mixed_emotions", "unnatural", "privacy_risk", "label_unclear", "too_short"}
AGE_RE = re.compile(r"(?<!\d)(\d{1,3})\s*岁")
FEMALE_RE = re.compile(r"女性|女生|女孩|女(?:士|性)?[，,。\s]|岁女")
MALE_RE = re.compile(r"男性|男生|男孩|男(?:士|性)?[，,。\s]|岁男")

# Explicit current-vs-narrated adjudications from the first review pass.
OVERRIDE = {
    "raw-0035": ("无情绪表达", "以‘上周’复述当时恐惧，本轮未显示重新激活"),
    "raw-0041": ("无情绪表达", "明确说‘那时候我不敢’，是过去恐惧且文本过短"),
    "raw-0132": ("焦虑", "虽回顾起病，‘最近…又加重’表达仍在发生的当前焦虑"),
    "raw-0189": ("无情绪表达", "逐项复述情绪记录和早期经历，不等于当前羞耻"),
    "raw-0210": ("内疚", "当前以‘对不起，我迟到了’为具体迟到行为道歉"),
    "raw-0213": ("无情绪表达", "推测另一个人过去可能内疚，不是说话者当前情绪"),
    "raw-0223": ("无情绪表达", "报告一次练习降低了旧念头强度，未表达当前积极"),
    "raw-0279": ("无情绪表达", "按时间线回忆家庭变故和丧失，未表达当前悲伤"),
    "raw-0282": ("无情绪表达", "复述记录表中的过去难过及行为"),
    "raw-0317": ("无情绪表达", "描述当时及第二天的低落行为，没有当前情绪证据"),
    "raw-0321": ("无情绪表达", "明确回顾初一和康复期的抑郁、自卑及自杀想法"),
    "raw-0369": ("无情绪表达", "报告咖啡店事件中当时的绝望评分"),
    "raw-0381": ("无情绪表达", "以‘有一天晚上’回忆自杀闪念及随后缓解"),
    "raw-0387": ("无情绪表达", "以‘有一晚’回忆自杀闪念及随后缓解"),
    "raw-0395": ("无情绪表达", "报告上周闪念和强度，当前心境数值不足以确定类别"),
    "raw-0397": ("无望", "明确说‘我现在真的感觉非常绝望’，是当前重新激活"),
    "raw-0430": ("积极", "过去孤独只是背景，当前提出下次主动求助的可行行动"),
    "raw-0441": ("愤怒", "虽回忆上周争执，但明确说此事一直像疙瘩，愤怒延续至当前"),
    "raw-0450": ("无情绪表达", "按记录格式复述当时不安、烦躁和孤独"),
    "raw-0505": ("无情绪表达", "回忆当时被疏远和无力，本轮没有当前孤独证据"),
    "raw-0518": ("悲伤", "描述目前反复出现的想念和越想越空，是持续到当前的模式"),
    "raw-0530": ("悲伤", "虽包含关系历史，明确说一想到暗恋对象当前仍难过"),
    "raw-0604": ("无情绪表达", "长篇复述过去初次性经历时的紧张，不是当前焦虑"),
    "raw-0638": ("积极", "回顾成功经历时表达当前对策略有效性的确认和信心"),
    "raw-0673": ("羞耻", "历史用于解释当前一出错就走向‘我不行、不够好’的持续模式"),
    "raw-0732": ("无情绪表达", "概述多年经历和状态变化，未直接表达当前羞耻"),
}


def explicit_adult_demographic(source: dict) -> bool:
    text = f"{source.get('background', '')}\n{source.get('text', '')[:120]}"
    ages = [int(x) for x in AGE_RE.findall(text)]
    adult = any(18 <= age <= 100 for age in ages)
    female, male = bool(FEMALE_RE.search(text)), bool(MALE_RE.search(text))
    return adult and female != male


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=BASE / "raw_candidates.merged.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "raw_remaining.codex_review.jsonl")
    args = ap.parse_args()
    output = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["status"] != "needs_human_review" or row["resolved_label"] in {"麻木", "厌恶"}:
            continue
        votes = row["votes"].values()
        flags = sorted({flag for vote in votes for flag in vote["vote"]["quality_flags"]})
        label, override_reason = OVERRIDE.get(row["id"], (row["resolved_label"], ""))
        text = row["source"]["text"]
        if SEVERE & set(flags):
            decision = "reject"
            reason = "存在不可直接入 gold 的质量标记：" + ",".join(sorted(SEVERE & set(flags)))
        elif len(text) > 200 or not explicit_adult_demographic(row["source"]):
            decision = "accept_for_adaptation"
            why = []
            if len(text) > 200:
                why.append("文本过长，需收束为单一当前情绪")
            if not explicit_adult_demographic(row["source"]):
                why.append("缺少明确成年年龄或性别，不能直接占人口配额")
            reason = (override_reason + "；" if override_reason else "") + "；".join(why)
        else:
            decision = "accept_direct"
            reason = override_reason or "当前情绪证据、单标签边界及成年人口信息复核通过"
        output.append({"id": row["id"], "label": label, "decision": decision,
                       "reason": reason, "original_resolved_label": row["resolved_label"],
                       "overrode_arbitration": label != row["resolved_label"],
                       "quality_flags": flags, "reviewer_type": "codex_manual",
                       "review_version": "raw-remaining-v1", "source": row["source"]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(output), "decisions": dict(Counter(r["decision"] for r in output)),
                      "labels": dict(Counter(r["label"] for r in output if r["decision"] != "reject")),
                      "overrides": sum(r["overrode_arbitration"] for r in output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
