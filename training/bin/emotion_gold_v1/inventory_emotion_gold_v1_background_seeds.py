#!/usr/bin/env python3
"""Inventory unused dialogue-level backgrounds as grounded-generation seeds."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
ANNO = REPO / "annotation" / "psyinsight_emotion"
sys.path.insert(0, str(ANNO))

from adapters import _from_psycheval, _from_smile, load_corpus  # noqa: E402
from render import CORPUS_ROOT  # noqa: E402

HINTS = {
    "丧失哀伤": re.compile(r"去世|离世|过世|死亡|丧亲|葬礼|病逝|失去.{0,6}(亲人|家人|父亲|母亲|孩子|朋友)|哀伤|悲痛"),
    "经济生活": re.compile(r"负债|欠债|贷款|房贷|经济|收入|失业|没工作|找工作|工资|债务|破产|贫困|生意|租金|开销"),
    "亲子育儿": re.compile(r"孩子|儿子|女儿|育儿|带娃|抚养|家长"),
    "婚姻家庭": re.compile(r"丈夫|妻子|老公|老婆|婚姻|离婚|夫妻|婆婆|岳父|家庭矛盾"),
    "亲密关系": re.compile(r"男友|女友|恋爱|伴侣|对象|分手|复合"),
    "职场就业": re.compile(r"工作|职场|同事|领导|老板|求职|面试|辞职|公司"),
    "学业校园": re.compile(r"学生|学校|老师|同学|考试|成绩|学习|大学|中学|校园"),
    "健康疾病": re.compile(r"疾病|患病|诊断|医院|治疗|失眠|抑郁症|焦虑症|身体|症状"),
    "原生家庭": re.compile(r"父母|爸爸|妈妈|童年|小时候|原生家庭"),
    "社交人际": re.compile(r"朋友|人际|社交|室友|被排斥|同伴"),
    "自我评价": re.compile(r"自卑|自我|没用|失败|价值|不够好|否定自己"),
}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sessions(corpus: str, root: Path):
    if corpus == "psycheval":
        return (s for path in sorted(root.glob("*/*.json")) for s in _from_psycheval(path))
    if corpus == "smile":
        return (s for path in sorted(root.glob("*.json"), key=lambda x: x.stem) for s in _from_smile(path))
    return iter(load_corpus(corpus, root))


def demographics(background: str) -> tuple[str | None, int | None, str | None]:
    match = re.search(r"(?<!\d)(\d{1,3})\s*岁", background)
    age = int(match.group(1)) if match else None
    if age is None:
        age_group = None
    elif 13 <= age <= 17:
        age_group = "13-17"
    elif age <= 24:
        age_group = "18-24"
    elif age <= 39:
        age_group = "25-39"
    elif age <= 59:
        age_group = "40-59"
    else:
        age_group = "60+"
    female = bool(re.search(r"女性|女生|女士|岁女", background))
    male = bool(re.search(r"男性|男生|男士|岁男", background))
    gender = "female" if female and not male else "male" if male and not female else None
    return gender, age, age_group


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "unused_background_seeds.jsonl")
    ap.add_argument("--stats", type=Path, default=BASE / "unused_background_seeds.stats.json")
    args = ap.parse_args()
    used = {r["split_group"] for name in ("materialized_candidates.after_combined_review.jsonl",
                                           "adapted_difficulty_720.after_human_review.candidates.jsonl")
            for r in jsonl(BASE / name)}
    rows = []
    for corpus, root in CORPUS_ROOT.items():
        for session in sessions(corpus, root):
            dialog_id = str(session["dialog_id"])
            split_group = f"source:{corpus}:{dialog_id}"
            background = str(session.get("background") or "").strip()
            if split_group in used or not background or background == "（无）":
                continue
            dialog_texts = [str(t.get("content") or "") for t in session.get("dialog", [])]
            searchable = [background, *dialog_texts]
            hint_matches = [name for name, pattern in HINTS.items()
                            if any(pattern.search(text) for text in searchable)]
            event_evidence = {}
            for name in hint_matches:
                evidence = next(text for text in searchable if HINTS[name].search(text))
                event_evidence[name] = evidence[:240]
            gender, age, age_group = demographics(background)
            excerpt = [{"speaker": t.get("speaker"), "text": str(t.get("content") or "")}
                       for t in session.get("dialog", [])[:5]]
            rows.append({"seed_id": f"bgseed-{len(rows) + 1:05d}", "source": {"corpus": corpus,
                         "dialog_id": dialog_id}, "split_group": split_group, "background": background,
                         "topic": session.get("topic") or "未知", "stage": session.get("stage") or "未知",
                         "psychotherapy": session.get("psychotherapy") or "未知",
                         "source_demographics": {"gender": gender, "age": age, "age_group": age_group},
                         "scenario_hints": hint_matches, "event_evidence": event_evidence,
                         "context_excerpt": excerpt})
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    by_corpus = Counter(r["source"]["corpus"] for r in rows)
    by_hint = Counter(h for r in rows for h in r["scenario_hints"])
    stats = {"version": "emotion-gold-v1-unused-background-seeds-1", "total": len(rows),
             "used_split_groups_excluded": len(used), "by_corpus": dict(by_corpus),
             "scenario_hint_matches": dict(by_hint), "note": "scenario_hints are retrieval hints, not gold labels"}
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
