#!/usr/bin/env python3
"""Materialize the final 1,500-row emotion gold set and release QA artifacts."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

BASE = Path("artifacts/emotion_gold_set_v1")
INPUT = BASE / "emotion_gold_set_v1.candidates.demographic_repaired.jsonl"
POOL = BASE / "raw_candidates_combined.merged.jsonl"
OUT = BASE / "emotion_gold_set_v1.gold.jsonl"
STATS = BASE / "emotion_gold_set_v1.gold.stats.json"
QA = BASE / "emotion_gold_set_v1.gold.qa.md"
REPLACE_ID = "egv1-no-emotion-024"
REPLACEMENT_SOURCE_ID = "scan2-02423"
LABELS = {"恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑",
          "麻木", "无情绪表达", "平静", "积极", "厌恶"}
ROLES = ["Supporter", "Seeker", "Supporter", "Seeker", "Supporter"]


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def materialize_replacement(slot, candidate):
    resolved, source = candidate["resolved"], candidate["source"]
    return {
        "id": slot["id"], "text": source["text"], "label": resolved["label"],
        "speaker": {"gender": resolved["gender"], "age": resolved["age"],
                    "age_group": resolved["age_group"]},
        "context": source.get("context", []), "background": source.get("background"),
        "case_scenario": {"scenario": resolved["case_scenario"]},
        "utterance_scenario": {"scenario": resolved["utterance_scenario"]},
        "target_scenario": resolved["utterance_scenario"],
        "construction": {"method": "direct", "source_candidate_id": candidate["id"],
                         "text_modified": False, "replacement_reason": "remove_exact_text_duplicate"},
        "source": {**source["source"], "context_window_version": source.get("context_window_version")},
        "split_group": source["split_group"],
        "review": {"gold_status": "accepted_model_consensus", "source_disposition": candidate["status"],
                   "review_reasons": candidate["review_reasons"], "audit_warnings": candidate["audit_warnings"],
                   "model_votes": candidate["votes"], "replacement_for": slot["construction"]["source_candidate_id"]},
        "migration_status": "locked",
    }


def main():
    rows = load(INPUT)
    pool = {row["id"]: row for row in load(POOL)}
    replacement = pool[REPLACEMENT_SOURCE_ID]
    original = next(row for row in rows if row["id"] == REPLACE_ID)
    new_row = materialize_replacement(original, replacement)
    for field in ("label", "speaker", "target_scenario"):
        if new_row[field] != original[field]:
            raise ValueError(f"replacement changes slot field {field}")
    final = [new_row if row["id"] == REPLACE_ID else deepcopy(row) for row in rows]

    failures = []
    def require(condition, message):
        if not condition: failures.append(message)
    require(len(final) == 1500, "total must be 1500")
    require(len({row["id"] for row in final}) == 1500, "ids must be unique")
    require(len({row["text"] for row in final}) == 1500, "target texts must be unique")
    require(len({row["split_group"] for row in final}) == 1500, "split_group must be unique")
    require(Counter(row["label"] for row in final) == Counter({label: 100 for label in LABELS}),
            "each label must have 100 rows")
    require(Counter(row["speaker"]["gender"] for row in final) == {"male": 750, "female": 750},
            "gender quota mismatch")
    require(Counter(row["speaker"]["age_group"] for row in final) ==
            {"13-17": 150, "18-24": 300, "25-39": 375, "40-59": 450, "60+": 225},
            "age quota mismatch")
    require(Counter(row["construction"]["method"] for row in final) ==
            {"direct": 370, "adapted": 748, "synthetic": 382}, "method quota mismatch")
    for label in LABELS:
        subset = [row for row in final if row["label"] == label]
        require(Counter(row["speaker"]["gender"] for row in subset) == {"male": 50, "female": 50},
                f"{label}: gender quota")
        require(Counter(row["speaker"]["age_group"] for row in subset) ==
                {"13-17": 10, "18-24": 20, "25-39": 25, "40-59": 30, "60+": 15},
                f"{label}: age quota")
    required = ("id", "text", "label", "speaker", "background", "context", "case_scenario",
                "utterance_scenario", "target_scenario", "construction", "source", "split_group", "review")
    for row in final:
        require(all(row.get(key) not in (None, "") for key in required), f"{row['id']}: missing field")
        require(row["target_scenario"] == row["utterance_scenario"]["scenario"],
                f"{row['id']}: scenario mismatch")
        if row["construction"]["method"] in {"adapted", "synthetic"}:
            require(len(row["context"]) == 5 and [x["speaker"] for x in row["context"]] == ROLES,
                    f"{row['id']}: generated/adapted context invalid")
    repaired = [row for row in final if row["review"].get("demographic_repair")]
    require(len(repaired) == 82, "expected 82 repaired rows")
    require(all(row["review"]["demographic_repair"]["acceptance"]["decision"] == "pass"
                for row in repaired), "repair acceptance incomplete")
    if failures:
        raise ValueError("\n".join(failures))

    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final), encoding="utf-8")
    stats = {
        "version": "emotion_gold_set_v1", "status": "gold", "total": len(final),
        "labels": dict(sorted(Counter(row["label"] for row in final).items())),
        "age_groups": dict(Counter(row["speaker"]["age_group"] for row in final)),
        "genders": dict(Counter(row["speaker"]["gender"] for row in final)),
        "scenarios": dict(sorted(Counter(row["target_scenario"] for row in final).items())),
        "methods": dict(Counter(row["construction"]["method"] for row in final)),
        "demographic_repairs": len(repaired), "duplicate_replacements": 1,
        "unique_ids": len({row["id"] for row in final}), "unique_texts": len({row["text"] for row in final}),
        "unique_split_groups": len({row["split_group"] for row in final}),
    }
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scenario_lines = "\n".join(f"| {key} | {value} |" for key, value in stats["scenarios"].items())
    QA.write_text(f"""# Emotion Gold Set v1 发布前 QA

- 状态：通过
- 总量：{len(final)}
- ID 唯一：{stats['unique_ids']}/{len(final)}
- 目标句唯一：{stats['unique_texts']}/{len(final)}
- split_group 唯一：{stats['unique_split_groups']}/{len(final)}
- 人口/人生阶段修复并经 Gemini 验收：{len(repaired)}
- 重复短句替换：1
- 构造方式：direct 370、adapted 748、synthetic 382
- 性别：男性 750、女性 750
- 年龄：13–17 岁 150、18–24 岁 300、25–39 岁 375、40–59 岁 450、60+ 岁 225
- 情绪：15 类各 100；每类男性/女性各 50；每类年龄段为 10/20/25/30/15

## 场景分布

| 场景 | 数量 |
|---|---:|
{scenario_lines}

## 门禁范围

- 全量检查必填字段、标签/人口/构造方式配额、ID/文本/split_group 唯一性和场景字段一致性。
- adapted 与 synthetic 检查五轮角色顺序；direct 保留原始有效上下文长度。
- 82 条人口修复均要求 Gemini 验收 pass 后才写入。
""", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__": main()
