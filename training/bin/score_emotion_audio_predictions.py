#!/usr/bin/env python3
"""Score offline Omni predictions and produce auditable slices/report."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval_emotion_sft import (LABELS, compute_metrics, extract_json,
                              normalized_emotions, postprocess_prediction)


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def invalid_reason(obj: dict | None) -> str:
    if obj is None:
        return "no_json"
    if not isinstance(obj.get("reason"), str) or not isinstance(obj.get("emotions"), list):
        return "missing_required_field"
    emotions = obj["emotions"]
    if not 1 <= len(emotions) <= 3:
        return "emotion_count"
    if any(not isinstance(x, dict) or x.get("label") not in LABELS for x in emotions):
        return "invalid_label"
    if any(not isinstance(x.get("intensity"), int) or not 1 <= x["intensity"] <= 5
           for x in emotions):
        return "invalid_intensity"
    if any(emotions[i]["intensity"] < emotions[i + 1]["intensity"]
           for i in range(len(emotions) - 1)):
        return "intensity_order"
    names = [x["label"] for x in emotions]
    if len(set(names)) != len(names):
        return "duplicate_label"
    if ({"无情绪表达", "麻木"} & set(names)) and len(names) != 1:
        return "exclusive_label"
    if names == ["无情绪表达"] and emotions[0]["intensity"] != 1:
        return "neutral_intensity"
    return "valid"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, nargs="+", required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--review-jsonl", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--modality", choices=("audio", "text"), default="audio")
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.data.open(encoding="utf-8") if x.strip()]
    predictions = []
    for path in args.predictions:
        predictions.extend(json.loads(x) for x in path.open(encoding="utf-8") if x.strip())
    by_index = {int(x["row_idx"]): x for x in predictions}
    if len(by_index) != len(predictions):
        raise ValueError("duplicate row_idx in predictions")

    records = []
    failures = 0
    for index, row in enumerate(rows):
        pred = by_index.get(index, {})
        completion = pred.get("completion", "")
        parsed_raw = extract_json(completion)
        parsed = postprocess_prediction(parsed_raw)
        if pred.get("error") or not completion:
            failures += 1
        reference = json.loads(row["messages"][2]["content"])
        records.append({
            "row_idx": index,
            "meta": row["meta"],
            "reference": reference,
            "completion": completion,
            "parsed_raw": parsed_raw,
            "parsed": parsed,
            "inference_error": pred.get("error"),
        })

    overall = compute_metrics(records)
    schema_reasons = Counter(invalid_reason(rec["parsed"]) for rec in records)
    valid_records = [rec for rec in records if normalized_emotions(rec["parsed"]) is not None]
    valid_only = compute_metrics(valid_records)
    slices: dict[str, dict] = {}
    groups = defaultdict(list)
    for rec in records:
        tts = rec["meta"].get("tts")
        if tts:
            groups[f"voice_id={tts.get('voice_id', 'unknown')}"] .append(rec)
            groups[f"inferred_gender={tts.get('inferred_gender', 'unknown')}"] .append(rec)
        groups[f"label_count={len(rec['reference']['emotions'])}"] .append(rec)
    for name, group in sorted(groups.items()):
        slices[name] = compute_metrics(group)

    primary_confusion = Counter()
    for rec in records:
        gold = rec["reference"]["emotions"][0]["label"]
        parsed = rec["parsed"] if isinstance(rec["parsed"], dict) else {}
        emotions = parsed.get("emotions", []) if isinstance(parsed.get("emotions", []), list) else []
        predicted = emotions[0].get("label", "<invalid>") if emotions and isinstance(emotions[0], dict) else "<invalid>"
        primary_confusion[f"{gold} -> {predicted}"] += 1

    result = {
        "checkpoint": "R15 C1 final iter149",
        "prediction_rows": len(predictions),
        "missing_rows": len(rows) - len(by_index),
        "inference_failures": failures,
        "overall": overall,
        "valid_only": valid_only,
        "schema_outcomes": dict(schema_reasons.most_common()),
        "slices": slices,
        "primary_confusion": dict(primary_confusion.most_common()),
    }
    for path in (args.metrics, args.review_jsonl, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.review_jsonl.open("w", encoding="utf-8") as out:
        for rec in records:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lines = [
        f"# R15 C1 全量{('音频' if args.modality == 'audio' else '文本')}情绪识别复盘", "",
        f"- 样本数：{overall['n']}；预测缺失：{result['missing_rows']}；推理失败：{failures}",
        f"- JSON schema 有效率：{pct(overall['json_schema_valid_rate'])}",
        f"- 主标签准确率：{pct(overall['primary_accuracy'])}",
        f"- 标签集合严格匹配：{pct(overall['set_exact_match'])}",
        f"- Micro P/R/F1：{pct(overall['micro_precision'])} / {pct(overall['micro_recall'])} / {pct(overall['micro_f1'])}",
        f"- Macro F1：{pct(overall['macro_f1'])}",
        f"- 匹配标签强度 MAE：{overall['matched_intensity_mae']:.3f}", "",
        "无效输出中，`no_json` 表示模型转而续写咨询师回复、没有产出可解析情绪 JSON。"
        f" Schema 结果：{dict(schema_reasons)}。仅在 {len(valid_records)} 条有效 JSON 上，"
        f"主标签准确率为 {pct(valid_only['primary_accuracy'])}，micro F1 为 {pct(valid_only['micro_f1'])}。", "",
        "## 每标签指标", "", "| 标签 | Support | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|",
    ]
    for label, item in sorted(overall["per_label"].items()):
        lines.append(f"| {label} | {item['support']} | {pct(item['precision'])} | {pct(item['recall'])} | {pct(item['f1'])} |")
    if args.modality == "audio":
        lines += ["", "## 音色切片", "", "| Voice ID | N | Primary Acc | Micro F1 | Exact |", "|---|---:|---:|---:|---:|"]
        for name, item in slices.items():
            if name.startswith("voice_id="):
                lines.append(f"| {name.split('=', 1)[1]} | {item['n']} | {pct(item['primary_accuracy'])} | {pct(item['micro_f1'])} | {pct(item['set_exact_match'])} |")
    lines += ["", "## 高频主标签混淆", ""]
    for pair, count in primary_confusion.most_common(20):
        lines.append(f"- {pair}: {count}")
    lines += ["", "## 评测口径", ""]
    if args.modality == "audio":
        lines += ["TTS 的韵律指令由 gold 情绪标签生成，这是有意构造的合成语音评测。模型输入仅包含 messages 与 audios；meta.tts（含标签、指令和 voice_id）不送入模型。指标衡量模型从合成音频韵律与既有语境恢复标注的能力，不等同于真实自然语音泛化能力。", "",
                  "音色由 gold 标签与显式性别规则选择，因此音色切片与标签分布存在混杂；切片用于定位问题，不能解释为音色的因果效果。", ""]
    else:
        lines += ["模型输入为原始 gold 的 system + user 文本，assistant 只作为 reference；使用与音频评测一致的 checkpoint、prefill-think、确定性生成、512-token 上限、JSON 提取及后处理。", ""]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result["overall"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
