"""R19 reference transport v1: exact sentences, native evidence validation unchanged."""

from __future__ import annotations
import copy
import json
from typing import Any
from harness_rl.reward.r19_evidence import Quote, normalize, verify_quote
from harness_rl.reward.r19_judge import public_segments


def catalog(public: dict[str, Any]) -> dict[str, dict[str, Any]]:
    segments = public_segments(public)
    result: dict[str, dict[str, Any]] = {}
    for sid, segment in segments.items():
        text = normalize(segment.text)
        points = [0] + [i + 1 for i, c in enumerate(text) if c in "。！？!?\n"]
        if points[-1] != len(text):
            points.append(len(text))
        spans = {(a, b) for a, b in zip(points, points[1:]) if a < b}
        spans.add((0, len(text)))
        for start, end in sorted(spans):
            q = Quote(sid, segment.role, text[start:end], start, end)
            if verify_quote(q, segments, role=segment.role):
                result[f"q{len(result):04}"] = q.__dict__
    return result


def add_catalog(body: dict[str, Any], public: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(body)
    instruction = result["messages"][0]["content"]
    instruction = instruction.replace(
        "引用必须是完整句/整段，保留否定与上下文，最多3条、每条最长240字符；start/end为NFC规范化后的Unicode码点偏移。",
        "引用必须选用quote_catalog提供的完整句/整段，保留否定与上下文，每题最多3条。只输出引用ID，由程序恢复原文和码点偏移；不能编造ID。",
    )
    instruction = instruction.replace(
        '"quotes":[{"segment":原始segment ID,\n"role":"counselor"或"patient","quote":完整原文句,"start":整数,"end":整数}]',
        '"quotes":[quote_catalog中的引用ID字符串]',
    )
    instruction += (
        "\n输出长度检查（bounded-output-v1）：每道题的quotes数组只能有0至3个不重复的引用ID。"
        "涉及多个维度时综合判断评分，但只选最有代表性的至多3个编号，不逐个维度罗列引用。"
        "reason建议20至60字符，绝不能超过120字符；只写一句简短的评分结论和关键依据，"
        "总体监控题也不逐项展开各维度。提交JSON前逐题检查引用数量和reason长度。"
        "评分仍依据完整对话及原题锚点，不能因输出长度限制改变评分。"
    )
    result["messages"][0]["content"] = instruction
    payload = json.loads(result["messages"][1]["content"])
    roles = {item["evidence_role"] for item in payload["items"]}
    refs = catalog(public)
    payload["quote_catalog"] = {
        key: quote
        for key, quote in refs.items()
        if "interaction" in roles or quote["role"] in roles
    }
    result["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    return result


def expand_reply(text: str, public: dict[str, Any]) -> str:
    # Duplicate key detection remains active before normalization.
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate JSON key")
            out[k] = v
        return out

    obj = json.loads(text, object_pairs_hook=unique)
    refs = catalog(public)
    if not isinstance(obj, dict) or set(obj) != {"items"} or not isinstance(obj["items"], list):
        raise ValueError("invalid envelope")
    for row in obj["items"]:
        if not isinstance(row, dict) or not isinstance(row.get("quotes"), list):
            raise ValueError("invalid quotes")
        if any(not isinstance(q, str) or q not in refs for q in row["quotes"]):
            raise ValueError("unknown quote reference")
        row["quotes"] = [refs[q] for q in row["quotes"]]
    return json.dumps(obj, ensure_ascii=False)
