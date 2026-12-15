"""Separate, fixed patient outcome questions using the frozen v7 judge transport."""

from __future__ import annotations

import json
import re
from typing import Any
from harness_rl.reward.r19_budget import Budget
from harness_rl.reward.r19_dispatch import _fits, _positive_body
from harness_rl.reward.r19_judge import parse_reply, public_segments
from harness_rl.reward.r19_transport import catalog, expand_reply
from harness_rl.schema.json_reply import _unique


K_ITEMS = {
    key: dict(
        id=key,
        cluster="K",
        score_values=[0, 1, 2],
        opportunity="observable_opportunity",
        evidence_role="interaction",
        anchors=anchors,
        instruction="只评本场患者自己展示的变化。按时间先后引用。1/2分至少引用两个不同轮次的本场患者原话；"
        "0分引用具体机会及其后患者回应，咨询师跳过机会仍为0。确无机会才给有理由的NA。"
        "历史明确已有的认识不算新增；历史未提及不能证明首次领悟。",
    )
    for key, anchors in {
        "k_insight": [
            "有机会却仍沿用原解释或仅复述咨询师",
            "自己联系先前分开的情境、感受或行为",
            "另用具体经历检验、修正或应用上述联系",
        ],
        "k_flexibility": [
            "有机会却只附和或未检视理由",
            "提出可信替代解释或区分事实与推测",
            "权衡不同解释的证据并提出区分它们的检验，有理由保留原判断也可",
        ],
    }.items()
}


K_EVIDENCE_FORMAT = (
    "患者变化题逐题自检：非NA的opportunity必须为true。按segment中t后的整数轮次从早到晚排列quotes，"
    "同轮先咨询师.c再患者.p，不能按引用编号大小排序。1或2分必须有两个不同轮次的患者.p引文，"
    "同一患者发言的两句只算一轮。0分的第一条是机会，其后必须引用时间更晚的患者回应。"
    "先按完整对话和锚点评分，再核对引用与角色；仅确无机会时可判NA。"
)


class KEvidenceError(ValueError):
    """A closed evidence rule safe to report back to the K judge."""


def requests_for(
    public: dict[str, Any], materials: dict[str, str], profile: dict[str, Any]
) -> list[dict[str, Any]]:
    budget = Budget(**profile["budget"])

    def batch(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        body = _positive_body(items, public, materials, profile["model"])
        body["messages"][0]["content"] += "\n" + K_EVIDENCE_FORMAT
        body["messages"][0]["content"] += (
            "quote_catalog按会谈顺序分行，每行是一段发言，quotes列出该发言可引用的原文。"
            "判1或2分时，先找两个能证明变化的不同患者发言行，再从每行选原文ID；"
            "判0分时，先找机会行，再找后续的患者回应行。按行顺序输出所选ID。"
        )
        from harness_rl.reward.r19_patient_proof import INSTRUCTION

        body["messages"][0]["content"] = (
            body["messages"][0]["content"].replace(
                '"quotes":[quote_catalog中的引用ID字符串]',
                '"evidence":按k-proof-v2协议输出的对象或null',
            )
            + INSTRUCTION
        )
        payload = json.loads(body["messages"][1]["content"])
        turns: dict[str, dict[str, Any]] = {}
        for key, quote in payload["quote_catalog"].items():
            sid = quote["segment"]
            if not re.fullmatch(r"t[0-9]+\.[cp]", sid):
                continue
            turn = turns.setdefault(sid, dict(segment=sid, role=quote["role"], quotes={}))
            turn["quotes"][f"{sid}/{key}"] = quote["quote"]
        payload["quote_catalog"] = [
            turns[sid] for sid in sorted(turns, key=lambda s: (int(s[1:-2]), s[-1]))
        ]
        body["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
        if len(items) <= profile["batch_items"] and _fits(body, budget):
            return [dict(channel="patient_k", ids=[i["id"] for i in items], body=body)]
        if len(items) == 1:
            raise ValueError("single K item exceeds request budget")
        return [req for item in items for req in batch([item])]

    # Independent item ledgers retain a passed judgment when its sibling needs retry.
    return [request for item in K_ITEMS.values() for request in batch([item])]


def parse_k(
    content: str, finish: str, public: dict[str, Any], ids: list[str], *, scoped_ids: bool = False
) -> dict[str, Any]:
    if scoped_ids:
        obj = json.loads(content, object_pairs_hook=_unique)
        aliases = {f"{q['segment']}/{k}": k for k, q in catalog(public).items()}
        if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
            raise ValueError("invalid K envelope")
        for row in obj["items"]:
            if not isinstance(row, dict) or not isinstance(row.get("quotes"), list):
                raise ValueError("invalid K quotes")
            if any(not isinstance(k, str) or k not in aliases for k in row["quotes"]):
                raise ValueError("unknown quote reference")
            row["quotes"] = [aliases[k] for k in row["quotes"]]
        content = json.dumps(obj, ensure_ascii=False)
    expanded = expand_reply(content, public)
    scores = parse_reply(
        expanded, [K_ITEMS[i] for i in ids], public_segments(public), finish_reason=finish
    )
    for row in json.loads(expanded)["items"]:
        obs = scores[row["id"]]
        if not obs.evidence_valid or not obs.reason.strip():
            raise ValueError("invalid K quote")
        if obs.status == "na":
            continue
        positions = []
        for quote in row["quotes"]:
            match = re.fullmatch(r"t([0-9]+)\.([pc])", quote["segment"])
            if not match or (match[2] == "p") != (quote["role"] == "patient"):
                raise KEvidenceError("K requires current dialogue evidence")
            positions.append((int(match[1]), match[2] == "p"))

        def error(rule: str) -> KEvidenceError:
            selected = [q["segment"] for q in row["quotes"]]
            return KEvidenceError(f"{rule}; item={row['id']}, selected_segments={selected}")

        if not obs.opportunity or positions != sorted(positions):
            raise error("K requires chronological opportunity evidence")
        if obs.raw_score:
            if len({t for t, patient in positions if patient}) < 2:
                raise error("K requires two distinct patient replies")
        elif not positions or not any(p[1] and p > positions[0] for p in positions[1:]):
            raise KEvidenceError("K zero requires an opportunity and later patient response")
    return scores
