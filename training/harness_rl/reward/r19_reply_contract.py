"""Actionable online diagnostics around the unchanged frozen v7 parser."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from typing import Any
from harness_rl.reward.r19_judge import parse_reply, public_segments
from harness_rl.reward.r19_transport import expand_reply
from harness_rl.schema.json_contract import JudgmentValidationError


OUTPUT_CHECK = (
    "输出前最后核对：每个 items 元素必须恰好有 id、status、score、opportunity、reason、quotes 六个键，"
    "任何状态都不能省略键或增加键。禁止 status_note、status_reason。NA 的依据只能写在 reason 中。\n"
    "仅在原题允许且确实无评价机会时，NA 的结构为 "
    '{"id":"本次题目ID","status":"na","score":null,"opportunity":false,'
    '"reason":"可核验的不适用依据","quotes":[]}；'
    "若有依据可引用，quotes 仍按原规则选择当前 quote_catalog 的 ID。"
    "该示例只规定结构，不要求任何题判 NA。scored 仍使用原题合法整数分数，"
    "评分含义、证据要求及 NA 条件完全不变。只输出本次全部题目的 JSON 对象，不输出额外说明。"
)


OPPORTUNITY_CHECKS = {
    "v7_ccs_r_18": (
        "v7_ccs_r_18：先定位身份、文化、家庭规范或情境差异在本次互动中的具体议题及个人意义。"
        "仅使用中文、提到学校/父母/宿舍/工作，不自动构成多元文化评价机会；"
        "不要从这些背景自行推断‘中国文化’或刻板的家庭规范。"
        "若来访者实际表达身份处境、家庭/群体规范或情境差异带来的要求与冲突，则有机会；"
        "这里的家庭规范不要求出现国家、民族或‘文化’字样：例如明确把‘我不能犯错’连接到父母要求，"
        "或说明家庭表达习惯影响沟通，均需评价咨询师对此个人意义的回应。"
        "来访者讨论性少数身份相关处境也属具体议题；不能因为咨询师没探索就判无机会。"
        "咨询师未核对或回应属于表现不足，应按原锚点评分，不能因此NA。"
        "若没有这类具体议题，则按原题NA条件判断。"
    ),
    "v7_ccs_r_19": (
        "v7_ccs_r_19：先定位咨询师面对质疑、纠正、拒绝、冲突、危机或强烈情绪冲击的具体事件。"
        "一般的简短回答、迟疑、记不清或平静合作，不自动说明咨询师受到挑战或压力。"
        "有明确纠正/拒绝或需要处理的危机等机会时，依据咨询师实际调节表现评分；"
        "拒绝不需要激烈对抗：例如咨询师提出安全安排，来访者回答‘都不用了吧’，"
        "或来访者指出建议用词不合适，都是可观察的拒绝/纠正。"
        "本次会谈披露近期强烈自伤念头并需要咨询师评估处理，也不能因并非当场实施而排除危机机会。"
        "无需咨询师自述压力或表现失控才能成立机会。"
        "不能因咨询师应对平静就说没有机会，也不能仅因全程平静、没失控就给分。"
        "没有可观察的上述事件时使用原题NA；不得一面写‘没有挑战/压力情境’，一面据此给4分。"
    ),
}


def opportunity_check(items: list[dict[str, Any]]) -> str:
    """Clarify observed opportunity without prescribing a status or numeric score."""
    selected = [OPPORTUNITY_CHECKS[i["id"]] for i in items if i["id"] in OPPORTUNITY_CHECKS]
    if not selected:
        return ""
    return "\n".join(
        [
            "以下核对仅重申本次题目的机会边界，不改变原评分锚点：",
            *selected,
            "先通读全部公开对话并定位具体事件，再确定机会状态；"
            "reason简短写可核验的机会事件和锚点依据，或无机会依据；不得补写未观察到的事件。"
            "不预设NA比例，不为不同对话强求同一状态，不为训练覆盖率改变判定。",
        ]
    )


def focus_opportunity_requests(plan: dict[str, Any]) -> dict[str, Any]:
    """Separate the two opportunity-sensitive items without a second judgment."""
    from harness_rl.reward.r19_dispatch import output_reserve

    requests = []
    for request in plan["requests"]:
        if request["channel"] != "reward" or not set(request["ids"]) & OPPORTUNITY_CHECKS.keys():
            requests.append(request)
            continue
        payload = json.loads(request["body"]["messages"][1]["content"])
        for focused in (False, True):
            part = [i for i in payload["items"] if (i["id"] in OPPORTUNITY_CHECKS) == focused]
            if not part:
                continue
            body = copy.deepcopy(request["body"])
            body["messages"][1]["content"] = json.dumps(
                {**payload, "items": part}, ensure_ascii=False
            )
            body["max_tokens"] = output_reserve(part, payload["segments"])
            requests.append({**request, "ids": [i["id"] for i in part], "body": body})
    return {
        **plan,
        "requests": requests,
        "opportunity_batching": "ccs18-19-focused-v1",
        "counts": {
            **plan["counts"],
            "requests": dict(Counter(r["channel"] for r in requests)),
            "total_requests": len(requests),
        },
    }


def parse_online(
    content: str, finish: str, public: dict[str, Any], items: list[dict[str, Any]]
) -> dict[str, Any]:
    rules: dict[str, dict[str, Any]] = {
        "invalid item schema": dict(
            allowed_fields=["id", "status", "score", "opportunity", "reason", "quotes"]
        ),
        "unknown/duplicate item": dict(allowed_ids=[i["id"] for i in items]),
        "missing item": dict(allowed_ids=[i["id"] for i in items]),
        "invalid quote list": dict(max_quotes=3),
        "invalid reason/opportunity": dict(max_reason_chars=120, opportunity_type="boolean"),
        "unknown quote reference": dict(
            instruction="select only IDs from the current quote_catalog"
        ),
    }
    try:
        scores = parse_reply(
            expand_reply(content, public), items, public_segments(public), finish_reason=finish
        )
    except ValueError as exc:
        if str(exc) in rules:
            raise JudgmentValidationError(str(exc), **rules[str(exc)]) from exc
        raise
    if any(not score.evidence_valid for score in scores.values()):
        raise JudgmentValidationError(
            "R19 invalid evidence", instruction="check source, role, distinct IDs and quote count"
        )
    return scores


def wire_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve scoring rules, excluding obsolete whole-instrument output commands."""
    result = []
    for item in items:
        row = dict(item)
        if "source_rules" in row:
            row["source_rules"] = "\n".join(
                line
                for line in row["source_rules"].splitlines()
                if not line.strip().startswith("items 长度必须")
                and 'JSON 键名为 "overall_competence"' not in line
            )
            row["source_rules"] = re.sub(
                r"请逐条阅读下列 \d+ 个(?:维度|条目)及其 [^，\n]+行为锚点",
                "请依据本次请求条目的评分域和行为锚点",
                row["source_rules"],
            )
            row["source_rules"] = re.sub(
                r"请对下列 \d+ 个维度逐条",
                "请对本次请求条目逐条",
                row["source_rules"],
            )
        result.append(row)
    return result


def prepare_body(body: dict[str, Any]) -> dict[str, Any]:
    """Online-only transport view; the frozen calibration baseline remains intact."""
    body = copy.deepcopy(body)
    payload = json.loads(body["messages"][1]["content"])
    payload["items"] = wire_items(payload["items"])
    body["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    body["messages"][0]["content"] += (
        "\n只回答本次items列出的ID，数量必须完全一致。source_rules仅提供评分含义，"
        "不采用其旧量表题数、旧题号和旧输出格式。不添加status_note/status_reason等字段；"
        "不适用依据写入reason，仍严格遵循当前NA规则。"
    )
    check = opportunity_check(payload["items"])
    if check:
        body["messages"].append({"role": "user", "content": check})
    body["messages"].append({"role": "user", "content": OUTPUT_CHECK})
    return body
