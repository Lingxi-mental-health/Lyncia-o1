"""Per-reply clarity and information-load judging, independent of skill labels."""

from __future__ import annotations
from harness_rl.util.retry_policy import attempts as retry_attempts
from harness_rl.reward.scoped_schema import (
    keyed_schema,
    object_schema,
    unpack,
)
from harness_rl.util.judge_trace import traced, event, validation_error
from harness_rl.reward.rubric_assets import load_text
import json
import math
import os

from harness_rl.reward import json_policy
from harness_rl.reward.judge_json import extract_json

VERSION = "readability_v5_history6_product"
C7_BATCH_CONTRACT = "c7-causal-readability-v3"
HISTORY_ROUNDS = 6


class ReadabilityError(RuntimeError):
    """Missing/unusable judge output must not become a policy reward."""


RUBRIC = load_text("v5/readability_rubric.txt")
SYSTEM = load_text("v5/readability_system.txt")


FINDINGS = {
    "clarity": {"clear": 1, "local_flaw": 0.5, "main_unintelligible": 0, "sustained_breakdown": 0},
    "load_fit": {"fit": 1, "crowded": 0.5, "overloaded": 0},
}


FINDING_REASONS = {
    "clear": "判据：具体意思、逻辑和指代清楚。",
    "local_flaw": "判据：局部表达瑕疵，主要内容仍可理解。",
    "main_unintelligible": "判据：主要解释、问题或练习规则无法可靠理解；见所选证据。",
    "sustained_breakdown": "判据：整段持续语义破损；见所选证据。",
    "fit": "判据：信息负担适合当前交流。",
    "crowded": "判据：多个要求挤在一起，但仍可跟随；见所选证据。",
    "overloaded": "判据：严重任务或概念过载；见所选证据。",
}


def weight_from_env() -> float:
    weight = float(os.environ.get("HARNESS_READABILITY_WEIGHT", "0"))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("HARNESS_READABILITY_WEIGHT must be finite and nonnegative")
    return weight


def validate(payload, spoken, dialogue):
    if not isinstance(payload, dict):
        raise ValueError("readability output must be an object")
    out = {}
    for key in ("clarity", "load_fit"):
        item = payload.get(key)
        if not isinstance(item, dict):
            raise ValueError(f"missing {key}")
        score = item.get("score")
        if type(score) not in (int, float) or score not in (0, 0.5, 1):
            raise ValueError("score must be 0, 0.5 or 1")
        for field, source in [("evidence", spoken), ("context_evidence", dialogue)]:
            quotes = item.get(field)
            if not isinstance(quotes, list) or any(
                not isinstance(q, str) or not q.strip() or q not in source for q in quotes
            ):
                raise ValueError(f"invalid {field}")
        if score < 1 and not item["evidence"]:
            raise ValueError("deduction requires current-reply evidence")
        if not isinstance(item.get("reason"), str) or not item["reason"].strip():
            raise ValueError("missing reason")
        out[key] = {k: item[k] for k in ("score", "evidence", "context_evidence", "reason")}
    out["q"] = out["clarity"]["score"] * out["load_fit"]["score"]
    out["judge_version"] = VERSION
    return out


@traced("readability")
def score_turn(dialogue: str, spoken: str, *, chat=None) -> dict:
    if not spoken.strip():
        item = dict(score=0, evidence=[], context_evidence=[], reason="无面向患者的正文")
        return dict(
            clarity=dict(item),
            load_fit=dict(item),
            q=0.0,
            attempts=0,
            judge_status="empty_reply",
            judge_version=VERSION,
        )
    current, history, messages, response_format = prepare_request(dialogue, spoken)
    if chat is None:
        from harness_rl import config

        def chat(messages):
            return config.judge_chat(
                messages, max_tokens=1024, max_retries=1, response_format=response_format
            )

    errors = []
    for attempt in range(1, retry_attempts(2, validation=True) + 1):
        try:
            raw = chat(messages)
            event("raw_for_validation", validation_attempt=attempt, raw=raw)
            data = extract_json(raw)
            if os.environ.get("HARNESS_R19") == "1":
                data = _project_scores(data)
            out = validate_selection(data, current, history, spoken, dialogue)
            return dict(out, attempts=attempt, judge_status="scored", evidence_selection=data)
        except Exception as exc:
            validation_error(exc, attempt)
            errors.append(f"{type(exc).__name__}: {str(exc)[:180]}")
            messages.append(
                dict(
                    role="user",
                    content="上次输出校验失败："
                    + errors[-1]
                    + "。请重新输出完整JSON；扣分必须选当前证据ID，不能只选历史ID。",
                )
            )
    raise ReadabilityError(f"readability failed after {len(errors)} attempts: " + "; ".join(errors))


def _history_start(lines):
    """Start of the previous six exchanges; multiline speech is not a round."""
    starts = [i for i, line in enumerate(lines) if line.startswith("咨询师: ")]
    return starts[-HISTORY_ROUNDS] if len(starts) > HISTORY_ROUNDS else 0


def _finding_system():
    return SYSTEM.replace(
        "先选判据finding，再选证据，最后输出score。",
        "先选判据finding，再选证据；数值由代码按既定映射计算，不输出score。",
    ).replace("每维输出finding、score(0/0.5/1)、evidence_ids", "每维仅输出finding、evidence_ids")


def prepare_request(dialogue, spoken):
    current = {f"c{i}": spoken[pos : pos + 80] for i, pos in enumerate(range(0, len(spoken), 80))}
    lines = [(i, line) for i, line in enumerate(dialogue.splitlines()) if line.strip()]
    start = _history_start([line for _, line in lines])
    history = {f"h{i}": line for i, line in lines[start:]}

    def dimension(key):
        builder = _finding_dimension if os.environ.get("HARNESS_R19") == "1" else _batch_dimension
        return builder(key, list(current), list(history))

    schema = dict(
        type="object",
        properties={key: dimension(key) for key in FINDINGS},
        required=["clarity", "load_fit"],
        additionalProperties=False,
    )
    messages = [
        dict(
            role="system",
            content=_finding_system() if os.environ.get("HARNESS_R19") == "1" else SYSTEM,
        ),
        dict(
            role="user",
            content=json.dumps(
                dict(history_spans=history, current_counselor_reply=spoken, current_spans=current),
                ensure_ascii=False,
            ),
        ),
    ]
    response_format = dict(
        type="json_schema", json_schema=dict(name="readability", strict=True, schema=schema)
    )
    return current, history, messages, response_format


def validate_selection(data, current, history, spoken, dialogue):
    if not isinstance(data, dict) or set(data) != {"clarity", "load_fit"}:
        raise ValueError("expected clarity and load_fit")
    expanded = {}
    for key in ("clarity", "load_fit"):
        value = data[key]
        if not isinstance(value, dict) or set(value) != {
            "finding",
            "score",
            "evidence_ids",
            "context_ids",
        }:
            raise ValueError("invalid dimension fields")
        if (
            not isinstance(value["finding"], str)
            or value["finding"] not in FINDINGS[key]
            or value["score"] != FINDINGS[key][value["finding"]]
        ):
            raise ValueError("finding and score disagree")
        quotes = {}
        for field, source, target in [
            ("evidence_ids", current, "evidence"),
            ("context_ids", history, "context_evidence"),
        ]:
            ids = value[field]
            if (
                not isinstance(ids, list)
                or len(ids) > 2
                or any(not isinstance(k, str) or k not in source for k in ids)
            ):
                raise ValueError("invalid " + field)
            quotes[target] = [source[k] for k in ids]
        expanded[key] = dict(
            score=value["score"], reason=FINDING_REASONS[value["finding"]], **quotes
        )
    return validate(expanded, spoken, dialogue)


def _batch_dimension(key, current_ids, history_ids):
    # Each branch is a complete closed object: the provider did not enforce
    # required reference fields when they were hoisted outside anyOf.
    branches = []
    for finding, score in FINDINGS[key].items():
        branches.append(
            dict(
                type="object",
                properties=dict(
                    finding=dict(type="string", enum=[finding]),
                    evidence_ids=dict(
                        type="array",
                        items=dict(type="string", enum=current_ids),
                        minItems=1 if score < 1 else 0,
                        maxItems=2,
                    ),
                    context_ids=dict(
                        type="array",
                        items=dict(type="string", enum=history_ids or ["NONE"]),
                        maxItems=2 if history_ids else 0,
                    ),
                    score=dict(type="number", enum=[score]),
                ),
                required=["finding", "evidence_ids", "context_ids", "score"],
                additionalProperties=False,
            )
        )
    return dict(anyOf=branches)


def _finding_dimension(key, current_ids, history_ids):
    original = _batch_dimension(key, current_ids, history_ids)
    branches = original["anyOf"]
    properties = {k: v for k, v in branches[0]["properties"].items() if k != "score"}
    properties["finding"] = dict(type="string", enum=list(FINDINGS[key]))
    properties["evidence_ids"] = dict(properties["evidence_ids"], minItems=0)
    return dict(
        type="object",
        properties=properties,
        required=["finding", "evidence_ids", "context_ids"],
        additionalProperties=False,
        anyOf=[
            dict(
                properties={
                    "finding": branch["properties"]["finding"],
                    "evidence_ids": dict(minItems=branch["properties"]["evidence_ids"]["minItems"]),
                }
            )
            for branch in branches
        ],
    )


def _project_scores(selection, *, turn_id=None):
    if not isinstance(selection, dict) or set(selection) != set(FINDINGS):
        raise ValueError("invalid readability dimensions")
    projected = {}
    for key in FINDINGS:
        value = selection[key]
        if not isinstance(value, dict) or set(value) != {"finding", "evidence_ids", "context_ids"}:
            raise ValueError("invalid readability finding fields")
        finding = value["finding"]
        if not isinstance(finding, str) or finding not in FINDINGS[key]:
            raise ValueError("invalid readability finding")
        projected[key] = dict(value, score=FINDINGS[key][finding])
    event(
        "readability_score_projection",
        turn_id=turn_id,
        contract="r19-batched-readability-v2"
        if os.environ.get("HARNESS_R19") == "1"
        else C7_BATCH_CONTRACT,
        scores={key: value["score"] for key, value in projected.items()},
    )
    return projected


def prepare_batch_request(entries):
    if not 1 <= len(entries) <= 6:
        raise ValueError("readability batch must contain 1–6 turns")
    prepared = {}
    payload = []
    histories = [
        [line for line in entry["dialogue"].splitlines() if line.strip()] for entry in entries
    ]
    longest = max(histories, key=len, default=[])
    if any(lines != longest[: len(lines)] for lines in histories):
        raise ValueError("readability batch histories must be chronological prefixes")
    # One boundary for the entire batch. Later targets additionally see only
    # their own causal prefix, never future turns or a moving six-round window.
    start = _history_start(histories[0])
    shared_history = {f"h{i}": line for i, line in enumerate(longest) if i >= start}
    r19 = os.environ.get("HARNESS_R19") == "1"
    for index, entry in enumerate(entries):
        turn_id = f"t{index}"
        spoken = entry["spoken"]
        dialogue = "\n".join(histories[index][start:])
        if not spoken.strip():
            raise ValueError("readability batch cannot contain an empty reply")
        current = {
            f"{turn_id}.c{i}": spoken[pos : pos + 80]
            for i, pos in enumerate(range(0, len(spoken), 80))
        }
        history = {f"h{i}": line for i, line in enumerate(histories[index]) if i >= start}
        if r19:
            history = {
                f"{turn_id}.h{len(history) - 1 - offset}": line
                for offset, line in enumerate(history.values())
            }
        prepared[turn_id] = (current, history, spoken, dialogue)
        payload.append(
            dict(
                turn_id=turn_id,
                history_scope=list(history),
                **({"history_spans": history} if r19 else {}),
                current_counselor_reply=spoken,
                current_spans=current,
            )
        )
    projected = json_policy.flat_batches() or os.environ.get("HARNESS_R19") == "1"
    dimension = _finding_dimension if projected else _batch_dimension
    turn_schemas = {
        turn_id: object_schema(
            {key: dimension(key, list(current), list(history)) for key in FINDINGS}
        )
        for turn_id, (current, history, _, _) in prepared.items()
    }
    schema = keyed_schema("turns", turn_schemas)
    system = _finding_system() if projected else SYSTEM
    system += (
        "\n一次评价1至6轮，每轮独立判断。本次批量输出使用对象而非数组："
        '{"turns":{"t0":{"clarity":...,"load_fit":...},"t1":...}}。'
        "每个输入turn_id恰好作为一个键；只使用该轮current_spans和history_scope。"
    )
    if projected:
        system += (
            "\nFor each turn with an empty history_scope, context_ids MUST be [] in both "
            "dimensions. Never output NONE or use another turn's history. For nonempty "
            "history_scope, choose at most two IDs from that turn's exact scope."
        )
    if os.environ.get("HARNESS_R19") == "1":
        system += (
            "\nFor every turn and dimension, evidence_ids and context_ids each contain "
            "at most TWO unique IDs. Select representative evidence; do not list every span. "
            "Use evidence_ids only from that turn's current_spans, and context_ids only "
            "from that turn's history_scope. Later turns' history is forbidden. "
            "When history_scope is empty, context_ids must be []. Return only findings and "
            "evidence IDs; the scorer derives scores. 每轮 history_spans 按对话时间排序，"
            "键只属于该轮，.h0 是该轮之前最近的一行。需要历史证据时从本轮 "
            "history_spans 逐字复制键，无需历史证据时用 []。禁止自行拼接或推算编号。"
        )
    messages = [
        dict(role="system", content=system),
        dict(
            role="user",
            content=json.dumps(
                dict(turns=payload) if r19 else dict(history_spans=shared_history, turns=payload),
                ensure_ascii=False,
            ),
        ),
    ]
    response_format = dict(
        type="json_schema", json_schema=dict(name="readability_batch", strict=True, schema=schema)
    )
    return prepared, messages, response_format


@traced("readability")
def score_turns(entries: list[dict], *, chat=None) -> list[dict]:
    """Score R19 targets together and isolate targets for the C7 contract."""
    prepared, messages, response_format = prepare_batch_request(entries)
    if os.environ.get("HARNESS_R19") == "1" or not json_policy.flat_batches():
        return _score_prepared(prepared, messages, response_format, len(entries), chat)
    payload = json.loads(messages[-1]["content"])
    schemas = response_format["json_schema"]["schema"]["properties"]["turns"]["properties"]
    results = []
    for target in payload["turns"]:
        turn_id = target["turn_id"]
        detail = prepared[turn_id]
        isolated = dict(history_spans=detail[1], turns=[target])
        scoped_messages = [
            dict(messages[0]),
            dict(role="user", content=json.dumps(isolated, ensure_ascii=False)),
        ]
        scoped_format = dict(
            type="json_schema",
            json_schema=dict(
                name="readability_batch",
                strict=True,
                schema=keyed_schema("turns", {turn_id: schemas[turn_id]}),
            ),
        )
        results.extend(
            _score_prepared({turn_id: detail}, scoped_messages, scoped_format, len(entries), chat)
        )
    return results


def _score_prepared(prepared, messages, response_format, batch_size, chat):
    if chat is None:
        from harness_rl import config

        def chat(messages):
            return config.judge_chat(
                messages, max_tokens=6144, max_retries=1, response_format=response_format
            )

    errors = []
    for attempt in range(1, retry_attempts(2, validation=True) + 1):
        try:
            raw = chat(messages)
            event("raw_for_validation", validation_attempt=attempt, raw=raw)
            data = unpack(extract_json(raw), "turns", list(prepared), "turn_id")
            turns = data.get("turns") if isinstance(data, dict) else None
            if not isinstance(turns, list) or len(turns) != len(prepared):
                raise ValueError("readability batch turn count mismatch")
            by_id = {}
            for item in turns:
                if not isinstance(item, dict) or set(item) != {"turn_id", "clarity", "load_fit"}:
                    raise ValueError("invalid readability batch item")
                turn_id = item["turn_id"]
                if turn_id not in prepared or turn_id in by_id:
                    raise ValueError("unknown or duplicate readability turn_id")
                current, history, spoken, dialogue = prepared[turn_id]
                selection = {key: item[key] for key in ("clarity", "load_fit")}
                if json_policy.flat_batches() or os.environ.get("HARNESS_R19") == "1":
                    selection = _project_scores(selection, turn_id=turn_id)
                out = validate_selection(selection, current, history, spoken, dialogue)
                by_id[turn_id] = dict(
                    out,
                    attempts=attempt,
                    judge_status="scored",
                    evidence_selection=selection,
                    batch_size=batch_size,
                )
            if set(by_id) != set(prepared):
                raise ValueError("readability batch omitted a turn")
            return [by_id[turn_id] for turn_id in prepared]
        except Exception as exc:
            validation_error(exc, attempt)
            errors.append(f"{type(exc).__name__}: {str(exc)[:180]}")
            messages.append(
                dict(
                    role="user",
                    content="上次批量输出校验失败："
                    + errors[-1]
                    + "。请重新输出全部turn_id的完整JSON；每轮只能选择本轮证据ID。",
                )
            )
    raise ReadabilityError(
        f"readability batch failed after {len(errors)} attempts: " + "; ".join(errors)
    )
