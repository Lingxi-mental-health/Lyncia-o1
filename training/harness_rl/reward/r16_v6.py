"""Opt-in v6 positive judging; the r16 v5 safety path is deliberately untouched."""

from __future__ import annotations
import json
import math
import os
from harness_rl.reward import r16_judge as judge
from harness_rl.reward.rubrics import v6
from harness_rl.reward.v6_budget import BudgetExceeded, configured_budget
from harness_rl.util.judge_trace import traced

VERSION = v6.VERSION + "-reward-only-dialogue-v2"


def dialogue_context(context):
    # Explicit allowlist: never serialize histories, goals, homework, plans,
    # client analyses or newly added free-text state fields into a judge request.
    return {
        key: context[key]
        for key in ("therapy", "therapy_stage", "ended_by", "max_turns", "unit", "curriculum")
        if key in context
    }


def numeric_request(items, segments, context):
    # Segments come from current EpisodeResult turns: spoken counselor text and
    # patient utterances, not policy prompts, raw reasoning or course memory.
    request = v6.build_judge_request(items, segments, dialogue_context(context))
    request["system"] = (v6.ASSET_ROOT / "judge_reward_only.txt").read_text()
    request["payload"]["response_contract"] = "reward-only-v1"
    for item in request["payload"]["items"]:
        item.pop("min_positive_evidence_for_full", None)
    schema = judge.object_schema(
        {
            "items": judge.object_schema(
                {item["id"]: {"type": "number", "enum": [0, 0.5, 1]} for item in items}
            )
        }
    )
    messages = [
        {"role": "system", "content": request["system"]},
        {"role": "user", "content": json.dumps(request["payload"], ensure_ascii=False)},
    ]
    return request, schema, messages


def normalize_rewards(obj, items):
    expected = [item["id"] for item in items]
    if len(set(expected)) != len(expected):
        raise ValueError("duplicate input rubric IDs")
    if not isinstance(obj, dict) or set(obj) != {"items"} or not isinstance(obj["items"], dict):
        raise ValueError("expected items object containing only numeric rewards")
    if set(obj["items"]) != set(expected):
        raise ValueError("missing or extra reward IDs")
    rows = []
    for key in expected:
        value = obj["items"][key]
        if type(value) not in (int, float) or not math.isfinite(value) or value not in (0, 0.5, 1):
            raise ValueError("reward must be a finite number in {0, 0.5, 1}")
        rows.append(dict(id=key, status="scored", score=value))
    return {"items": rows}


def enabled():
    value = os.environ.get("HARNESS_R16_RUBRICS", "v5")
    if value not in ("v5", "v6"):
        raise ValueError("HARNESS_R16_RUBRICS must be v5 or v6")
    return value == "v6"


def stage_name(value):
    names = {
        "S1": "S1",
        "S2": "S2",
        "S3": "S3",
        "问题概念化与目标设定": "S1",
        "conceptualization": "S1",
        "核心认知与行为干预": "S2",
        "intervention": "S2",
        "巩固与复发预防": "S3",
        "巩固与结束": "S3",
        "consolidation": "S3",
    }
    if value not in names:
        raise ValueError(f"unknown therapeutic stage: {value}")
    return names[value]


def selected(state, curriculum, *, course=False):
    stage = stage_name(state.stage)
    history = state.history_list or []
    previous = history[-1].get("session_stage") if history else None
    transition = bool(previous and stage_name(previous) == "S1" and stage == "S2")
    evidence = ["course_history"] if course else []
    if course and state.session_focus:
        evidence.append("frozen_goals")
    selection = v6.select_items(
        curriculum=curriculum,
        profile=state.modality,
        stage=stage,
        transition=transition,
        available_evidence=evidence,
    )
    # Cross-session judgments require actual concatenated session transcripts;
    # a memory summary in a single-session context cannot satisfy them.
    selection["items"] = [i for i in selection["items"] if (i["family"] == "L") == course]
    return selection


def batches(items, segments, context):
    if not items:
        return []
    try:
        budget = configured_budget()
        limits = {
            "simple": int(os.environ.get("HARNESS_V6_SIMPLE_BATCH", "48")),
            "complex": int(os.environ.get("HARNESS_V6_COMPLEX_BATCH", "12")),
        }
        max_bytes = int(os.environ.get("HARNESS_V6_MAX_PROMPT_BYTES", "480000"))
        if min(*limits.values(), max_bytes) <= 0:
            raise ValueError("batch limits must be positive")

        def check(batch):
            request, schema, messages = numeric_request(batch, segments, context)
            if (
                len(json.dumps(dict(request=request, schema=schema), ensure_ascii=False).encode())
                > max_bytes
            ):
                raise BudgetExceeded("v6 request exceeds byte limit")
            budget.check(messages, schema, budget.output_tokens([i["id"] for i in batch]))

        result = []
        for complexity, limit in limits.items():
            current = []
            for item in (i for i in items if i["complexity"] == complexity):
                candidate = current + [item]
                try:
                    if len(candidate) > limit:
                        raise BudgetExceeded("batch item limit")
                    check(candidate)
                except BudgetExceeded:
                    if not current:
                        raise
                    result.append(current)
                    current = []
                    check([item])  # A single oversized item fails before any request.
                current.append(item)
            if current:
                result.append(current)
        if sum(map(len, result)) != len(items):
            raise ValueError("unknown rubric complexity")
        return result
    except ValueError as exc:
        raise judge.ScoringInfrastructureError(str(exc)) from exc


@traced("v6_positive_rubric")
def score_items(items, segments, context, chat=None):
    if not items:
        raise ValueError("empty v6 batch")
    request, schema, _ = numeric_request(items, segments, context)
    ids = [i["id"] for i in items]
    if chat is None:
        if os.environ.get("HARNESS_V6_BACKEND", "local") == "qianfan":
            from harness_rl.reward.v6_cloud import chat
        else:
            from harness_rl.config import judge_chat

            chat = judge_chat
    budget = configured_budget()
    output_budget = budget.output_tokens(ids)
    token_checks = []

    def transport(messages, **kwargs):
        # judge.request adds validation feedback before retrying. Check the exact
        # outgoing messages on EVERY attempt, before calling the model transport.
        token_checks.append(budget.check(messages, schema, output_budget))
        return chat(messages, **{**kwargs, "max_tokens": output_budget})

    result = judge.request(
        request["system"],
        request["payload"],
        lambda obj: None,
        transport,
        schema=schema,
        normalize=lambda obj: normalize_rewards(obj, items),
    )
    result["evidence_validation"] = "not_requested"
    result["token_checks"] = token_checks
    result["version"] = VERSION
    result["canonical_items"] = [{"id": i["id"], "family": i["family"]} for i in items]
    # R18 training scopes differ from the published benchmark protocol.
    result["benchmark_observations"] = (
        []
        if os.environ.get("HARNESS_R18") == "1"
        else v6.benchmark_observations(items, result["result"]["items"])
    )
    return result


def summarize(entries):
    items = []
    rows = []
    observations = []
    for entry in entries:
        if entry.get("version") != VERSION:
            continue  # separate v5 closure checks
        items.extend(entry["canonical_items"])
        rows.extend(entry["result"]["items"])
        observations.extend(entry["benchmark_observations"])
    result = v6.aggregate(items, rows)
    result["benchmark_observations"] = observations
    return result
