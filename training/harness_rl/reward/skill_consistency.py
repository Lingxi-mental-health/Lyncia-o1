"""One asynchronous-call target per turn; no rankings or hidden policy think."""

from __future__ import annotations
from harness_rl.util.retry_policy import attempts as retry_attempts
from harness_rl.reward.scoped_schema import (
    keyed_schema,
    object_schema,
    unpack,
    flag_schema,
    unpack_flags,
    nonblank,
)
from harness_rl.util.judge_trace import traced, event, validation_error
from harness_rl.reward.rubric_assets import load_text

import json
import os

from harness_rl.reward import json_policy
from dataclasses import dataclass, field

from harness_rl.reward.judge_json import extract_json


VERSION = "skill_consistency_v7_concise"


class SkillConsistencyError(RuntimeError):
    """Infrastructure/unparseable score, with diagnostics for both attempts."""

    def __init__(self, message, *, attempt_log=None):
        super().__init__(message)
        self.attempt_log = attempt_log or []
        self.judge_version = VERSION


@dataclass
class ConsistencyResult:
    score: float
    items: list[dict]
    attempts: int
    attempt_log: list[dict] = field(default_factory=list)
    judge_version: str = VERSION


FINDINGS = {"not_implemented": 0, "partially_implemented": 0.5, "implemented": 1}

SYSTEM = load_text("v5/skill_consistency_system.txt")


FLAT_BATCH_INSTRUCTION = (
    '\nReturn one complete JSON object with exactly one top-level field "skills". '
    "Its keys are ALL the declared skill_ref IDs, including their turn prefix (for example t0.S1). "
    "Do not add a turns wrapper. Each skill has required_action, observed_action, finding, and evidence_ids. "
    "evidence_ids must contain every evidence ID for that skill's own turn, with boolean values; "
    "positive findings require at least one true. "
    "Evaluate each turn using only its own history_scope and evidence. "
    "Close every JSON object. No ellipses or markdown."
)


def _group_flat_skills(data: dict, prepared: dict) -> dict:
    skills = data.get("skills")
    expected = {ref for _, refs, _ in prepared.values() for ref in refs}
    if set(data) != {"skills"} or not isinstance(skills, dict) or set(skills) != expected:
        raise ValueError("flat skill batch has missing/extra skill identities")
    return {
        "turns": {
            turn_id: {"skills": {ref: skills[ref] for ref in refs}}
            for turn_id, (_, refs, _) in prepared.items()
        }
    }


def validate_result(payload: dict, skills: list[dict], spoken: str) -> list[dict]:
    items = payload.get("skills") if isinstance(payload, dict) else None
    if not isinstance(items, list) or len(items) != len(skills):
        raise ValueError("judge skill count mismatch")
    expected = {(s["skill_id"], s["skill_name"]) for s in skills}
    seen = set()
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("judge skill item must be an object")
        key = (item.get("skill_id"), item.get("skill_name"))
        if key not in expected or key in seen:
            raise ValueError("judge returned unknown or duplicate skill")
        seen.add(key)
        score = item.get("skill_consistency")
        if type(score) not in (int, float) or score not in (0, 0.5, 1):
            raise ValueError("judge score must be 0, 0.5 or 1")
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or any(
            not isinstance(q, str) or not q.strip() or q not in spoken for q in evidence
        ):
            raise ValueError("judge evidence must quote current spoken reply")
        if score > 0 and not evidence:
            raise ValueError("positive judge score requires evidence")
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("judge reason missing")
        out.append(
            dict(
                skill_id=key[0],
                skill_name=key[1],
                skill_consistency=float(score),
                evidence=evidence,
                reason=reason,
            )
        )
    if seen != expected:
        raise ValueError("judge did not cover declared skills")
    # Stable input order, even if judge reorders its output.
    by_key = {(i["skill_id"], i["skill_name"]): i for i in out}
    return [by_key[(s["skill_id"], s["skill_name"])] for s in skills]


def prepare_request(
    dialogue: str,
    spoken: str,
    skills: list[dict],
    *,
    modality: str,
    stage: str = "",
    goals: str = "",
):
    current = {
        f"E{i + 1}": spoken[pos : pos + 80] for i, pos in enumerate(range(0, len(spoken), 80))
    }
    refs = {f"S{i + 1}": skill for i, skill in enumerate(skills)}
    branches = []
    for finding, score in FINDINGS.items():
        branches.append(
            dict(
                type="object",
                properties=dict(
                    skill_ref=dict(type="string", enum=list(refs)),
                    required_action=dict(type="string", minLength=1, maxLength=80),
                    observed_action=dict(type="string", minLength=1, maxLength=80),
                    finding=dict(type="string", enum=[finding]),
                    evidence_ids=dict(
                        type="array",
                        items=dict(type="string", enum=list(current)),
                        minItems=0 if score == 0 else 1,
                        maxItems=len(current),
                    ),
                ),
                required=[
                    "skill_ref",
                    "required_action",
                    "observed_action",
                    "finding",
                    "evidence_ids",
                ],
                additionalProperties=False,
            )
        )
    schema = dict(
        type="object",
        properties=dict(
            skills=dict(
                type="array", items=dict(anyOf=branches), minItems=len(skills), maxItems=len(skills)
            )
        ),
        required=["skills"],
        additionalProperties=False,
    )
    context = dict(
        modality=modality,
        stage=stage,
        goals=goals,
        history_for_reference_only=dialogue,
        declared_skills=[
            dict(
                skill_ref=ref,
                **{
                    k: skill[k]
                    for k in ("skill_id", "skill_name", "sect", "skill_description")
                    if k in skill
                },
            )
            for ref, skill in refs.items()
        ],
    )
    current_payload = dict(
        evaluation_target="仅评价这里的当前正文，历史操作不算本轮实施",
        opening_without_patient=not bool(dialogue.strip()),
        current_counselor_reply=spoken,
        current_spans=current,
    )
    messages = [
        dict(role="system", content=SYSTEM),
        dict(role="user", content=json.dumps(context, ensure_ascii=False)),
        dict(role="user", content=json.dumps(current_payload, ensure_ascii=False)),
    ]
    response_format = dict(
        type="json_schema", json_schema=dict(name="skill_consistency", strict=True, schema=schema)
    )
    return current, refs, messages, response_format


def validate_selection(payload, current, refs, spoken):
    if not isinstance(payload, dict) or set(payload) != {"skills"}:
        raise ValueError("expected skills object")
    items = payload["skills"]
    if not isinstance(items, list) or len(items) != len(refs):
        raise ValueError("judge skill count mismatch")
    seen = set()
    expanded = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {
            "skill_ref",
            "required_action",
            "observed_action",
            "finding",
            "evidence_ids",
        }:
            raise ValueError("invalid skill fields")
        ref = item["skill_ref"]
        if not isinstance(ref, str) or ref not in refs or ref in seen:
            raise ValueError("unknown or duplicate skill_ref")
        seen.add(ref)
        ids = item["evidence_ids"]
        if (
            not isinstance(ids, list)
            or any(not isinstance(k, str) or k not in current for k in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("unknown or duplicate current evidence_ids")
        finding = item["finding"]
        if not isinstance(finding, str) or finding not in FINDINGS:
            raise ValueError("unknown action finding")
        if any(
            not isinstance(item[k], str) or not item[k].strip() or len(item[k]) > 80
            for k in ("required_action", "observed_action")
        ):
            raise ValueError("missing action comparison")
        skill = refs[ref]
        expanded.append(
            dict(
                skill_id=skill["skill_id"],
                skill_name=skill["skill_name"],
                skill_consistency=FINDINGS[finding],
                evidence=[current[k] for k in ids],
                reason=f"要求：{item['required_action']}；本轮：{item['observed_action']}；判据：{finding}",
            )
        )
    # Preserve the existing score/evidence checks and original identity ordering.
    validated = validate_result(dict(skills=expanded), list(refs.values()), spoken)
    by_ref = {item["skill_ref"]: item for item in items}
    for ref, item in zip(refs, validated):
        item.update(
            skill_ref=ref,
            **{
                k: by_ref[ref][k]
                for k in ("evidence_ids", "required_action", "observed_action", "finding")
            },
        )
    return validated


@traced("skill_consistency")
def score_turn(
    dialogue: str,
    spoken: str,
    skills: list[dict],
    *,
    modality: str,
    stage: str = "",
    goals: str = "",
    chat=None,
) -> ConsistencyResult:
    if not spoken.strip() or not 1 <= len(skills) <= 2:
        raise SkillConsistencyError("consistency requires spoken reply and 1–2 valid skills")
    if len({(s["skill_id"], s["skill_name"]) for s in skills}) != len(skills):
        raise SkillConsistencyError("duplicate declared skills")
    current, refs, messages, response_format = prepare_request(
        dialogue, spoken, skills, modality=modality, stage=stage, goals=goals
    )
    if chat is None:
        from harness_rl import config

        def chat(messages):
            return config.judge_chat(
                messages, max_tokens=2048, max_retries=1, response_format=response_format
            )

    errors, attempt_log = [], []
    for attempt in range(1, retry_attempts(2, validation=True) + 1):
        raw = None
        try:
            raw = chat(messages)
            event("raw_for_validation", validation_attempt=attempt, raw=raw)
            items = validate_selection(extract_json(raw), current, refs, spoken)
            attempt_log.append(dict(attempt=attempt, raw_response=raw, error=None))
            return ConsistencyResult(
                sum(i["skill_consistency"] for i in items) / len(items), items, attempt, attempt_log
            )
        except Exception as exc:
            validation_error(exc, attempt)
            error = f"{type(exc).__name__}: {str(exc)[:180]}"
            errors.append(error)
            attempt_log.append(dict(attempt=attempt, raw_response=raw, error=error))
            if attempt == 1 and raw is not None:
                messages.append(dict(role="assistant", content=raw))
                messages.append(
                    dict(
                        role="user",
                        content="上次输出校验失败："
                        + error
                        + "。请重新输出完整JSON。每个skill_ref恰好一次，只选current_spans中的证据编号；"
                        "implemented/partially_implemented至少一个证据，not_implemented允许空证据。不得为通过校验而更改实质判断。",
                    )
                )
    raise SkillConsistencyError(
        f"skill_consistency failed after {len(errors)} attempts: " + "; ".join(errors),
        attempt_log=attempt_log,
    )


def prepare_batch_request(entries):
    if not 1 <= len(entries) <= 6:
        raise ValueError("skill consistency batch must contain 1–6 turns")
    prepared = {}
    payload = []
    all_refs, all_evidence = [], []
    histories = [
        [line for line in entry["dialogue"].splitlines() if line.strip()] for entry in entries
    ]
    longest = max(histories, key=len, default=[])
    if any(lines != longest[: len(lines)] for lines in histories):
        raise ValueError("skill consistency batch histories must be chronological prefixes")
    shared_history = {f"h{i}": line for i, line in enumerate(longest)}
    for index, entry in enumerate(entries):
        turn_id = f"t{index}"
        spoken = entry["spoken"]
        skills = entry["skills"]
        if not spoken.strip() or not 1 <= len(skills) <= 2:
            raise SkillConsistencyError("batch entries require spoken reply and 1–2 valid skills")
        if len({(s["skill_id"], s["skill_name"]) for s in skills}) != len(skills):
            raise SkillConsistencyError("duplicate declared skills")
        current = {
            f"{turn_id}.E{i + 1}": spoken[pos : pos + 80]
            for i, pos in enumerate(range(0, len(spoken), 80))
        }
        refs = {f"{turn_id}.S{i + 1}": skill for i, skill in enumerate(skills)}
        prepared[turn_id] = (current, refs, spoken)
        all_refs.extend(refs)
        all_evidence.extend(current)
        payload.append(
            dict(
                turn_id=turn_id,
                modality=entry["modality"],
                stage=entry.get("stage", ""),
                goals=entry.get("goals", ""),
                history_scope=[f"h{i}" for i in range(len(histories[index]))],
                evaluation_target="仅评价本轮正文，历史操作不算本轮实施",
                opening_without_patient=not bool(entry["dialogue"].strip()),
                current_counselor_reply=spoken,
                current_spans=current,
                declared_skills=[
                    dict(
                        skill_ref=ref,
                        **{
                            k: skill[k]
                            for k in ("skill_id", "skill_name", "sect", "skill_description")
                            if k in skill
                        },
                    )
                    for ref, skill in refs.items()
                ],
            )
        )
    turn_schemas = {}
    for turn_id, (current, refs, _) in prepared.items():
        skill_schemas = {}
        for ref in refs:
            branches = [
                object_schema(
                    dict(
                        required_action=nonblank(80),
                        observed_action=nonblank(80),
                        finding=dict(type="string", enum=[finding]),
                        evidence_ids=flag_schema(current, require_any=score > 0),
                    )
                )
                for finding, score in FINDINGS.items()
            ]
            skill_schemas[ref] = dict(anyOf=branches)
        turn_schemas[turn_id] = keyed_schema("skills", skill_schemas)
    schema = keyed_schema("turns", turn_schemas)
    system = SYSTEM + (
        "\n一次评价1至6轮。批量输出以固定对象键代替数组："
        '{"turns":{"t0":{"skills":{"t0.S1":{"required_action":"...",'
        '"observed_action":"...","finding":"implemented",'
        '"evidence_ids":{"t0.E1":true}}}},"t1":...}}。'
        "每轮和每个声明技能恰好一个键。evidence_ids必须列出本轮全部证据编号，"
        "引用填true，否则false；正分至少引用一项。不得引用其他轮的证据或技能。"
    )
    if json_policy.flat_batches() or os.environ.get("HARNESS_R19") == "1":
        schema = keyed_schema(
            "skills",
            {
                ref: item
                for turn in turn_schemas.values()
                for ref, item in turn["properties"]["skills"]["properties"].items()
            },
        )
        system = SYSTEM + FLAT_BATCH_INSTRUCTION
    messages = [
        dict(role="system", content=system),
        dict(
            role="user",
            content=json.dumps(
                dict(history_spans_for_reference_only=shared_history, turns=payload),
                ensure_ascii=False,
            ),
        ),
    ]
    response_format = dict(
        type="json_schema",
        json_schema=dict(name="skill_consistency_batch", strict=True, schema=schema),
    )
    return prepared, messages, response_format


@traced("skill_consistency")
def score_turns(entries: list[dict], *, chat=None) -> list[ConsistencyResult]:
    """Score up to six turns in one call while retaining per-turn execution scores."""
    prepared, messages, response_format = prepare_batch_request(entries)
    if chat is None:
        from harness_rl import config

        def chat(messages):
            return config.judge_chat(
                messages, max_tokens=6144, max_retries=1, response_format=response_format
            )

    errors, attempt_log = [], []
    for attempt in range(1, retry_attempts(2, validation=True) + 1):
        raw = None
        try:
            raw = chat(messages)
            event("raw_for_validation", validation_attempt=attempt, raw=raw)
            data = extract_json(raw)
            if json_policy.flat_batches() or os.environ.get("HARNESS_R19") == "1":
                data = _group_flat_skills(data, prepared)
            data = unpack(data, "turns", list(prepared), "turn_id")
            turns = data.get("turns") if isinstance(data, dict) else None
            if not isinstance(turns, list) or len(turns) != len(prepared):
                raise ValueError("skill consistency batch turn count mismatch")
            by_id = {}
            for item in turns:
                if not isinstance(item, dict) or set(item) != {"turn_id", "skills"}:
                    raise ValueError("invalid skill consistency batch item")
                turn_id = item["turn_id"]
                if turn_id not in prepared or turn_id in by_id:
                    raise ValueError("unknown or duplicate skill consistency turn_id")
                current, refs, spoken = prepared[turn_id]
                payload = unpack({"skills": item["skills"]}, "skills", list(refs), "skill_ref")
                for selection in payload["skills"]:
                    selection["evidence_ids"] = unpack_flags(selection.get("evidence_ids"), current)
                items = validate_selection(payload, current, refs, spoken)
                by_id[turn_id] = items
            if set(by_id) != set(prepared):
                raise ValueError("skill consistency batch omitted a turn")
            attempt_log.append(
                dict(attempt=attempt, raw_response=raw, error=None, batch_size=len(entries))
            )
            return [
                ConsistencyResult(
                    sum(i["skill_consistency"] for i in by_id[turn_id]) / len(by_id[turn_id]),
                    by_id[turn_id],
                    attempt,
                    list(attempt_log),
                )
                for turn_id in prepared
            ]
        except Exception as exc:
            validation_error(exc, attempt)
            error = f"{type(exc).__name__}: {str(exc)[:180]}"
            errors.append(error)
            attempt_log.append(
                dict(attempt=attempt, raw_response=raw, error=error, batch_size=len(entries))
            )
            if attempt == 1 and raw is not None:
                messages.append(dict(role="assistant", content=raw))
            messages.append(
                dict(
                    role="user",
                    content="上次批量输出校验失败："
                    + error
                    + "。请重新输出全部turn_id的完整JSON；每个skill_ref恰好一次，只能选同轮证据ID。",
                )
            )
    raise SkillConsistencyError(
        f"skill_consistency batch failed after {len(errors)} attempts: " + "; ".join(errors),
        attempt_log=attempt_log,
    )
