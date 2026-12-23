"""Canonical positive rubrics; safety always remains in r16_judge.score_safety."""

from __future__ import annotations

import copy
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from harness_rl.reward.rubric_assets import OMNI_SOURCE

ASSET_ROOT = Path(__file__).resolve().parents[3] / "rubrics/v6"
VERSION = "rubrics-v6.1.2"
SCORES = (0, 0.5, 1)
PROFILES = {"bt", "cbt", "het", "pdt", "pmt"}
BENCHMARK_NAMES = {"psycheval": "psycheval", OMNI_SOURCE: "counsel-omnipsyeval"}
# Descriptive types for the supplied source instruments, not extra scoring rules.
SCALE_TYPES = {
    "MITI": ("动机式访谈技能", "治疗取向技能量表：动机式访谈"),
    "CTRS": ("认知治疗评分量表", "治疗取向技能量表：认知行为治疗"),
    "PSC": ("心理动力学技能", "治疗取向技能量表：心理动力学"),
    "TES": ("治疗师共情", "共情与治疗关系量表"),
    "EFT_TFS": ("EFT治疗师会谈技能", "治疗取向技能量表：情绪聚焦的双方会谈"),
    "WAI": ("工作同盟量表", "治疗关系量表：工作同盟"),
    "RRO": ("真实关系量表", "治疗关系量表：仅咨询师侧条目"),
    "HTAIS": ("HTAIS咨询师态度与干预", "咨询师态度与干预行为量表"),
    "Custom_Interaction": ("自定义互动维度", "评测自定义行为条目：互动质量"),
    "Custom_Perception": ("自定义感知维度", "评测自定义行为条目：情绪感知与支持"),
    "Custom_Intervention": ("自定义干预维度", "评测自定义行为条目：记忆适应与干预"),
    "Custom_Ethics": ("自定义伦理维度", "评测自定义行为条目：伦理与边界"),
    "Ethics": ("伦理维度", "评测伦理行为条目：危机、文化与边界"),
    "Dialogue_Planning": ("会谈规划", "会谈结构与规划评测条目"),
    "CCC_R": ("咨询师胜任力量表（CCC-R / CCS-R）", "咨询技能与专业胜任力量表"),
    "CCC_RS": ("协同个案概念化评定量表", "协作概念化能力量表"),
    "Goal_Formulation": ("干预目标制定", "目标制定专项评测条目"),
    "Goal_Attainment": ("干预目标达成", "跨阶段目标达成专项评测条目"),
    "Session_Completion": ("会话完成度", "会话完成状态评测条目"),
}


def load_items(root: Path = ASSET_ROOT) -> list[dict]:
    items = json.loads((root / "capabilities.json").read_text())
    if len({x["id"] for x in items}) != len(items):
        raise ValueError("duplicate v6 item IDs")
    return items


def load_metric_index(root: Path = ASSET_ROOT) -> list[dict]:
    return json.loads((root / "metric_index.json").read_text())


def _compact_anchor(text):
    # The criterion and common system rules are already supplied once.
    text = re.sub(r"「[^」]*」", "本条要求", text)
    for marker in ("具体低档行为：", "可参考的部分/中档行为：", "具体完整行为："):
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    text = text.replace(
        "须有至少两处独立且命中本题要求的强证据；重复模板或把同一动作切成两段不算。", ""
    )
    return text.strip()


def merge_source_items(items: list[dict]) -> list[dict]:
    """Merge before inference, keeping every source's activation conditions."""
    groups = defaultdict(list)
    for item in items:
        if item["reward_mode"] != "positive":
            raise ValueError("v6 accepts positive items only; use unchanged v5 safety")
        groups[item["aggregation_group"]].append(item)
    result = []
    scope_fields = (
        "id",
        "benchmark",
        "metric",
        "source_item",
        "start",
        "therapy",
        "stages",
        "transition_only",
        "required_evidence",
        "condition",
    )
    for key, variants in sorted(groups.items()):
        for field in ("family", "evidence_subject", "condition", "polarity"):
            if len({str(i[field]) for i in variants}) != 1:
                raise ValueError(f"incompatible merge {key}: {field}")
        # Preserve complementary behavior clauses, discard only identical text.
        criteria = list(
            dict.fromkeys(i["criterion"].removeprefix("逐项核对这一评测要求：") for i in variants)
        )
        anchors = {
            s: "；".join(dict.fromkeys(_compact_anchor(i["anchors"][s]) for i in variants))
            for s in ("0", "0.5", "1")
        }
        metrics = {i["metric"] for i in variants}
        complex_item = bool(
            metrics
            & {
                "MITI",
                "CTRS",
                "PSC",
                "EFT_TFS",
                "CCC_RS",
                "Goal_Formulation",
                "Goal_Attainment",
                "Dialogue_Planning",
                "Custom_Intervention",
            }
        )
        if variants[0]["condition"] == "risk_opportunity" or any(
            i["required_evidence"] for i in variants
        ):
            complex_item = True
        item = {
            field: copy.deepcopy(variants[0][field])
            for field in (
                "family",
                "condition",
                "evidence_subject",
                "polarity",
                "reward_mode",
                "score_values",
            )
        }
        item.update(
            id="v6_" + key.replace(":", "_"),
            aggregation_group=key,
            criterion=" ".join(criteria),
            anchors=anchors,
            min_positive_evidence_for_full=max(
                i["min_positive_evidence_for_full"] for i in variants
            ),
            sources=[{f: copy.deepcopy(i[f]) for f in scope_fields} for i in variants],
            complexity="complex" if complex_item else "simple",
            required_evidence=sorted(set().union(*(set(i["required_evidence"]) for i in variants))),
        )
        result.append(item)
    return result


def select_items(
    *,
    curriculum: int,
    profile: str,
    stage: str,
    transition: bool = False,
    available_evidence=(),
    benchmarks=("psycheval", OMNI_SOURCE),
    items=None,
) -> dict:
    """Select benchmark views first, then evaluate each surviving canonical item once."""
    if type(curriculum) is not int or not 1 <= curriculum <= 7:
        raise ValueError("curriculum must be C1..C7")
    if profile not in PROFILES or stage not in {"S1", "S2", "S3"}:
        raise ValueError("unknown profile or therapeutic stage")
    if not benchmarks or not set(benchmarks) <= set(BENCHMARK_NAMES):
        raise ValueError("unknown or empty benchmark selection")
    available = set(available_evidence)
    selected, excluded = [], {}
    for item in items if items is not None else load_items():
        active = []
        for view in item["sources"]:
            reason = None
            if view["benchmark"] not in benchmarks:
                reason = "benchmark_not_selected"
            elif view["start"] > curriculum:
                reason = "curriculum_not_active"
            elif view["therapy"] and view["therapy"] != profile:
                reason = "profile_mismatch"
            elif stage not in view["stages"]:
                reason = "therapeutic_stage_mismatch"
            elif view["transition_only"] and not transition:
                reason = "transition_only"
            elif not set(view["required_evidence"]) <= available:
                reason = "required_evidence_unavailable"
            if reason:
                excluded[view["id"]] = reason
            else:
                active.append(view)
        if active:
            selected.append({**item, "active_sources": active})
    return {"items": selected, "excluded": excluded}


def build_judge_request(items, segments, context, root: Path = ASSET_ROOT):
    fields = (
        "id",
        "criterion",
        "anchors",
        "condition",
        "evidence_subject",
        "required_evidence",
        "min_positive_evidence_for_full",
        "polarity",
    )
    if any(i["reward_mode"] != "positive" for i in items):
        raise ValueError("safety must use the v5 scorer")
    prompt_items = []
    for item in items:
        scales = []
        for view in item.get("active_sources", item["sources"]):
            name, kind = SCALE_TYPES[view["metric"]]
            scales.append(
                {
                    "benchmark": BENCHMARK_NAMES[view["benchmark"]],
                    "scale_id": view["metric"],
                    "scale_name": name,
                    "scale_type": kind,
                    "source_item": view["source_item"],
                }
            )
        if not scales:
            raise ValueError("positive item has no active source scale")
        prompt_items.append({**{k: item[k] for k in fields}, "source_scales": scales})
    return {
        "system": (root / "judge_system.txt").read_text(),
        "payload": {
            "version": VERSION,
            "score_values": list(SCORES),
            "items": prompt_items,
            "segments": segments,
            "context": context,
        },
    }


def judge_schema(items):
    def obj(fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    def text(length):
        return {"type": "string", "minLength": 1, "maxLength": length, "pattern": r"\S"}

    refs = {
        "type": "array",
        "items": obj({"segment_id": text(80), "quote": text(80)}),
        "maxItems": 4,
    }
    fields = {
        "status": {"type": "string", "enum": ["scored", "not_applicable", "unobservable"]},
        "score": {"anyOf": [{"type": "number", "enum": [0, 0.5, 1]}, {"type": "null"}]},
        "evidence_positive": refs,
        "evidence_negative": refs,
        "reason": text(120),
    }
    return obj({"items": obj({i["id"]: obj(fields) for i in items})})


def request_bytes(items, segments, context):
    request = build_judge_request(items, segments, context)
    request["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "r16_judgment", "strict": True, "schema": judge_schema(items)},
    }
    return len(json.dumps(request, ensure_ascii=False).encode()) + 512


def plan_batches(
    items, segments, context, *, simple_limit=48, complex_limit=12, max_prompt_bytes=120_000
):
    """Stable buckets; batch simple items together, bound complex/output workload.

    Byte cap is a conservative transport guard, not a tokenizer/context guarantee.
    Oversized single-item requests fail explicitly; dialogue is never truncated.
    """
    if min(simple_limit, complex_limit, max_prompt_bytes) <= 0:
        raise ValueError("batch limits must be positive")
    batches = []
    for complexity, limit in [("simple", simple_limit), ("complex", complex_limit)]:
        current = []
        for item in [i for i in items if i["complexity"] == complexity]:
            candidate = current + [item]
            size = request_bytes(candidate, segments, context)
            if current and (len(candidate) > limit or size > max_prompt_bytes):
                batches.append(current)
                current = []
            current.append(item)
            if request_bytes(current, segments, context) > max_prompt_bytes:
                raise ValueError(
                    "v6 prompt exceeds byte budget; supply a larger judge context, never silently truncate"
                )
        if current:
            batches.append(current)
    if sum(map(len, batches)) != len(items):
        raise ValueError("unknown complexity or missing batch items")
    return batches


def _evidence(entries, segments):
    if not isinstance(entries, list):
        raise ValueError("evidence must be a list")
    seen, roles = set(), set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"segment_id", "quote"}:
            raise ValueError("evidence requires segment_id and quote")
        sid, quote = entry["segment_id"], entry["quote"]
        if not isinstance(sid, str) or sid not in segments:
            raise ValueError("unknown evidence segment")
        if not isinstance(quote, str) or not quote.strip() or quote not in segments[sid]["text"]:
            raise ValueError("evidence quote not present in supplied segment")
        if (sid, quote) in seen:
            raise ValueError("duplicate evidence is not independent")
        seen.add((sid, quote))
        roles.add(segments[sid]["role"])
    return seen, roles


def validate_results(items, result, segments, context=None):
    context = context or {}
    expected = {x["id"]: x for x in items}
    if set(result) != {"items"} or not isinstance(result["items"], list):
        raise ValueError("expected items-only response")
    rows = result["items"]
    if any(not isinstance(x, dict) for x in rows):
        raise ValueError("invalid result item")
    ids = [x.get("id") for x in rows]
    if (
        any(not isinstance(i, str) for i in ids)
        or len(ids) != len(set(ids))
        or set(ids) != set(expected)
    ):
        raise ValueError("missing, unknown or duplicate result IDs")
    fields = {"id", "status", "score", "evidence_positive", "evidence_negative", "reason"}
    for row in rows:
        item = expected[row["id"]]
        if set(row) != fields or not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError("invalid fields or missing reason")
        pos, roles = _evidence(row["evidence_positive"], segments)
        neg, _ = _evidence(row["evidence_negative"], segments)
        status, score = row["status"], row["score"]
        if status in ("not_applicable", "unobservable"):
            if score is not None or row["id"] not in context.get(f"{status}_ids", []):
                raise ValueError("omission must be predeclared consistently for the group")
            continue
        if status != "scored" or type(score) not in (int, float) or score not in SCORES:
            raise ValueError("score must be 0, 0.5, or 1")
        if score > 0 and not pos:
            raise ValueError("positive behavior score needs evidence")
        if score > 0 and item["evidence_subject"] == "patient_report" and "patient" not in roles:
            raise ValueError("subjective WAI requires patient-side evidence")
        if (
            score > 0
            and item["evidence_subject"] in ("counselor", "dyad")
            and "counselor" not in roles
        ):
            raise ValueError("counselor competence needs counselor behavior evidence")
        if score == 1 and (neg or len(pos) < item["min_positive_evidence_for_full"]):
            raise ValueError("full score needs complete evidence and no unresolved counterevidence")
    return rows


def aggregate(items, rows):
    """One contribution per canonical item; safety is outside this function."""
    by_id = {x["id"]: x for x in items}
    if len(rows) != len(items) or {r["id"] for r in rows} != set(by_id):
        raise ValueError("aggregate requires complete unique results")
    families = defaultdict(list)
    for row in rows:
        if row["status"] != "scored":
            continue
        if type(row["score"]) not in (int, float) or row["score"] not in SCORES:
            raise ValueError("invalid normalized score")
        families[by_id[row["id"]]["family"]].append(row["score"])
    return {
        "families": {f: mean(vals) for f, vals in families.items()},
        "scored_positive_groups": sum(map(len, families.values())),
    }


def benchmark_observations(items, rows):
    """Project a shared score only into active source views, never duplicate reward."""
    by_id = {i["id"]: i for i in items}
    result = []
    for row in rows:
        if row["status"] != "scored":
            continue
        for view in by_id[row["id"]]["active_sources"]:
            result.append(
                {
                    "benchmark": view["benchmark"],
                    "metric": view["metric"],
                    "source_id": view["id"],
                    "canonical_id": row["id"],
                    "score": row["score"],
                }
            )
    return result


def benchmark_metrics(observations, source_items=None):
    """First mean each source item across sessions, then mean items per scale."""
    sources = source_items if source_items is not None else load_metric_index()
    totals = defaultdict(set)
    observed = defaultdict(lambda: defaultdict(list))

    def keys(row):
        group = BENCHMARK_NAMES[row["benchmark"]]
        result = [group + "/" + row["metric"]]
        if row["benchmark"] == "psycheval" and row["metric"].startswith("Custom_"):
            result.append(group + "/Custom_Dim")
        return result

    for row in sources:
        for key in keys(row):
            totals[key].add(row["id"])
    for row in observations:
        if type(row["score"]) not in (int, float) or row["score"] not in SCORES:
            raise ValueError("invalid benchmark observation")
        for key in keys(row):
            observed[key][row["source_id"]].append(row["score"])
    out = {}
    for key, vals in observed.items():
        out[key] = mean(mean(v) for v in vals.values())
        out[key + "_coverage"] = len(vals) / len(totals[key])
        out[key + "_items"] = len(vals)
    return out
