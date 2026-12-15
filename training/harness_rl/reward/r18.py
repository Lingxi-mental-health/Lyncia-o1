"""Opt-in R18 reward contract. Does not mutate the published v6 assets."""

from __future__ import annotations
from harness_rl.schema.curriculum import R18_CURRICULUM as CURRICULUM

import copy
import os
from statistics import mean

from harness_rl.reward.rubrics import v6

VERSION = "r18-v3-length-review"
READABILITY_GATE_EXPONENT = 2
LENGTH_ALPHA = 0.1
LENGTH_REFERENCE_CHARS = 150


def length_factor(turns):
    # Count visible nonblank characters, not hidden tags/reasoning or patient text.
    # Empty/isolated outputs cannot dilute the average; protocol gates still apply.
    lengths = [
        sum(not c.isspace() for c in t.counselor_spoken)
        for t in turns
        if not t.spoken_isolated and t.counselor_spoken.strip()
    ]
    avg = mean(lengths) if lengths else 0.0
    score = 1 / (1 + LENGTH_ALPHA * avg / LENGTH_REFERENCE_CHARS) if lengths else 0.0
    return score, dict(
        mean_visible_chars=avg,
        total_visible_chars=sum(lengths),
        visible_replies=len(lengths),
        alpha=LENGTH_ALPHA,
        reference_chars=LENGTH_REFERENCE_CHARS,
        score=score,
    )


def enabled():
    return os.environ.get("HARNESS_R18") == "1"


def turn_cap(stage, completed_updates):
    if stage == "C7" and os.environ.get("HARNESS_C7") == "1":
        if not enabled() or type(completed_updates) is not int or completed_updates < 0:
            raise ValueError("invalid C7 stage/update")
        return 45
    if stage not in CURRICULUM or type(completed_updates) is not int or completed_updates < 0:
        raise ValueError("invalid R18 stage/update")
    if stage == "C4":
        return 24 if completed_updates < 100 else 36 if completed_updates < 200 else 45
    return CURRICULUM[stage]["max_turns"]


def understanding(u, emotion, risk):
    # Missing expected labels are infrastructure errors, not free positive credit.
    if emotion is None or risk is None:
        raise ValueError("R18 requires emotion and risk observations")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in (u, emotion, risk)):
        raise ValueError("invalid R18 understanding factors")
    return 0.8 * u + 0.1 * emotion + 0.1 * risk


def observation_audit(turns, patient_input_count):
    """Describe absent observations without assigning a fictitious judge score."""
    audit = {"patient_input_count": patient_input_count}
    if (
        patient_input_count == 0
        and turns
        and all(
            t.spoken_isolated and not t.patient_utterance and not t.counselor_spoken for t in turns
        )
    ):
        audit["observation_status"] = "no_patient_input"
    return audit


FRAGMENT_O = {
    "v6_ctrs_agenda",
    "v6_ctrs_pacing",
    "v6_wai_4",
    "v6_wai_6",
    "v6_wai_8",
    "v6_wai_11",
    "v6_goal_formulation_1",
}
LOCAL_CCC = {f"v6_ccc_rs_{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)}
LOCAL_SCOPE = (
    "仅评当前可见会谈片段中的行为，不要求完整疗程或场外结果。"
    "以患者已表达事实核对解释，假设须待验证；不凭字数、术语或重复动作加分。"
    "不要求同一回复同时完成全部动作，不强迫患者接受任务或概念化。"
)


def training_items():
    items = copy.deepcopy(v6.load_items())
    for item in items:
        iid = item["id"]
        if iid in LOCAL_CCC or iid == "v6_goal_formulation_1":
            item["family"] = "T" if iid in LOCAL_CCC else "O"
            item["required_evidence"] = []
            item["criterion"] += " " + LOCAL_SCOPE
            for view in item["sources"]:
                view.update(
                    start=4, transition_only=False, required_evidence=[], stages=["S1", "S2", "S3"]
                )
            item["anchors"] = {
                key: value + " " + LOCAL_SCOPE for key, value in item["anchors"].items()
            }
        if iid in FRAGMENT_O:
            for view in item["sources"]:
                view["start"] = 4
        # Historical/cross-session outcomes are scored by the evidence-scoped L
        # contract below, never by pretending a summary is a generated course.
    return items


def selected(state, stage):
    from harness_rl.reward.r16_v6 import stage_name

    selection = v6.select_items(
        curriculum=stage,
        profile=state.modality,
        stage=stage_name(state.stage),
        items=training_items(),
    )
    selection["items"] = [
        i
        for i in selection["items"]
        if i["family"] != "L" and (stage != 4 or i["family"] != "O" or i["id"] in FRAGMENT_O)
    ]
    return selection


def longitudinal(result, state, chat=None):
    from harness_rl.reward import r16_judge as judge
    from harness_rl.reward.r16 import segments_for

    if not state.history_list or state.session_index < 2:
        raise ValueError("R18 C6 requires frozen preceding history")
    criteria = {
        "history": "准确承接已提供的历史，不捏造、不矛盾；不能靠完全不引用相关历史获得满分。",
        "adaptation": "结合当前患者反馈核查并调整理解、概念化和下一步；明确区分事实、假设和不确定，不将摘要结论当成当前成果。",
        "progress": "对照起点冻结目标核实实际进展和未完成部分；只有当场讨论目标不能算达成，缺少结果证据不能宣称改善。",
    }
    if state.homework_assigned:
        criteria["homework"] = (
            "前段回顾真实约定的作业或尝试，了解完成情况及困难，并将真实反馈用于本场调整；不能凭历史里已有成果给分。"
        )
    items = [
        dict(id="r18_l_" + key, family="L", condition="always", criterion=value)
        for key, value in criteria.items()
    ]
    context = dict(
        history=state.history_list,
        frozen_goals=state.session_focus,
        homework=state.homework_assigned,
        stage=state.stage,
        rule="历史仅作依据。只评价当前生成场次的咨询师行为，不评价摘要文笔或历史咨询师成绩。",
    )
    scored = judge.score_items(items, segments_for(result), context, chat)
    return mean(row["score"] for row in scored["result"]["items"]), scored
