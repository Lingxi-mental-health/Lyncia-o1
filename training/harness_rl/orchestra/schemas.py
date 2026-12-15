"""Canonical interchange schemas, mirrored from PsychAgent (src/sample/models.py).

These dicts flow through four surfaces and MUST stay shape-compatible:
  1. eval-time state 5-tuple (PsychAgent runner `next_state`);
  2. training course-state files (artifacts/course_states/**/s{k}.json);
  3. the shared counselor system template's render variables;
  4. production EverOS memory records (write-after / retrieve-before loop).

stdlib-only validation (the frozen agent venv has no pydantic). Validation is
permissive on extra keys inside client_state_analysis / profile bodies (the
eval side is modality-specific with extra="forbid"; training only needs the
fields the template renders).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MODALITIES = ("bt", "cbt", "het", "pdt", "pmt")

# eval session 1 intake agenda — verbatim from PsychAgent src/sample/runner.py
# DEFAULT_SESSION_FOCUS (byte-identical: the shared template renders these).
DEFAULT_SESSION_FOCUS: list[str] = [
    "建立初始关系与咨询框架：开场寒暄与关系建立，确认称呼，说明首会重点与会谈结构，澄清频率与时长，说明保密原则及其限度。",
    "收集稳定背景信息：了解基本人口学信息、成长与家庭背景、居住与通学/工作情况、兴趣与优势等，以形成初步整体印象。",
    "了解当前主要困扰与近期变化：围绕触发情境、核心困扰、主要情绪体验及显著行为/功能变化（学习、睡眠、人际等）进行探索。",
    "澄清来访动机与期待：了解促成就诊的关键事件与动机，共同梳理表层问题清单，提出并协商最优先的改变方向及短—中期目标。",
    "进行基础身心与功能评估：从情绪、睡眠、饮食、精力、学习/工作、人际功能等方面做初步评估，必要时了解身体健康状况与用药情况。",
    "识别潜在风险与可用资源：评估自/他伤风险、人际冲突与危险物品接触等，盘点家庭、同伴与校园资源，必要时共拟初步安全与支持计划。",
    "会谈总结与协作性反馈：共同回顾本次重点与收获，邀请来访者反馈体验与补充重要内容，确认联系与界限，并初步商定后续会谈安排。",
]

# annotation / eval stage strings (PsychEval session_goals.overall_stage and
# the eval summary prompt's 3-name enum) -> harness MACRO_STAGES key.
STAGE_TO_MACRO: dict[str, str] = {
    "问题概念化与目标设定": "conceptualization",
    "核心认知与行为干预": "intervention",
    "巩固与复发预防": "consolidation",
    "巩固与结束": "consolidation",
}

# eval session-1 starting stage — verbatim from PsychAgent `_init_case_state`.
INITIAL_STAGE = "问题概念化与目标设定"

# per-modality extra field inside client_state_analysis (models.py)
_CSA_EXTRA = {
    "bt": "target_behavior",
    "cbt": "cognitive_patterns",
    "het": "existentialism_topic",
    "pdt": "subconscious_manifestation",
    "pmt": "personal_agency",
}
_CSA_BASE = (
    "affective_state",
    "behavioral_patterns",
    "therapeutic_alliance",
    "unresolved_points_or_tensions",
)


class SchemaError(ValueError):
    pass


def _require(d: dict, keys: tuple[str, ...] | list[str], where: str) -> None:
    if not isinstance(d, dict):
        raise SchemaError(f"{where}: not a dict")
    missing = [k for k in keys if k not in d]
    if missing:
        raise SchemaError(f"{where}: missing keys {missing}")


def validate_summary(d: dict, modality: str | None = None) -> dict:
    """Validate one session-summary dict (an entry of history_list).

    Shape = PsychAgent SessionSummary (+ goal_assessment/client_state_analysis
    for the full per-modality variants, + `session_stage` which the eval
    runner stamps post-hoc). Returns the dict for chaining.
    """
    if not isinstance(d, dict):
        raise SchemaError("summary: not a dict")
    _require(d, ("session_summary_abstract", "homework", "next_session_plan"), "summary")
    if not isinstance(d["homework"], list):
        raise SchemaError("summary.homework: not a list")
    nsp = d["next_session_plan"]
    if not isinstance(nsp, dict):
        raise SchemaError("summary.next_session_plan: not a dict")
    _require(nsp, ("next_session_stage", "next_session_focus"), "summary.next_session_plan")
    if not isinstance(nsp["next_session_focus"], list):
        raise SchemaError("summary.next_session_plan.next_session_focus: not a list")
    csa = d.get("client_state_analysis")
    if csa is not None:
        if not isinstance(csa, dict):
            raise SchemaError("summary.client_state_analysis: not a dict")
        _require(csa, _CSA_BASE, "summary.client_state_analysis")
        if modality and _CSA_EXTRA[modality] not in csa:
            raise SchemaError(
                f"summary.client_state_analysis: missing {_CSA_EXTRA[modality]}"
                f" for modality {modality}"
            )
    ga = d.get("goal_assessment")
    if ga is not None:
        _require(
            ga,
            ("objective_recap", "completion_status", "evidence_and_analysis"),
            "summary.goal_assessment",
        )
    return d


def scrub_profile(d: dict) -> dict:
    """The two eval-side scrubs (PsychAgent runner._build_profile): the
    counselor must not keep the persona's language_features hint or user_id."""
    d = dict(d)
    d.pop("user_id", None)
    st = d.get("static_traits")
    if isinstance(st, dict):
        st = dict(st)
        st.pop("language_features", None)
        d["static_traits"] = st
    return d


def validate_profile(d: dict) -> dict:
    """Evolving client profile (obtain_client_info). Empty dict = session 1
    (persona discovery is part of the task). Modality-specific deep structure
    (core_beliefs / target_behavior / ...) is passed through unvalidated —
    the template guards every field with jinja defaults."""
    if not isinstance(d, dict):
        raise SchemaError("profile: not a dict")
    if not d:
        return d
    _require(d, ("static_traits", "main_problem", "topic", "core_demands"), "profile")
    return d


@dataclass
class CourseState:
    """The eval 5-tuple + provenance. One file per (case, session_index k)."""

    case_id: str
    modality: str
    session_index: int  # 1-based, k
    stage: str = INITIAL_STAGE
    session_focus: list[str] = field(default_factory=lambda: list(DEFAULT_SESSION_FOCUS))
    history_list: list[dict] = field(default_factory=list)  # SessionSummary dicts
    obtain_client_info: dict = field(default_factory=dict)  # {} for k=1
    homework_assigned: list[str] = field(default_factory=list)
    suggested_skills: list[dict] = field(default_factory=list)  # session-static
    provenance: str = "annotation"  # annotation | selfplay
    template_version: str = "v1"
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "CourseState":
        if self.modality not in MODALITIES:
            raise SchemaError(f"modality {self.modality!r} not in {MODALITIES}")
        if type(self.session_index) is not int or self.session_index < 1:
            raise SchemaError("session_index must be a 1-based integer")
        for name in ("history_list", "session_focus", "homework_assigned", "suggested_skills"):
            if not isinstance(getattr(self, name), list):
                raise SchemaError(f"{name}: not a list")
        if self.session_index == 1:
            if self.history_list or self.obtain_client_info or self.homework_assigned:
                raise SchemaError(
                    "session 1 must start empty (empty profile / no history / no homework)"
                )
        else:
            if len(self.history_list) != self.session_index - 1:
                raise SchemaError(
                    f"history_list has {len(self.history_list)} entries, "
                    f"expected {self.session_index - 1} for k={self.session_index}"
                )
        for i, h in enumerate(self.history_list):
            try:
                validate_summary(h, self.modality)
            except SchemaError as e:
                raise SchemaError(f"history_list[{i}]: {e}") from e
        validate_profile(self.obtain_client_info)
        if not isinstance(self.homework_assigned, list):
            raise SchemaError("homework_assigned: not a list")
        for s in self.suggested_skills:
            _require(
                s,
                ("skill_name", "skill_description", "when_to_use", "trigger"),
                "suggested_skills[]",
            )
        return self

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "modality": self.modality,
            "session_index": self.session_index,
            "stage": self.stage,
            "session_focus": self.session_focus,
            "history_list": self.history_list,
            "obtain_client_info": self.obtain_client_info,
            "homework_assigned": self.homework_assigned,
            "suggested_skills": self.suggested_skills,
            "provenance": self.provenance,
            "template_version": self.template_version,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CourseState":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d}).validate()
