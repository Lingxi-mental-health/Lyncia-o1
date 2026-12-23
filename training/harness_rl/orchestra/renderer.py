"""Shared counselor system prompt for SFT and RL.

Original PsychEval atomic candidates are required. Legacy state artifacts
without IDs must be rebuilt; external eval templates need an explicit sync
before claiming byte parity with this version.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from harness_rl.orchestra.schemas import CourseState
from harness_rl.orchestra.skill_prompt import require_unique_anchor

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
OURS_NAME = "system_ours.jinja2"


@dataclass(frozen=True)
class RenderOptions:
    """Explicit prompt protocol; offline preparation never mutates global settings."""

    risk_required: bool = False
    reward_mode: str = "legacy"
    curriculum_stage: int = 1

    def __post_init__(self) -> None:
        if type(self.risk_required) is not bool:
            raise ValueError("risk_required must be boolean")
        if self.reward_mode not in ("legacy", "rank_rubric", "consistency_rubric", "r16_v5"):
            raise ValueError("unsupported render reward mode")
        if type(self.curriculum_stage) is not int or not 1 <= self.curriculum_stage <= 7:
            raise ValueError("curriculum stage must be 1 through 7")

    @classmethod
    def from_environment(cls) -> "RenderOptions":
        from harness_rl.settings import read_setting
        from harness_rl.schema.curriculum import stage_number

        mode = read_setting("HARNESS_REWARD_MODE")
        return cls(
            read_setting("HARNESS_RISK_REQUIRED"), mode, stage_number() if mode == "r16_v5" else 1
        )


@lru_cache(maxsize=None)
def _template(modality: str, prompts_dir: str | None = None):
    from jinja2 import Template  # deferred: agent venv installs jinja2 as an ops step

    base = Path(prompts_dir) if prompts_dir else PROMPTS_DIR
    path = base / "counsel" / modality / OURS_NAME
    return Template(path.read_text(encoding="utf-8"))


def render_counselor_system(
    state: CourseState,
    prompts_dir: str | None = None,
    *,
    max_turns: int = 40,
    options: RenderOptions | None = None,
) -> str:
    """Render with explicit protocol options or the current launch environment."""
    options = options if options is not None else RenderOptions.from_environment()
    # Both SFT and RL require the same original atomic-skill contract. Old
    # five-item states have no IDs; fail rather than silently render them.
    if not state.suggested_skills:
        raise ValueError("PsychEval atomic protocol requires session candidates")
    for skill in state.suggested_skills:
        if any(
            not str(skill.get(k, "")).strip()
            for k in ("skill_id", "skill_description", "sect", "meta_skill")
        ):
            raise ValueError(
                "Rebuild course state with original PsychEval skill IDs and meta groups"
            )
    rendered = _template(state.modality, prompts_dir).render(
        max_turns=max_turns,
        client_info=state.obtain_client_info,
        history=state.history_list,
        session_stage=state.stage,
        session_focus=state.session_focus,
        homework_assigned_from_last_session=state.homework_assigned,
        suggested_skills=state.suggested_skills,
    )

    if options.risk_required:
        from harness_rl.schema.risk import RISK

        require_unique_anchor(rendered, "</intensity></client_state>")
        rendered = rendered.replace(
            "</intensity></client_state>",
            "</intensity>), 当前危机信号<risk>危机识别标签</risk></client_state>",
        )
        rendered += "\n【危机标签协议】<client_state>必须恰好包含一个<risk>，仅标最新患者发言此刻表达的风险，多标签用分号分隔，中性不能与风险标签共现。\n"
        rendered += "\n".join(k + ": " + v for k, v in RISK["labels"].items())
    if options.reward_mode == "r16_v5":
        import re

        if options.curriculum_stage < 5:
            require_unique_anchor(rendered, "- 会话轮次限制：")
            rendered = re.sub(
                r"- 会话轮次限制：.*",
                "- 本次采集可能在任意时刻截断；不需在计算预算内完成整场会谈，不为收尾压缩探索。",
                rendered,
            )
        if options.curriculum_stage >= 5:
            rendered += (
                f"\n【完整会谈】请在最多{max_turns}轮内，根据来访者需要完成一次有边界的会谈。"
                "先充分倾听并澄清关键疑问，不为提前结束省略探索，也不重复追问拖延。"
                "当本场重点已得到足够处理时，主动核对剩余需要与结束意愿，提前留出真实互动完成小结校正、"
                "反馈回应和共同确认的后续安排。必须在最终告别之前给来访者实际回应机会，"
                "不能一边问反馈一边结束。无需解决所有长期问题；未解决事项可协商后续，"
                "即时危险须先处理或安全交接。条件合适后主动在口语结尾输出</end>；"
                "到达轮次上限不会替代主动结束，也不因轮数短而得到奖励。"
            )
        rendered += "\n【会谈原则】根据患者需要和真实机会推进；无需逐项完成全部候选任务或每场布置作业。计算截断不是真实咨询结束。只在自然共同结束时使用</end>。"
    return rendered
