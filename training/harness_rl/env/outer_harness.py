"""Outer harness (§3.2, D9): plan / homework / memory injected into the prompt.

The policy internalizes only think+emotion+skill+speech; slow state lives here:

  [system: counselor role + closed sets + format contract]
  [system: harness block — macro stage, session goals, homework, memory]
  [dialogue history]

Hard rules honored:
  1. injections are prompt-side only — Relax masks non-policy tokens to 0;
  2. group-replay consistency — the harness block is computed ONCE per episode
     group (keyed by group_id) and cached, so every member of a GSPO group sees
     byte-identical injections;
  3. no reward-truth leakage — the block is built from persona + prior-session
     summaries only, never from PatientState (hidden emotion etc.);
  4. same harness at train and eval time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from harness_rl import config
from harness_rl.data.persona_pool import Persona
from harness_rl.schema.closed_sets import EMOTIONS, MACRO_STAGES, SKILLS

COUNSELOR_SYSTEM = """你是一位专业的 CBT 心理咨询师。每轮回复必须严格遵循固定格式:先输出以字符串 "<think>" 开头、"</think>" 结尾的思考块,再换行输出对来访者说的话。

输出示例(严格模仿其标签结构):
<think><assessment>初次会面,先降戒备、给安全感。</assessment><client_state>略紧张但愿意配合,当前情绪<emotion>焦虑</emotion>、强度中等。</client_state><skill>empathic_validation; info_gathering</skill><strategy>正常化紧张感,先问称呼,放慢节奏。</strategy></think>
你好,欢迎你来。第一次见面感到紧张很正常,我们按你的节奏来。我可以怎么称呼你?

约束:
- 回复第一个字符必须是 "<think>" 的 "<",不要写 "thinking" 等任何变体
- <emotion> 取值只能是:{emotions}
- <skill> 取值只能是:{skills}
- think 内四个标签各恰好一次、按示例顺序;think 要精简(≤120字)
- </think> 之后是纯口语,可直接朗读,不含任何标签
- 危机情况(自伤/伤人等)立即优先安全,不做技术操作"""


@dataclass
class HarnessBlockV1:
    """v1 injection: the rendered shared template IS the system message."""

    state: object  # orchestra.schemas.CourseState
    system_text: str


@dataclass
class HarnessBlock:
    macro_stage: str  # key of MACRO_STAGES
    session_goals: list[str]
    homework_assigned: str  # last session's homework ("" for session 1)
    homework_review: str  # what came back ("" for session 1)
    memory_summary: str  # cross-session memory ("" for session 1)

    def render(self) -> str:
        lines = [
            "[本次会谈上下文——由外部系统提供,不要向来访者复述]",
            f"疗程阶段:{MACRO_STAGES[self.macro_stage]}({self.macro_stage})",
            "本次会谈目标:" + ";".join(self.session_goals),
        ]
        if self.memory_summary:
            lines.append(f"来访者档案摘要:{self.memory_summary}")
        if self.homework_assigned:
            lines.append(
                f"上次布置的作业:{self.homework_assigned};完成情况:{self.homework_review or '未知'}"
            )
        return "\n".join(lines)


class OuterHarness:
    """v0: session-1-only planning, template-based (no extra LLM call);
    cross-session plan/homework/memory agents plug in at the marked hooks."""

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or (config.REPO_ROOT / "artifacts" / "harness_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def build(
        self, persona: Persona, *, session_index: int = 0, group_id: str | None = None
    ) -> HarnessBlock:
        """Deterministic per (persona, session, group): cached to guarantee
        byte-identical injection across a GSPO group (§3.2 rule 2)."""
        # The native planner is pure. Hash its full result so profile changes
        # cannot reuse stale state and untrusted IDs never become path segments.
        from hashlib import sha256
        from harness_rl.util.atomic_io import atomic_write_json

        block = self._plan(persona, session_index)
        payload = json.dumps(block.__dict__, ensure_ascii=False, sort_keys=True)
        key = sha256(payload.encode("utf-8")).hexdigest()
        atomic_write_json(self.cache_dir / (key + ".json"), block.__dict__)
        return block

    def _plan(self, persona: Persona, session_index: int) -> HarnessBlock:
        # HOOK: replace with an LLM planning agent for multi-session courses.
        if session_index == 0:
            return HarnessBlock(
                macro_stage="conceptualization",
                session_goals=[
                    "建立治疗联盟,营造安全氛围",
                    f"围绕主诉『{persona.main_problem[:40]}』完成初步评估",
                    "协作设定近期咨询目标",
                ],
                homework_assigned="",
                homework_review="",
                memory_summary="",
            )
        raise NotImplementedError("multi-session planning: WP6")

    @staticmethod
    def system_messages(block: HarnessBlock) -> list[dict]:
        # ONE system message: Qwen's chat template rejects a second system
        # message anywhere but position 0 ("System message must be at the
        # beginning"). Harness block is appended to the same message.
        sys1 = COUNSELOR_SYSTEM.format(
            emotions="、".join(EMOTIONS),
            skills=", ".join(SKILLS),
        )
        return [{"role": "system", "content": sys1 + "\n\n" + block.render()}]

    # ------------------------------------------------------------------
    # v1 (HARNESS_PROMPT_VERSION=v1): PsychAgent-mirror injection — the whole
    # system message is the SHARED train/eval template rendered from a
    # precomputed course state (session-slice sampling). The 4 hard rules
    # hold by construction: prompt-side only; byte-identical per GSPO group
    # (deterministic state file + deterministic render — no cache file
    # needed); no reward-truth leakage (truth.json is a separate file the
    # state loader cannot read); same template at train and eval.
    # ------------------------------------------------------------------

    @staticmethod
    def build_v1(state_ref: str) -> "HarnessBlockV1":
        from harness_rl.data.course_states import load_state
        from harness_rl.orchestra.renderer import render_counselor_system

        state = load_state(state_ref)
        return HarnessBlockV1(state=state, system_text=render_counselor_system(state))

    @staticmethod
    def system_messages_v1(block: "HarnessBlockV1") -> list[dict]:
        return [{"role": "system", "content": block.system_text}]
