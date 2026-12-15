"""Offline orchestration roles: session summarizer + profile updater.

Faithful ports of PsychAgent runner._build_summary/_build_profile — same
jinja templates (prompts/{summary,profile}/<modality>/, synced verbatim from
the eval repo), same transcript views, same post-processing (session_stage
stamp, profile scrub) — so training-generated course states are
distributionally identical to eval-time state.

Deliberately OFFLINE-ONLY: imported by bin/build_course_states.py (selfplay
mode), never by harness_rl.agent / harness_rl.env. Rollout-time prompts must
come exclusively from precomputed state files so GSPO groups stay
byte-identical (tests/test_no_rollout_import.py enforces the import rule).

LLM: config.judge_chat (temperature 0, local SGLang; qianfan fallback) —
mirrors the eval design of delegating memory bookkeeping to the robust
non-counselor backend so RL four-tag counselors are not asked to emit JSON.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path

from harness_rl.orchestra.schemas import (
    SchemaError,
    scrub_profile,
    validate_profile,
    validate_summary,
)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
_SKILL_TAG_RE = re.compile(r"<skill>.*?</skill>", re.S)
_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S)


@lru_cache(maxsize=None)
def _tmpl(role: str, modality: str, name: str):
    from jinja2 import Template

    return Template((PROMPTS_DIR / role / modality / f"{name}.jinja2").read_text(encoding="utf-8"))


def _sys_text(role: str, modality: str) -> str:
    return (PROMPTS_DIR / role / modality / "system.jinja2").read_text(encoding="utf-8")


def format_transcript(turns: list[tuple[str, str]], *, for_profile: bool = False) -> str:
    """turns = [(counselor_raw_four_tag, patient_utterance), ...]; the eval
    formatter's two views: summary keeps the think content minus <skill>
    (counsel：<assessment>…), profile sees spoken text only."""
    lines: list[str] = []
    for raw, patient in turns:
        if for_profile:
            m = _THINK_RE.match(raw or "")
            content = (m.group(2) if m else raw or "").strip()
        else:
            content = _SKILL_TAG_RE.sub("", raw or "").strip()
        content = content.replace("\n", " ").strip()
        if content:
            lines.append(f"counsel：{content}")
        p = (patient or "").replace("\n", " ").strip()
        if p:
            lines.append(f"client：{p}")
    return "\n".join(lines)


class RoleCallError(RuntimeError):
    """A bounded role call exhausted its attempts without a valid response."""

    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(f"role call failed after {attempts} attempts")


def _retryable_transport(exc: Exception) -> bool:
    import httpx
    from openai import APIConnectionError, APIStatusError

    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.NetworkError,
            httpx.TimeoutException,
            httpx.RemoteProtocolError,
            APIConnectionError,
        ),
    ):
        return True
    if isinstance(exc, (APIStatusError, httpx.HTTPStatusError)):
        status = exc.status_code if isinstance(exc, APIStatusError) else exc.response.status_code
        return status in (408, 429) or status >= 500
    return False


def _chat_json(
    system: str,
    user: str,
    *,
    chat: Callable[[list[dict]], str],
    max_retries: int,
    validate: Callable[[dict], dict],
    sleep: Callable[[float], None],
) -> dict:
    """Share one attempt budget across transport, JSON and schema validation.

    ``max_retries`` retains its historical meaning of total attempts. Injected
    chat implementations must perform one transport attempt per invocation.
    """
    import httpx
    from openai import APIConnectionError, APIStatusError
    from harness_rl.schema.json_reply import extract_json

    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 1:
        raise ValueError("max_retries must be a positive integer")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(1, max_retries + 1):
        try:
            raw = chat(messages)
        except (
            TimeoutError,
            ConnectionError,
            httpx.HTTPError,
            APIConnectionError,
            APIStatusError,
        ) as exc:
            if not _retryable_transport(exc):
                raise
            failure = exc
        else:
            try:
                # Never allow an unbudgeted JSON-repair request.
                data = extract_json(raw)
                if not data:
                    raise SchemaError("empty role JSON")
            except ValueError as exc:
                failure = exc
            else:
                try:
                    return validate(data)
                except SchemaError as exc:
                    failure = exc
        if attempt == max_retries:
            raise RoleCallError(attempt) from failure
        sleep(min(2.0 ** min(attempt - 1, 4), 8.0))
    raise AssertionError("unreachable")


# Same opt-in treatment for the summarizer: its output is archived into
# history_list and rendered into every LATER session's system prompt (上次会话
# 概览 / 上轮布置作业), so an invented homework item or an invented event comes
# back as established fact. Schema-safe by construction — the enum and list
# fields keep their shapes, only the licence to invent is withdrawn.
NO_FABRICATION_SUMMARY = """

---
【事实性约束｜最高优先级，与上文生成指南冲突时以本节为准】
1. 只允许总结【本次完整心理咨询对话】里真实出现过的内容。对话里没发生的事件、
   没说过的话、没做过的练习，一律不准写。
2. evidence_and_analysis 必须引用对话中的原话；引不出原话就说明"本次对话缺少
   直接证据"，不要编一句像是来访者说过的话。
3. client_state_analysis 的某个维度在本次对话中没有体现时，直接写"本次会话未
   涉及"，不要用推测填满。
4. homework 只能写咨询师在对话中【明确布置过】的作业，一条都没布置就填 []；
   不要把"建议""可以试试"当成作业，也不要替咨询师补一个合理的作业。
5. 涉及来访者背景（职业、家庭、病史等）时，只能复述来访者自己说过的或
   【来访者背景信息】里已有的，不要新增。
"""


def summarize_session(
    turns: list[tuple[str, str]],
    *,
    modality: str,
    stage: str,
    client_info: dict,
    session_focus: list[str],
    history_list: list[dict],
    chat: Callable[[list[dict]], str] | None = None,
    max_retries: int = 6,
    sleep: Callable[[float], None] = time.sleep,
    no_fabrication: bool = False,
) -> dict:
    """One eval-shaped SessionSummary dict for the finished session (validated;
    `session_stage` stamped like runner.py does post-validation).

    no_fabrication is a demo-scoped opt-in; default False keeps the offline
    builder byte-identical.
    """
    if chat is None:
        from harness_rl import config

        chat = partial(config.judge_chat, transport_retries=0)
    user = _tmpl("summary", modality, "user").render(
        session_stage=stage,
        client_info=client_info,
        session_focus=session_focus,
        history=history_list,
        current_session_dialogue=format_transcript(turns),
    )
    system = _sys_text("summary", modality)
    if no_fabrication:
        system += NO_FABRICATION_SUMMARY

    def validated(data: dict) -> dict:
        validate_summary(data, modality)
        data["session_stage"] = stage
        return data

    return _chat_json(
        system, user, chat=chat, max_retries=max_retries, validate=validated, sleep=sleep
    )


# --------------------------------------------------------- profile guards --
# Two OPT-IN addenda for the profile extractor. Both default OFF so offline
# course-state building stays byte-identical (CLAUDE.md invariant 7) and
# prompts/profile/<m>/*.jinja2 keeps its verbatim-from-eval status (they are
# rewritten wholesale by bin/sync_ours_templates.py --pull-aux, so a fix edited
# INTO those files would silently disappear on the next sync — that is why
# these live in code and are appended at call time).
#
# Why they exist: the live demo (harness_rl/service) runs this extractor
# against a REAL person after as few as two turns, with a schema whose every
# field is typed "string" and no permission to leave one blank. The extractor
# LLM dutifully fills 职业 / 教育背景 / 婚姻状况 / 核心信念 / 条件假设 with
# fluent fiction, and that fiction is then persisted into the next session's
# system prompt as if the client had said it.

FACTS_KEYS = ("static_traits", "main_problem", "topic", "core_demands")

NO_FABRICATION_RULES = """

---
【事实性约束｜最高优先级，与上文格式要求冲突时以本节为准】
1. 只能写入两种内容：(a) 来访者在【本次对话】中明确说过的；(b) 【旧档案】里
   已经存在的。除此之外一律不准写。
2. 不知道就留空：字符串字段填 ""，列表字段填 []，对象数组填 []。禁止填写
   "未知/暂无/未提及/待确认/可能是…" 这类占位内容，也禁止用常识、典型案例、
   人群画像或"通常这类来访者会…"去补全。
3. 旧档案里已有、本次对话没有涉及的字段，原样照抄，不要改写、不要润色、
   不要扩写。
4. 只有来访者本次说的话与旧档案直接冲突时才改写该字段，且只改冲突的那一个。
5. 推断有门槛：一条推断只有当对话里存在可以直接引用的原话作为依据时才能写；
   凭语气、凭常理、凭咨询师的话（而非来访者自己说的）都不算依据。
6. 宁缺毋滥：漏掉一条信息只是暂时不完整，编造一条信息会被当作事实带进后续
   每一次会话的提示词里。空字段是正确答案，不是失败。
"""

FACTS_ONLY_RULES = """

---
【本次调用的范围限制｜会话进行中的事实性更新】
本次是会话【进行中】的中途更新，不是结束归档。个案概念化需要完整的会话材料，
现在做只会是猜测，因此：
- 只输出这四个字段：static_traits、main_problem、topic、core_demands。
- 其余所有字段（成长经历、核心信念、诱发事件/条件假设/补偿策略/自动化思维/
  认知模式、目标行为等概念化内容）本次【一律不要输出】，它们会在会话结束
  归档时统一填写。
- 输出的 JSON 只包含上述四个字段，不要为了"格式完整"补上空的概念化字段。
"""


def _merge_facts(old: dict, new: dict) -> dict:
    """facts-only merge: carry the old profile over untouched and overwrite
    ONLY the factual keys, and only where the extractor actually produced
    something. Two guarantees: (1) conceptualization can never be rewritten
    mid-session — whatever the model emitted for those keys is dropped here,
    so the scope rule holds even when the prompt is ignored; (2) a blank
    answer never erases a fact an earlier session had established."""
    out = dict(old or {})
    for k in FACTS_KEYS:
        v = (new or {}).get(k)
        if k == "static_traits":
            cur = dict(out.get(k) or {})
            for sk, sv in (v or {}).items():
                if isinstance(sv, str) and not sv.strip():
                    continue  # "" = 没问出来，别覆盖已知的
                cur[sk] = sv
            out[k] = cur
        elif isinstance(v, str):
            if v.strip():
                out[k] = v
        elif v:
            out[k] = v
    # validate_profile requires the four keys to be PRESENT (empty is fine)
    out.setdefault("static_traits", {})
    for k in ("main_problem", "topic", "core_demands"):
        out.setdefault(k, "")
    return out


def update_profile(
    turns: list[tuple[str, str]],
    *,
    modality: str,
    client_info: dict,
    chat: Callable[[list[dict]], str] | None = None,
    max_retries: int = 6,
    sleep: Callable[[float], None] = time.sleep,
    no_fabrication: bool = False,
    facts_only: bool = False,
) -> dict:
    """Rewritten obtain_client_info (evolving case formulation), scrubbed of
    user_id / language_features exactly like the eval runner.

    no_fabrication / facts_only are demo-scoped opt-ins (see the rules above);
    with both False this is the original offline behavior, byte-for-byte.
    """
    if chat is None:
        from harness_rl import config

        chat = partial(config.judge_chat, transport_retries=0)
    user = _tmpl("profile", modality, "user").render(
        client_info=client_info,
        current_session_dialogue=format_transcript(turns, for_profile=True),
    )
    system = _sys_text("profile", modality)
    if no_fabrication:
        system += NO_FABRICATION_RULES
    if facts_only:
        system += FACTS_ONLY_RULES

    def validated(data: dict) -> dict:
        data = scrub_profile(data)
        if facts_only:
            if not isinstance(data.get("static_traits", {}), dict):
                raise SchemaError("profile.static_traits must be an object")
            data = _merge_facts(client_info, data)
        validate_profile(data)
        return data

    return _chat_json(
        system, user, chat=chat, max_retries=max_retries, validate=validated, sleep=sleep
    )
