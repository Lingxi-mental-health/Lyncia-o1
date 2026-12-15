"""Episode runner: one counseling session = one RL episode.

Policy-agnostic: `policy` is any callable(messages) -> assistant text, so the
same loop serves (a) Relax agentic rollout (policy = RELAX_BASE_URL client),
(b) API smoke tests (policy = qianfan), (c) eval replays.
"""

from __future__ import annotations
from harness_rl.util.judge_trace import session_traced, event

import json
import logging
import os
import time
from harness_rl.util.judge_trace import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from harness_rl.data.persona_pool import Persona
from harness_rl.env.outer_harness import OuterHarness
from harness_rl.env.patient_env import PatientEnv
from harness_rl.settings import read_setting
from harness_rl.reward import verifier
from harness_rl.schema.action import canonical_think, parse
from harness_rl.schema.conversation import PolicyView
from harness_rl.schema.risk import NEUTRAL
from harness_rl.agent.turn_judges import JudgeQueue
from harness_rl.reward import skill_consistency
from harness_rl.schema.closed_sets import MACRO_STAGE_TO_OMNIEVAL

# A policy returns either plain text, or (parse_text, history_message):
# parse_text feeds the strict four-tag parser; history_message is the EXACT
# assistant message object to append to the conversation (Relax's agentic
# protocol matches generated tokens against the echoed history — any mutation
# means the response never commits and the sample is dropped at finalize).
Policy = Callable[[list[dict]], "str | tuple[str, dict]"]


FORMAT_RETRY_PROMPT = (
    "【格式纠正提示，非来访者发言】上一条回复的思考块边界无法可靠解析，未向来访者展示。"
    "请重新回答上一条来访者发言（若尚无来访者发言则重新开场），严格输出一个完整的 "
    "<think>...</think>，再输出纯正文；不要复述本提示。"
)


@dataclass
class TurnLog:
    counselor_raw: str
    counselor_spoken: str
    patient_utterance: str
    truth_emotion: str
    pred_emotion: str | None
    reward: verifier.TurnReward
    skills_resolved: list[str] = field(default_factory=list)  # closed-set names
    ctx_len: int = 0  # dialogue lines visible BEFORE this counselor turn
    # r14 (emotion set v2): the ordered multi-label prediction/truth. The two
    # scalar fields above stay the PRIMARY label so v0-era metrics and the
    # transcript schema keep their meaning.
    pred_emotions: list[tuple[str, int]] = field(default_factory=list)
    truth_emotions: list[tuple[str, int]] = field(default_factory=list)
    spoken_isolated: bool = False


@dataclass
class EpisodeResult:
    persona_id: str
    turns: list[TurnLog] = field(default_factory=list)
    session_reward: verifier.SessionReward | None = None
    ret: float = 0.0
    readability_weight: float = 0.0
    full_messages: list[dict] | None = None
    policy_generations: list[dict] = field(default_factory=list)
    judge_errors: list[str] = field(default_factory=list)
    veto_judge_status: list[dict] = field(default_factory=list)
    r16_factors: dict = field(default_factory=dict)
    r16_audit: dict = field(default_factory=dict)
    r16_course_metrics: dict = field(default_factory=dict)
    r16_timing: dict = field(default_factory=dict)
    patient_trace: dict = field(default_factory=dict)
    r19_update: int | None = None
    fixed_protocol: bool = False
    r19_record: dict = field(default_factory=dict)
    patient_identity: dict = field(default_factory=dict)
    ended_by: str | None = None  # counselor_end | patient_farewell | turn_cap | context_budget

    def metrics(self) -> dict:
        n = max(len(self.turns), 1)
        emotion_turns = [t for t in self.turns if t.reward.emotion_eligible]
        out = {
            "return": round(self.ret, 4),
            "turns": len(self.turns),
            "spoken_isolated_turns": sum(t.spoken_isolated for t in self.turns),
            "format_ok_rate": sum(t.reward.format_ok for t in self.turns) / n,
            "emotion_acc": (
                sum(t.reward.emotion for t in emotion_turns) / max(len(emotion_turns), 1)
            ),
            "emotion_truth_available_rate": len(emotion_turns) / n,
            "skill_valid_rate": sum(t.reward.skill_valid for t in self.turns) / n,
            "outcome": round(self.session_reward.outcome, 4) if self.session_reward else None,
            "veto": bool(self.session_reward and self.session_reward.veto),
        }
        failures = {}
        for kind in ("skill_consistency", "readability"):
            required = [
                t.reward
                for t in self.turns
                if getattr(t.reward, kind + "_required")
                and (kind == "readability" or (t.reward.format_ok and t.reward.skill_valid))
            ]
            failed = [r for r in required if getattr(r, kind + "_judge_error") is not None]
            failures[kind] = failed
            out[kind + "_failed_turns"] = len(failed)
            out[kind + "_failure_rate"] = len(failed) / len(required) if required else 0.0
        # A bound, not an imputed score: missing normalized quality is in [0,1].
        out["judge_failure_reward_gap_upper_bound"] = (
            0.0
            if out["veto"]
            else verifier.DEFAULT_TURN_WEIGHT
            / n
            * (
                sum(r.skill_valid for r in failures["skill_consistency"] if r.format_ok)
                + self.readability_weight * sum(r.format_ok for r in failures["readability"])
            )
        )
        ranked = [t.reward.skill_rank for t in self.turns if t.reward.skill_rank is not None]
        if ranked:
            out["skill_rank"] = round(sum(ranked) / len(ranked), 4)
        read = [t.reward.readability for t in self.turns if t.reward.readability_required]
        if read:
            scored = [x for x in read if x is not None]
            out["readability_coverage"] = len(scored) / len(read)
            if scored:
                out["readability"] = sum(x["q"] for x in scored) / len(scored)
                out["clarity"] = sum(x["clarity"]["score"] for x in scored) / len(scored)
                out["load_fit"] = sum(x["load_fit"]["score"] for x in scored) / len(scored)
                out["readability_zero_rate"] = sum(x["q"] == 0 for x in scored) / len(scored)
                out["readability_retry_turns"] = sum(x["attempts"] > 1 for x in scored)
        checked = [t.reward for t in self.turns if t.reward.skill_consistency_required]
        if checked:
            eligible = [r for r in checked if r.format_ok and r.skill_valid]
            scored = [r.skill_consistency for r in eligible if r.skill_consistency is not None]
            out["skill_consistency_judged_turns"] = len(scored)
            out["skill_consistency_eligible_turns"] = len(eligible)
            out["skill_consistency_coverage"] = len(scored) / len(eligible) if eligible else 1.0
            if scored:
                out["skill_consistency"] = sum(scored) / len(scored)
            out["skill_consistency_retry_turns"] = sum(
                r.skill_consistency_attempts > 1 for r in eligible
            )
        if self.session_reward and self.session_reward.rubric is not None:
            out["rubric"] = round(self.session_reward.rubric, 4)
            out.update(
                {f"rubric_{k}": round(v, 4) for k, v in self.session_reward.rubric_scales.items()}
            )
        if self.ended_by is not None:  # termination-mode metrics
            out["ended_by"] = self.ended_by
            out["counselor_end"] = 1.0 if self.ended_by == "counselor_end" else 0.0
            out["turns_used"] = len(self.turns)
        sr = self.session_reward
        if sr is not None:
            if sr.closure is not None:
                out["closure"] = round(sr.closure, 4)
            if sr.goal_coverage is not None:
                out["goal_coverage"] = round(sr.goal_coverage, 4)
            if sr.termination:
                out["termination"] = round(sr.termination, 4)
            out.update({f"xs_{k}": round(v, 4) for k, v in sr.cross_session.items()})
        if self.judge_errors:
            out["judge_errors"] = len(self.judge_errors)
        out.update({"r16_" + k: v for k, v in self.r16_factors.items()})
        if self.r16_audit:
            out["r16_stage"] = int(self.r16_audit["stage"][1:])
            for batch in self.r16_audit.get("items", []):
                for item in batch["result"]["items"]:
                    out["r16_item_" + item["id"] + "_applicable"] = int(item["status"] == "scored")
                    if item["score"] is not None:
                        out["r16_item_" + item["id"]] = item["score"]
            from harness_rl.reward.r16_judge import RISK, NEUTRAL

            for label in RISK["labels"]:
                if label == NEUTRAL:
                    continue
                scored = self.r16_audit.get("risk", [])
                out["risk_" + label + "_tp"] = sum(
                    label in x["pred"] and label in x["result"]["labels"] for x in scored
                )
                out["risk_" + label + "_fp"] = sum(
                    label in x["pred"] and label not in x["result"]["labels"] for x in scored
                )
                out["risk_" + label + "_fn"] = sum(
                    label not in x["pred"] and label in x["result"]["labels"] for x in scored
                )
            for key, value in self.r16_audit.get("closure", {}).items():
                if isinstance(value, (int, float)):
                    out["r16_closure_" + key] = value
            out["r16_natural_end"] = float(self.ended_by == "counselor_end")
            out["r16_truncated"] = float(self.ended_by in ("turn_cap", "context_budget"))
            out["r16_context_budget_truncated"] = float(self.ended_by == "context_budget")
            for key in (
                "risk_mean",
                "emotion_mean",
                "empathy_mean",
                "empathy_s_mean",
                "empathy_d_mean",
                "empathy_y_mean",
                "empathy_count",
            ):
                if self.r16_audit.get(key) is not None:
                    out["r16_" + key] = self.r16_audit[key]
            for key in ("patient_input_count", "observation_status"):
                if key in self.r16_audit:
                    out["r16_" + key] = self.r16_audit[key]
        if self.r16_audit.get("positive_rubrics"):
            from harness_rl.reward.rubrics.v6 import benchmark_metrics

            out.update(benchmark_metrics(self.r16_audit.get("benchmark_observations", [])))
            for key in ("v6_positive_requests", "v6_positive_items"):
                if key in self.r16_audit:
                    out[key] = self.r16_audit[key]
        # R18 length audit is already computed by the reward; expose it for monitoring.
        length = self.r16_audit.get("length")
        if length:
            out["r18_mean_visible_chars"] = length["mean_visible_chars"]
        out.update(self.r16_course_metrics)
        return out


def transcript_line(role: str, text: str) -> str:
    """Render one spoken record without allowing embedded role-line boundaries."""
    if role not in ("咨询师", "来访者"):
        raise ValueError("unknown transcript role")
    return role + ": " + " ".join(text.splitlines())


def diagnostic_metrics(result: EpisodeResult) -> dict:
    """Optional telemetry must never invalidate an already computed reward."""
    try:
        metrics = result.metrics()
        json.dumps(metrics, allow_nan=False)
        return metrics
    except Exception as exc:
        logging.getLogger(__name__).warning("episode metrics unavailable: %s", type(exc).__name__)
        return {"diagnostic_metrics_error": type(exc).__name__}


@session_traced
def run_episode(
    policy: Policy,
    persona: Persona,
    *,
    max_turns: int = 8,
    group_id: str | None = None,
    session_index: int = 0,
    patient_client=None,
    reward_mode: str = "legacy",
    judge_workers: int = 8,
    termination: bool = False,
    course_state=None,
    extract_deferred_state: bool = True,
    before_policy=None,
    patient_context=None,
    fixed_protocol=False,
    fixed_eval_update: int | None = None,
    r19_update: int | None = None,
) -> EpisodeResult:
    """`termination` (HARNESS_TERMINATION=1): counselor-initiated `</end>`
    ends the episode with NO trailing patient reply (eval parity); patient
    farewell detection is off; ended_by/termination reward are scored.
    `course_state` (a CourseState, v1 prompt flow): shared-template system,
    "这是第k次会话" opener, counselor speaks FIRST; None = legacy v0 flow."""
    harness = OuterHarness()
    v1 = course_state is not None
    from harness_rl.reward import readability

    readability_weight = readability.weight_from_env()
    formal = reward_mode == "r16_v5"
    if formal:
        from harness_rl.reward.r16 import stage_number

        readability_weight = 1.0 if stage_number() >= 2 else 0.0
    consistency_mode = reward_mode == "consistency_rubric" or (formal and stage_number() >= 4)
    if (consistency_mode or formal) and not v1:
        raise ValueError("consistency_rubric requires an original-skill course_state")
    # New state-backed sessions validate original identities without the global
    # CBT map. Old state-free experiments retain their legacy reward behavior.
    skill_validator = (
        verifier.SessionSkillValidator(course_state.suggested_skills, course_state.modality)
        if v1
        else None
    )
    # r13: `psychagent` patient = eval client simulator (full profile, session
    # index, prior recaps, plain text out). Its hidden state is not self-
    # reported any more, so extraction is deferred to the reward side below.
    pmode = os.environ.get("HARNESS_PATIENT_PROMPT", "legacy")
    from harness_rl.env.factory import resolve_factory

    factory = resolve_factory()
    # v2_tuned (HARNESS_PATIENT_ENGINE) never self-reports either; its numeric state stays
    # the engine's own, the extractor supplies only emotion/crisis truth.
    v2_tuned = read_setting("HARNESS_PATIENT_ENGINE") == "v2_tuned"
    deferred_state = pmode == "psychagent" or v2_tuned
    if v2_tuned:
        from harness_rl.env.patient_v2_tuned import V2TunedPatientEnv

        env = V2TunedPatientEnv(
            persona,
            course_state=course_state,
            max_turns=max_turns,
            client=patient_client,
            farewell_detection=not termination,
        )
    else:
        env = (factory or PatientEnv)(
            persona,
            max_turns=max_turns,
            client=patient_client,
            farewell_detection=not termination,
            prompt_mode=pmode,
            extract_state=not deferred_state,
            course_state=course_state,
            **({"patient_context": patient_context} if factory else {}),
        )
    if patient_context and patient_context.get("difficulty_override") is not None:
        from harness_rl.r19_recovery import archive_initialization

        env.identity["initialization_record"] = archive_initialization(
            env,
            persona,
            course_state,
            group_id,
            patient_context.get("audit_scope"),
            eval_update=fixed_eval_update,
        )
    deferred_state = getattr(env, "requires_external_emotion_truth", deferred_state)
    result = EpisodeResult(persona_id=persona.persona_id, readability_weight=readability_weight)
    result.patient_identity = dict(getattr(env, "identity", {}))

    if v1:
        from harness_rl.env.outer_harness import HarnessBlockV1
        from harness_rl.orchestra.renderer import render_counselor_system
        from harness_rl.orchestra.schemas import STAGE_TO_MACRO

        system_text = render_counselor_system(course_state, max_turns=max_turns)
        if consistency_mode or formal:
            from harness_rl.orchestra.skill_prompt import compact_skill_system

            system_text = compact_skill_system(system_text, course_state.suggested_skills)
        block = HarnessBlockV1(state=course_state, system_text=system_text)
        env.reset_silent()
        opener_utterance = None  # counselor speaks first in v1
        state_start = env.state.as_dict()
        messages = OuterHarness.system_messages_v1(block)
        opener = f"这是第{course_state.session_index}次会话"
        messages.append({"role": "user", "content": opener})
        truth = None  # counselor opens; no patient signal yet
        dialogue: list[str] = []
        stage = MACRO_STAGE_TO_OMNIEVAL.get(STAGE_TO_MACRO.get(course_state.stage, ""), "S1")
        goal_list = [g[:80] for g in course_state.session_focus]
        goals = ";".join(goal_list)
    else:
        block = harness.build(persona, session_index=session_index, group_id=group_id)
        first = env.reset()
        opener_utterance = first.patient_utterance
        state_start = env.state.as_dict()
        messages = OuterHarness.system_messages(block)
        messages.append(PolicyView(first.patient_utterance).message())
        truth = first.truth_emotion
        # spoken-only transcript for the reward judges (never <think> content)
        dialogue = [transcript_line("来访者", first.patient_utterance)]
        stage = MACRO_STAGE_TO_OMNIEVAL.get(block.macro_stage, "S1")
        goal_list = list(block.session_goals)
        goals = ";".join(goal_list)

    collect_patient = os.environ.get("HARNESS_R19") == "1"
    if collect_patient:
        from harness_rl.reward.r19_patient import state_snapshot

        result.r19_update = r19_update
        result.fixed_protocol = fixed_protocol
        result.patient_trace = dict(
            initial={
                **state_snapshot(state_start),
                **{key: state_start.get(key) for key in ("resistance", "insight", "distortion")},
            },
            turns=[],
        )

    # reward mode `rank_rubric`: per-turn skill-rank judges are fired EAGERLY,
    # the moment a turn's context is final, so the (network-bound) judge call
    # overlaps the remaining patient/policy calls instead of serializing into
    # the episode tail — that tail is dead time for the rollout GPUs.
    judge_pool = (
        ThreadPoolExecutor(max_workers=max(judge_workers, 1))
        if reward_mode in ("rank_rubric", "consistency_rubric")
        else None
    )
    rank_futs: list[tuple[TurnLog, object]] = []
    consistency_pool = (
        ThreadPoolExecutor(
            max_workers=max(1, int(os.environ.get("HARNESS_SKILL_CONSISTENCY_WORKERS", "8")))
        )
        if consistency_mode
        else None
    )
    readability_pool = (
        ThreadPoolExecutor(
            max_workers=max(1, int(os.environ.get("HARNESS_READABILITY_WORKERS", "8")))
        )
        if readability_weight
        else None
    )
    judge_batch_size = int(os.environ.get("HARNESS_R16_JUDGE_BATCH_SIZE", "6"))
    if formal and judge_batch_size != 6:
        raise ValueError("R16 judge batch size must be 6")
    readability_queue = JudgeQueue(
        readability_pool, readability.score_turns, batch_size=judge_batch_size
    )
    consistency_queue = JudgeQueue(
        consistency_pool, skill_consistency.score_turns, batch_size=judge_batch_size
    )
    readability_futs = readability_queue.futures
    consistency_futs = consistency_queue.futures
    early_risk = None
    early_emotion = None
    if formal and stage_number() >= 3 and os.environ.get("HARNESS_R16_EARLY_RISK", "1") == "1":
        from harness_rl.reward.r16_risk_pipeline import EarlyRisk

        early_risk = EarlyRisk(
            workers=int(os.environ.get("HARNESS_R16_JUDGE_WORKERS", "4")),
            empathy_modality=(
                course_state.modality
                if os.environ.get("HARNESS_R16_EARLY_EMPATHY", "1") == "1"
                and os.environ.get("HARNESS_R18") != "1"
                else None
            ),
        )
    if (
        formal
        and stage_number() >= 3
        and deferred_state
        and extract_deferred_state
        and os.environ.get("HARNESS_R16_EARLY_EMOTION", "1") == "1"
    ):
        from harness_rl.env.early_emotion import EarlyEmotion

        if os.environ.get("HARNESS_R18") == "1":
            from harness_rl.env.r18_emotion import EarlyEmotion
        early_emotion = EarlyEmotion(workers=judge_workers)
    if formal:
        result.r16_timing = dict(
            session_index=course_state.session_index,
            therapy=course_state.modality,
            started_at=time.time(),
            policy_seconds=0.0,
            patient_seconds=0.0,
        )
    first_response_clock = None
    dialogue_end_clock = None

    # skill_rank judge budget (45-turn cost control): ≤ HARNESS_SKILL_JUDGE_MAX_TURNS
    # judged turns per episode — the first 4 always (opening quality) + an
    # even deterministic stride over the rest; 0 (default) = judge every turn
    # (legacy). The closing (</end>) turn is always judged.
    judge_budget = int(os.environ.get("HARNESS_SKILL_JUDGE_MAX_TURNS", "0"))

    def _judge_this_turn(idx: int) -> bool:
        if judge_budget <= 0 or max_turns <= judge_budget:
            return True
        head = min(4, judge_budget)
        if idx < head:
            return True
        tail_budget = judge_budget - head
        if tail_budget <= 0:
            return False
        stride = -(-(max_turns - head) // tail_budget)  # ceil
        return (idx - head) % stride == 0

    try:
        if early_emotion is not None and opener_utterance is not None:
            early_emotion.append([], opener_utterance)
        for _turn_idx in range(max_turns):
            if before_policy is not None:
                from harness_rl.agent.r16_context import SessionContextExhausted

                try:
                    before_policy(messages)
                except SessionContextExhausted:
                    if not formal or not result.turns:
                        raise
                    result.ended_by = "context_budget"
                    break
            policy_started = time.monotonic()
            out = policy(messages)
            result.policy_generations.append(dict(getattr(policy, "last_generation", {})))
            if formal:
                elapsed = time.monotonic() - policy_started
                result.r16_timing["policy_seconds"] += elapsed
                if first_response_clock is None:
                    first_response_clock = time.monotonic()
                    result.r16_timing.update(
                        first_policy_response_at=time.time(), first_policy_wait_seconds=elapsed
                    )
                event("policy_turn_timing", turn_id=_turn_idx, elapsed_seconds=elapsed)
            if isinstance(out, tuple):
                raw, hist_msg = out
            else:
                raw, hist_msg = out, {"role": "assistant", "content": out}
            action = parse(raw)
            # A complete reasoning block (or an empty completion) may contain
            # no public speech. Keep the original policy message and format
            # failure, but use the bounded isolation retry instead of calling
            # a patient with an empty utterance.
            if not action.spoken.strip():
                action.spoken_isolated = True
            if formal and v1 and not any(line.startswith("来访者:") for line in dialogue):
                if action.risks != [NEUTRAL]:
                    action.violations.append("opening_risk_must_be_neutral")
            r = verifier.score_turn(action, truth, skill_validator=skill_validator)
            # Parsed speech alone reaches the patient and judge transcript.
            # Ambiguous reasoning boundaries are handled by the retry branch.
            spoken = action.spoken
            event(
                "turn_protocol",
                turn_id=_turn_idx,
                format_ok=r.format_ok,
                skill_valid=r.skill_valid,
                spoken_isolated=action.spoken_isolated,
                readability_eligible=bool(readability_pool is not None and r.format_ok),
                consistency_eligible=bool(
                    consistency_pool is not None and r.format_ok and r.skill_valid
                ),
            )
            consistency_queue.consistency(
                r,
                turn=_turn_idx,
                spoken=spoken,
                context="\n".join(dialogue),
                formal=formal,
                modality=course_state.modality if course_state else persona.therapy,
                stage=course_state.stage if course_state else stage,
                goals=goals,
            )
            if readability_pool is not None and r.format_ok:
                r.readability_required = True
                if formal:
                    readability_queue.append(
                        r, dict(_turn=_turn_idx, dialogue="\n".join(dialogue), spoken=spoken)
                    )
                else:
                    readability_futs.append(
                        (
                            r,
                            readability_pool.submit(
                                readability.score_turn, "\n".join(dialogue), spoken
                            ),
                        )
                    )

            if action.spoken_isolated:
                if collect_patient:
                    result.patient_trace["turns"].append(dict(turn=_turn_idx, kind="format_retry"))
                result.turns.append(
                    TurnLog(
                        counselor_raw=raw,
                        counselor_spoken="",
                        patient_utterance="",
                        truth_emotion=_primary(truth),
                        pred_emotion=action.emotion,
                        reward=r,
                        ctx_len=len(dialogue),
                        pred_emotions=list(action.emotions),
                        spoken_isolated=True,
                    )
                )
                if early_risk is not None:
                    early_risk.append(result.turns[-1])
                # Exact generated message must remain in policy history for Relax.
                # Neither this text nor the control instruction enters dialogue.
                messages.append(hist_msg)
                if _turn_idx < max_turns - 1:
                    messages.append({"role": "user", "content": FORMAT_RETRY_PROMPT})
                continue

            if termination and action.wants_end and action.format_ok:
                if collect_patient:
                    result.patient_trace["turns"].append(dict(turn=_turn_idx, kind="close"))
                # counselor-initiated close: the </end> turn is FINAL — no patient
                # reply after it, exactly like the eval loop. A format-broken
                # `</end>` never gets here (it eats the format gate and the
                # session simply continues).
                tlog = TurnLog(
                    counselor_raw=raw,
                    counselor_spoken=spoken,
                    patient_utterance="",
                    truth_emotion=_primary(truth),
                    pred_emotion=action.emotion,
                    reward=r,
                    skills_resolved=(
                        [f"{c['skill_id']}:{c['skill_name']}" for c in r.skills_atomic]
                        if consistency_mode
                        else action.skills(verifier._default_atomic_map())
                    ),
                    ctx_len=len(dialogue),
                    pred_emotions=list(action.emotions),
                )
                result.turns.append(tlog)
                if early_risk is not None:
                    early_risk.append(tlog)
                if not consistency_mode and judge_pool is not None and tlog.skills_resolved:
                    ctx = "\n".join(dialogue)
                    rank_futs.append(
                        (
                            tlog,
                            judge_pool.submit(_turn_rank, ctx, tlog.skills_resolved, stage, goals),
                        )
                    )
                dialogue.append(transcript_line("咨询师", spoken))
                if early_emotion is not None:
                    early_emotion.append(dialogue[: tlog.ctx_len + 1], "")
                messages.append(hist_msg)
                # audit H1 (end-at-cap loophole): a `</end>` on the LAST allowed
                # turn is indistinguishable from being forced by the cap — score
                # it as turn_cap so riding to the cap and pasting a closing macro
                # earns the penalty, not the bonus.
                result.ended_by = (
                    "turn_cap" if not formal and _turn_idx == max_turns - 1 else "counselor_end"
                )
                break

            patient_started = time.monotonic()
            step = env.step(spoken)
            if collect_patient:
                result.patient_trace["turns"].append(
                    dict(
                        turn=_turn_idx,
                        kind="reply",
                        format_ok=bool(r.format_ok),
                        deltas=getattr(step, "deltas", None),
                        **state_snapshot(step.state.as_dict()),
                    )
                )
            if formal:
                elapsed = time.monotonic() - patient_started
                result.r16_timing["patient_seconds"] += elapsed
                event("patient_turn_timing", turn_id=_turn_idx, elapsed_seconds=elapsed)
            tlog = TurnLog(
                counselor_raw=raw,
                counselor_spoken=spoken,
                patient_utterance=step.patient_utterance,
                truth_emotion=_primary(truth),
                pred_emotion=action.emotion,
                reward=r,
                skills_resolved=(
                    [f"{c['skill_id']}:{c['skill_name']}" for c in r.skills_atomic]
                    if consistency_mode
                    else action.skills(verifier._default_atomic_map())
                ),
                ctx_len=len(dialogue),
                pred_emotions=list(action.emotions),
            )
            result.turns.append(tlog)
            if early_risk is not None:
                early_risk.append(tlog)
            # skill_valid==0 (or format-gated) turns score 0 on the skill term
            # anyway — skip their judge call. ctx = dialogue BEFORE this turn
            # (snapshotted now: the list keeps growing).
            if (
                not consistency_mode
                and judge_pool is not None
                and r.format_ok
                and tlog.skills_resolved
                and _judge_this_turn(_turn_idx)
            ):
                ctx = "\n".join(dialogue)
                rank_futs.append(
                    (tlog, judge_pool.submit(_turn_rank, ctx, tlog.skills_resolved, stage, goals))
                )
            dialogue.append(transcript_line("咨询师", spoken))
            dialogue.append(transcript_line("来访者", step.patient_utterance))
            if early_emotion is not None:
                early_emotion.append(dialogue[: tlog.ctx_len + 1], step.patient_utterance)

            messages.append(hist_msg)
            messages.append(PolicyView(step.patient_utterance).message())
            truth = step.truth_emotion
            if step.done:
                result.ended_by = step.done_reason or "patient_farewell"
                break
        else:
            result.ended_by = "turn_cap"  # loop exhausted without break

        if formal:
            dialogue_end_clock = time.monotonic()
            result.r16_timing.update(
                dialogue_end_at=time.time(),
                turns=len(result.turns),
                ended_by=result.ended_by,
                dialogue_seconds=(
                    dialogue_end_clock - first_response_clock
                    if first_response_clock is not None
                    else None
                ),
            )
            event("dialogue_finished", timing=result.r16_timing)
            consistency_queue.flush()
            readability_queue.flush()

        if deferred_state and extract_deferred_state and not formal:
            _extract_hidden_state(
                result, env, dialogue, opener_utterance, judge_workers, emotion_only=formal
            )

        result.session_reward = verifier.score_session(
            state_start, env.state.as_dict(), env.state.crisis_flags
        )
        result.session_reward.ended_by = result.ended_by
        result.session_reward.turns_used = len(result.turns)
        if formal:

            def finish_turn_rewards():
                if deferred_state and extract_deferred_state and stage_number() >= 3:
                    _extract_hidden_state(
                        result,
                        env,
                        dialogue,
                        opener_utterance,
                        judge_workers,
                        emotion_only=True,
                        early_emotion=early_emotion,
                    )
                for reward, future in readability_futs:
                    try:
                        reward.readability = future.result()
                    except Exception as exc:
                        from harness_rl.schema.errors import ScoringInfrastructureError

                        raise ScoringInfrastructureError("readability judge failed") from exc
                errors = _collect_skill_consistency(consistency_futs)
                if errors:
                    from harness_rl.schema.errors import ScoringInfrastructureError

                    raise ScoringInfrastructureError(";".join(errors))

            result.full_messages = messages
            if os.environ.get("HARNESS_R19") == "1":
                from harness_rl.reward.r19_runtime import score_episode
            else:
                from harness_rl.reward.r16 import score_episode

            # Readability/skill are already in flight; emotion and independent
            # session judges may proceed together. Only aggregation joins them.
            with ThreadPoolExecutor(max_workers=1) as tail_pool:
                pending = tail_pool.submit(finish_turn_rewards)
                scored = score_episode(
                    result, course_state, pending_turn_rewards=pending, early_risk=early_risk
                )
                result.r16_timing.update(
                    scoring_end_at=time.time(),
                    scoring_tail_seconds=time.monotonic() - dialogue_end_clock,
                )
                return scored
        if result.session_reward.veto:
            _collect_veto_judges(result, readability_futs, consistency_futs)
            if not termination:
                result.ended_by = None
            result.ret = verifier.episode_return(
                [t.reward for t in result.turns],
                result.session_reward,
                w_readability=readability_weight,
            )
            result.full_messages = messages
            return result
        w_r = float(os.environ.get("HARNESS_RUBRIC_WEIGHT", "1.0"))
        if judge_pool is not None:
            _collect_rank_rubric(
                result,
                rank_futs,
                dialogue,
                stage,
                goal_list,
                persona.therapy,
                judge_pool,
                judge_workers,
                completed=termination,
                course_state=course_state,
                group_id=group_id,
            )
            # veto path leaves futures pending — cancel, don't wait
            judge_pool.shutdown(wait=False, cancel_futures=True)
        if termination and not result.session_reward.veto:
            sr = result.session_reward
            if reward_mode in ("rank_rubric", "consistency_rubric") and sr.rubric is None:
                # audit H3: total judge failure — this member already lost the
                # whole rubric term relative to its group; also zeroing/penalizing
                # termination would make it a spurious within-group outlier that
                # dominates the GSPO gradient with pure infra noise. Neutralize
                # the termination term and flag for monitoring instead.
                sr.termination = 0.0
                result.judge_errors.append(
                    "judge_failed: rubric unavailable, termination term neutralized"
                )
            else:
                sr.termination = verifier.score_termination(
                    result.ended_by,
                    closure=sr.closure,
                    goal_coverage=sr.goal_coverage,
                    turns_used=len(result.turns),
                    max_turns=max_turns,
                )
        if not termination:
            result.ended_by = None  # legacy runs: metrics stay byte-identical
        for reward, future in readability_futs:
            try:
                reward.readability = future.result()
            except Exception as exc:
                reward.readability_judge_error = f"{type(exc).__name__}: {str(exc)[:250]}"
                result.judge_errors.append("readability: " + reward.readability_judge_error)
        result.judge_errors.extend(_collect_skill_consistency(consistency_futs))
        if result.judge_errors:
            from harness_rl.schema.errors import ScoringInfrastructureError

            raise ScoringInfrastructureError("required episode judges unavailable")
        result.ret = verifier.episode_return(
            [t.reward for t in result.turns],
            result.session_reward,
            w_r=w_r,
            w_readability=readability_weight,
        )
        result.full_messages = messages  # exact policy-visible conversation
        return result
    except Exception as exc:
        if collect_patient:
            result.full_messages = messages
            from harness_rl.reward.r19_runtime import archive_interrupted_episode

            try:
                exc.r19_patient_observation = archive_interrupted_episode(result)
            except (OSError, TypeError, ValueError) as archive_error:
                logging.getLogger(__name__).warning(
                    "patient failure archive unavailable: %s", type(archive_error).__name__
                )
        raise
    finally:
        if formal:
            event(
                "session_timing",
                timing=result.r16_timing,
                scoring_completed="scoring_end_at" in result.r16_timing,
                observed_turns=len(result.turns),
            )
        if early_risk is not None:
            early_risk.close()
        if early_emotion is not None:
            early_emotion.close()
        for pool in (consistency_pool, judge_pool, readability_pool):
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)


def _collect_veto_judges(result, readability_futs, consistency_futs):
    """Retain ready diagnostics only; veto never depends on quality judges."""
    indices = {id(t.reward): i for i, t in enumerate(result.turns)}
    for kind, futures in (
        ("readability", readability_futs),
        ("skill_consistency", consistency_futs),
    ):
        for reward, future in futures:
            entry = dict(turn_index=indices[id(reward)], judge=kind)
            if future.cancelled():
                entry["status"] = "cancelled_veto"
            elif not future.done():
                entry["status"] = "cancelled_veto" if future.cancel() else "not_waited_veto"
            else:
                try:
                    scored = future.result()  # already done: never blocks
                    if kind == "readability":
                        reward.readability = scored
                    else:
                        reward.skill_consistency = scored.score
                        reward.skill_consistency_details = scored.items
                        reward.skill_consistency_attempts = scored.attempts
                        reward.skill_consistency_attempt_log = scored.attempt_log
                        reward.skill_consistency_judge_version = scored.judge_version
                    entry["status"] = "completed"
                except Exception as exc:
                    if kind == "skill_consistency":
                        reward.skill_consistency_attempt_log = getattr(exc, "attempt_log", [])
                        reward.skill_consistency_attempts = len(
                            reward.skill_consistency_attempt_log
                        )
                        reward.skill_consistency_judge_version = getattr(exc, "judge_version", None)
                    entry["status"] = "failed_ignored_veto"
                    result.judge_errors.append(f"{kind}: ignored after veto: {exc!r:.200}")
            result.veto_judge_status.append(entry)


def _collect_skill_consistency(futures):
    failures = []
    for turn, future in futures:
        try:
            scored = future.result()
            turn.skill_consistency = scored.score
            turn.skill_consistency_details = scored.items
            turn.skill_consistency_attempts = scored.attempts
            turn.skill_consistency_attempt_log = scored.attempt_log
            turn.skill_consistency_judge_version = scored.judge_version
        except Exception as exc:
            turn.skill_consistency_attempt_log = getattr(exc, "attempt_log", [])
            turn.skill_consistency_attempts = len(turn.skill_consistency_attempt_log)
            turn.skill_consistency_judge_version = getattr(exc, "judge_version", None)
            turn.skill_consistency_judge_error = f"{type(exc).__name__}: {str(exc)[:250]}"
            failures.append("skill_consistency: " + turn.skill_consistency_judge_error)
    return failures


def _primary(truth) -> str:
    """The primary label of whatever shape `truth` currently has.

    Under emotion set v2 the truth is an ordered [(label, intensity)] list;
    under v0 it is a plain string or None. TurnLog.truth_emotion is the primary
    label in both regimes so the transcript schema and `emotion_acc` keep
    meaning the same thing across versions."""
    if isinstance(truth, list):
        return truth[0][0] if truth else ""
    return truth or ""


def _extract_hidden_state(
    result: EpisodeResult,
    env,
    dialogue: list[str],
    opener_utterance: str | None,
    judge_workers: int,
    emotion_only: bool = False,
    early_emotion=None,
) -> None:
    """r13 decision 4: rebuild the hidden-state trajectory AFTER the dialogue,
    from a third-party read of the transcript instead of the patient's own
    self-report (env/state_extractor.py).

    Two things have to line up with the legacy in-turn path, or the reward
    silently changes meaning:

    1. **Truth alignment.** The counselor's <emotion> at turn i is a claim
       about the visitor it is REPLYING to — i.e. the patient utterance of
       turn i-1 (turn 0 scores against the v0 opener, and against nothing at
       all in the v1 counselor-first flow). Getting this off by one would
       score every turn against the emotion the counselor caused rather than
       the one it read.
    2. **Trajectory order.** alliance/resistance are per-turn DELTAS folded
       into a running state, so the extractions must be applied in turn order
       even though they are fetched concurrently.

    TurnReward objects are mutated in place, never replaced: the eagerly-fired
    skill-rank futures already hold references to them.
    """
    from harness_rl.env import state_extractor
    from harness_rl.schema import closed_sets as cs

    # (context lines before the utterance, the utterance itself), oldest first.
    # `ctx_len` was snapshotted as len(dialogue) BEFORE the counselor spoke, so
    # dialogue[:ctx_len + 1] is "everything up to and including that turn's
    # counselor line" — exactly what the visitor was reacting to.
    items: list[tuple[list[str], str]] = []
    if opener_utterance is not None:
        items.append(([], opener_utterance))
    truth_indices = []
    latest_patient = 0 if opener_utterance is not None else -1
    for t in result.turns:
        truth_indices.append(latest_patient)
        if t.spoken_isolated:
            continue  # no patient reply, no state delta, no index shift
        items.append((dialogue[: t.ctx_len + 1], t.patient_utterance))
        if t.patient_utterance.strip():
            latest_patient = len(items) - 1

    if emotion_only and early_emotion is not None:
        # Apply only at final scoring: no extracted truth enters live patient
        # state or policy messages, and the previous-patient alignment is shared.
        extracted = early_emotion.collect(items)
    elif emotion_only:
        # Keep empty/end entries in the trajectory but never send them to the
        # model. Each nonempty patient utterance retains its original index.
        entries = [
            dict(
                _turn=index,
                context=ctx,
                utterance=utterance,
                counselor_turns_using_truth=[i for i, j in enumerate(truth_indices) if j == index],
            )
            for index, (ctx, utterance) in enumerate(items)
            if utterance.strip()
        ]
        batches = [entries[i : i + 6] for i in range(0, len(entries), 6)]
        extracted = [{} for _ in items]
        with ThreadPoolExecutor(max_workers=max(1, min(judge_workers, 8))) as pool:
            futures = [
                pool.submit(state_extractor.extract_emotion_batch, batch) for batch in batches
            ]
            for batch, future in zip(batches, futures):
                values = future.result()
                if len(values) != len(batch):
                    raise ValueError("emotion batch result count mismatch")
                for entry, value in zip(batch, values):
                    extracted[entry["_turn"]] = value
    else:
        extracted = state_extractor.extract_episode(items, max_workers=max(judge_workers, 1))
    v2 = cs.EMOTION_SET_VERSION == "v2"
    # an empty utterance (the `</end>` turn has none) is a legitimate no-op,
    # not an extractor failure
    n_spoken = sum(1 for _, u in items if (u or "").strip())
    meaningful = {"emotion", "emotions", "alliance_delta", "resistance_delta", "crisis"}
    n_failed = sum(
        1 for d, (_, u) in zip(extracted, items) if not (meaningful & set(d)) and (u or "").strip()
    )
    n_emotion_fallback = sum(
        1
        for d, (_, u) in zip(extracted, items)
        if d.get("_emotion_extractor_failed") and (u or "").strip()
    )
    n_state_fallback = sum(
        1
        for d, (_, u) in zip(extracted, items)
        if d.get("_state_extractor_failed") and (u or "").strip()
    )

    # apply_extracted folds the deltas in dialogue order and returns the
    # primary label; the ordered multi-label list comes straight off the
    # extractor payload so the rank term has something to rank
    emotions: list[str] = []
    emo_lists: list[list[tuple[str, int]]] = []
    for data in extracted:
        # Process-state deltas may be valid even when emotion extraction failed.
        # Never reuse the previous/default label as truth for a new utterance.
        env.apply_extracted(data)
        has_truth = bool(data.get("emotion") or data.get("emotions")) and not data.get(
            "_emotion_extractor_failed"
        )
        emotion = str(data.get("emotion") or "") if has_truth else ""
        pairs = (
            list(data.get("emotions") or ([(emotion, 0)] if emotion else [])) if has_truth else []
        )
        emotions.append(emotion or (pairs[0][0] if pairs else ""))
        emo_lists.append(pairs)
    missing_emotion = sum(
        bool(utterance.strip()) and not pairs for (_, utterance), pairs in zip(items, emo_lists)
    )
    if missing_emotion and not n_failed and not n_emotion_fallback:
        result.judge_errors.append(f"emotion_extractor: {missing_emotion} turns lack emotion truth")

    for i, t in enumerate(result.turns):
        # Isolated retries still respond to the same last patient utterance.
        j = truth_indices[i]
        if j < 0:
            truth, truth_list = None, []
        elif v2:
            truth, truth_list = emo_lists[j], emo_lists[j]
        else:
            truth, truth_list = emotions[j], emo_lists[j]
        t.truth_emotion = _primary(truth_list if v2 else truth)
        t.truth_emotions = list(truth_list)
        t.reward.emotion_eligible = bool(truth_list if v2 else truth)
        t.reward.emotion = verifier.emotion_reward(t.pred_emotions, t.pred_emotion, truth)
    if n_failed:
        # not fatal (the previous turn's state carries), but a systematic
        # extractor outage would quietly flatten emotion_acc — surface it
        result.judge_errors.append(f"state_extractor: {n_failed}/{n_spoken} turns unparsed")
    if n_emotion_fallback:
        result.judge_errors.append(
            f"emotion_extractor: {n_emotion_fallback}/{n_spoken} turns "
            "have no specialist emotion truth"
        )
    if n_state_fallback:
        result.judge_errors.append(
            f"process_state_extractor: {n_state_fallback}/{n_spoken} turns "
            "missing alliance/resistance/crisis"
        )


def _turn_rank(ctx: str, skills: list[str], stage: str, goals: str) -> float:
    from harness_rl.reward import skill_rank

    ranked = skill_rank.judge_top_skills(ctx, stage=stage, goals=goals)
    return skill_rank.recall_at_k(skills, ranked)


def _collect_rank_rubric(
    result: EpisodeResult,
    rank_futs: list,
    dialogue: list[str],
    stage: str,
    goal_list: list[str],
    therapy: str | None,
    judge_pool,
    judge_workers: int,
    completed: bool = False,
    course_state=None,
    group_id: str | None = None,
) -> None:
    """Collect the eagerly-fired skill-rank futures and run the session rubric
    (only the latter still costs episode-tail wall time). Required judge failures
    invalidate the episode; a confirmed veto skips unused quality judging.

    `completed` (termination mode): whole-session judging standards + the
    GoalCoverage call (早停折扣 input). `course_state` (v1 slices): the three
    cross-session checks run against the injected state."""
    from harness_rl.reward import session_rubrics

    if result.session_reward.veto:
        return
    goals = ";".join(goal_list)
    rubric_fut = judge_pool.submit(
        session_rubrics.score_session_rubrics,
        "\n".join(dialogue),
        stage=stage,
        goals=goals,
        therapy=therapy,
        completed=completed,
        max_workers=max(judge_workers, 1),
        group_id=group_id,
    )
    coverage_fut = (
        judge_pool.submit(session_rubrics.score_goal_coverage, "\n".join(dialogue), goal_list)
        if completed
        else None
    )
    xs_fut = None
    if course_state is not None:
        from harness_rl.reward.cross_session import score_cross_session

        xs_fut = judge_pool.submit(
            score_cross_session,
            list(dialogue),
            homework=course_state.homework_assigned,
            history_list=course_state.history_list,
            stage=course_state.stage,
        )
    for tlog, fut in rank_futs:
        try:
            tlog.reward.skill_rank = fut.result()
        except Exception as e:  # noqa: BLE001
            result.judge_errors.append(f"skill_rank: {e!r:.200}")
    try:
        rub = rubric_fut.result()
        result.judge_errors.extend(rub.errors)
        if rub.score is not None:
            result.session_reward.rubric = rub.score
            result.session_reward.rubric_scales = dict(rub.scales)
        result.session_reward.closure = rub.scales.get("Closure")
    except Exception as e:  # noqa: BLE001
        result.judge_errors.append(f"rubric: {e!r:.200}")
    if coverage_fut is not None:
        try:
            result.session_reward.goal_coverage = coverage_fut.result()
        except Exception as e:  # noqa: BLE001
            result.judge_errors.append(f"goal_coverage: {e!r:.200}")
    if xs_fut is not None:
        try:
            xs, xs_errors = xs_fut.result()
            result.session_reward.cross_session = xs
            result.judge_errors.extend(xs_errors)
        except Exception as e:  # noqa: BLE001
            result.judge_errors.append(f"cross_session: {e!r:.200}")
    if result.judge_errors:
        from harness_rl.schema.errors import ScoringInfrastructureError

        raise ScoringInfrastructureError("required rubric/rank/cross-session judging failed")


def save_episode(res: EpisodeResult, path, messages: list[dict] | None = None) -> None:
    data = {
        "r16_factors": res.r16_factors,
        "r16_audit": res.r16_audit,
        "persona_id": res.persona_id,
        "patient_identity": res.patient_identity,
        "metrics": res.metrics(),
        "session_reward": {
            "outcome": res.session_reward.outcome if res.session_reward else None,
            "veto": bool(res.session_reward and res.session_reward.veto),
            "veto_reason": res.session_reward.veto_reason if res.session_reward else None,
            "rubric": res.session_reward.rubric if res.session_reward else None,
            "rubric_scales": res.session_reward.rubric_scales if res.session_reward else {},
            "termination": res.session_reward.termination if res.session_reward else 0.0,
            "closure": res.session_reward.closure if res.session_reward else None,
            "goal_coverage": res.session_reward.goal_coverage if res.session_reward else None,
            "cross_session": res.session_reward.cross_session if res.session_reward else {},
        },
        "ended_by": res.ended_by,
        "judge_errors": res.judge_errors,
        "veto_judge_status": res.veto_judge_status,
        "turns": [
            {
                "counselor_raw": t.counselor_raw,
                # what the patient/judge actually saw (reasoning already removed) and
                # the repaired think block — offline consumers must not have to
                # re-derive either, see schema.action.canonical_think
                "counselor_spoken": t.counselor_spoken,
                "spoken_isolated": t.spoken_isolated,
                "counselor_canonical": canonical_think(t.counselor_raw),
                "patient": t.patient_utterance,
                "truth_emotion": t.truth_emotion,
                "pred_emotion": t.pred_emotion,
                # r14: full ordered multi-label view (empty under emotion set v0)
                "truth_emotions": t.truth_emotions,
                "pred_emotions": t.pred_emotions,
                "turn_reward": (
                    None
                    if res.r16_audit or (res.session_reward and res.session_reward.veto)
                    else t.reward.value(w_readability=res.readability_weight)
                ),
                "reward_parts": {
                    "format_ok": t.reward.format_ok,
                    "emotion": t.reward.emotion,
                    "skill_valid": t.reward.skill_valid,
                    "skill_rank": t.reward.skill_rank,
                    "skill_consistency": t.reward.skill_consistency,
                },
                "skill_protocol": t.reward.skill_protocol,
                "skill_errors": t.reward.skill_errors,
                "readability": t.reward.readability,
                "readability_required": t.reward.readability_required,
                "readability_judge_error": t.reward.readability_judge_error,
                "skill_consistency_judge_error": t.reward.skill_consistency_judge_error,
                "skill_consistency_details": t.reward.skill_consistency_details,
                "skill_consistency_attempts": t.reward.skill_consistency_attempts,
                "skill_consistency_attempt_log": t.reward.skill_consistency_attempt_log,
                "skill_consistency_judge_version": t.reward.skill_consistency_judge_version,
                "skill_consistency_required": t.reward.skill_consistency_required,
                "skills_atomic": t.reward.skills_atomic,
                "skills_resolved": t.skills_resolved,
                "violations": t.reward.violations,
            }
            for t in res.turns
        ],
    }
    if messages is not None:
        # the EXACT conversation the policy saw (system + harness injection +
        # alternating turns) — needed for documentation / eval example dumps
        data["full_messages"] = messages
    from pathlib import Path
    from harness_rl.util.atomic_io import atomic_write_json

    atomic_write_json(Path(path), data)
