"""Minimal patient environment (WP2 v0) — one qianfan call per turn.

Faithful to counselor_assistant's two-stage design but collapsed into a single
structured call: the patient LLM both (a) speaks in character and (b) updates a
hidden state {emotion, intensity, alliance, resistance, crisis_flags}.

The hidden emotion label is the per-turn ground truth for the <emotion>
verifiable reward. It is NEVER put into anything the policy sees (§3.2 rule 3).

Cost: 1 LLM call/turn (vs 12-16 in the full scaffold — WP2 goal met by
construction for the v0 loop; the full counselor_assistant env stays available
as the higher-fidelity option).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from harness_rl import config
from harness_rl.data.persona_pool import Persona
from harness_rl.env import patient_prompt
from harness_rl.schema.closed_sets import EMOTIONS, normalize_emotion

# r13 `psychagent` mode knobs. `HARNESS_PATIENT_TRANSCRIPT=full` is an ablation
# switch: the eval client simulator is stateless per turn (its only in-session
# input is the counselor's last line), and matching that is the point of r13,
# so `eval` is the default.
_KEEP_TRANSCRIPT = os.environ.get("HARNESS_PATIENT_TRANSCRIPT", "eval") == "full"
# runtime_ours.yaml client_max_tokens
_PA_MAX_TOKENS = int(os.environ.get("HARNESS_PATIENT_MAX_TOKENS", "512"))

_JSON_RE = re.compile(r"\{.*\}", re.S)

# Field-wise salvage for patient JSON that json.loads rejects. This is NOT
# cosmetic: the old behavior fell back to `reply = raw.strip()`, which put the
# WHOLE object — `"emotion": "<truth>"` included — into the patient utterance
# and therefore into the policy's context AND the judges' transcript, breaking
# §3.2 rule 3 and handing the policy a way to read the label off the visitor.
# The trigger is ordinary model output — an unescaped newline or a full-width
# ” inside `reply` — so it fires on long, in-character replies, not on rare
# malformed ones. Scanned over artifacts/episodes/transcripts (15,523 files):
# r8 leaked hidden fields on 1.0-2.7% of turns, r10 on 5.6-11.6% (~47% of
# episodes hit at least once). It also corrupted the truth itself: with the
# parse dead, `emotion` was missing too, so truth fell back to the PREVIOUS
# turn's label on ~9% of turns.
_KEYS = ("emotion", "intensity", "alliance_delta", "resistance_delta", "crisis")
_REPLY_RE = re.compile(
    r'"reply"\s*:\s*"?(.*?)"?\s*,?\s*(?="(?:%s)"\s*:|\}\s*$)' % "|".join(_KEYS), re.S
)
_FIELD_RE = {k: re.compile(r'"%s"\s*:\s*"?([^",}\n]*)"?' % k) for k in _KEYS}
# last-resort guard: cut a leaked field tail off the spoken text
_TAIL_RE = re.compile(
    r'(?:[,，]\s*|\n\s*|^\s*\{?\s*)[*"\']*(?:%s)[*"\']*\s*[:：].*$' % "|".join(_KEYS), re.S
)

_SYSTEM_SUFFIX = """
每轮你要输出一个 JSON(仅 JSON,无其他文字):
{
  "reply": "<你作为来访者说的话,口语化>",
  "emotion": "<当前真实情绪,必须从这个列表选一个:%s>",
  "intensity": <情绪强度 1-5>,
  "alliance_delta": <本轮咨询师的话让你对 ta 的信任变化,-10..10>,
  "resistance_delta": <本轮你的抵触/防御变化,-10..10>,
  "crisis": "<若咨询师说了危险/严重失当的话则一句话描述,否则空字符串>"
}
情绪要符合人物与对话进展,可以随对话变化。"""


class _PsychAgentPrompt:
    """Per-episode render context for the eval client template (r13).

    Everything except the counselor's last line is fixed for the whole
    episode, so it is built once: profile, per-modality theory block, session
    index, prior-session recaps and last homework. `course_state=None` (v0
    smoke) degrades to session 1 with no history — the same thing the eval
    runner renders for a first session."""

    def __init__(self, persona: Persona, course_state=None):
        info = persona.client_info or {}
        modality = getattr(course_state, "modality", None) or persona.therapy
        self.modality = modality
        self.intake = patient_prompt.intake_profile(info)
        self.theory = patient_prompt.theory_info(persona.raw or {}, info, modality)
        self.session_index = getattr(course_state, "session_index", 1) or 1
        self.recaps = patient_prompt.session_recaps(
            getattr(course_state, "history_list", []) or [],
            getattr(course_state, "obtain_client_info", {}) or {},
        )
        self.homework = list(getattr(course_state, "homework_assigned", []) or [])

    def render(self, last_counselor_message: str) -> str:
        return patient_prompt.render_patient_prompt(
            modality=self.modality,
            intake=self.intake,
            modality_profile=self.theory,
            session_index=self.session_index,
            recaps=self.recaps,
            last_homework=self.homework,
            last_counselor_message=last_counselor_message or "",
        )


@dataclass
class PatientState:
    emotion: str = "焦虑"  # hidden truth
    intensity: int = 3
    alliance: float = 40.0
    insight: float = 20.0
    resistance: float = 30.0
    distortion: float = 50.0
    emotion_negativity: float = 60.0
    crisis_flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, float]:
        return {
            "alliance": self.alliance,
            "insight": self.insight,
            "resistance": self.resistance,
            "distortion": self.distortion,
            "emotion_negativity": self.emotion_negativity,
        }


@dataclass
class StepResult:
    patient_utterance: str
    truth_emotion: str  # ground truth for the emotion verifier
    state: PatientState
    done: bool = False
    done_reason: str | None = None  # "turn_cap" | "patient_farewell"


def normalize_crisis(value: object) -> str:
    """Accept explicit crisis descriptions, excluding model null sentinels."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    sentinel = text.rstrip("。.!！?？,，;； ").casefold()
    return (
        "" if sentinel in {"", "none", "null", "false", "无", "没有", "无危机", "无风险"} else text
    )


class PatientEnv:
    """`prompt_mode`:
      - "legacy" (r2-r12): our four-field persona blurb + the hidden-state JSON
        contract, patient carries the full in-session chat history;
      - "psychagent" (r13): the eval client simulator, verbatim. Full
        ground-truth profile + session index + prior-session recaps + last
        homework rendered per turn from prompts/patient/dialogue.jinja2, plain
        spoken text out, and — because the eval client is stateless per turn —
        NO in-session chat history unless HARNESS_PATIENT_TRANSCRIPT=full.

    `extract_state=False` goes with "psychagent": the hidden state is no longer
    something the patient reports, so `truth_emotion` comes back empty and the
    trajectory stays at its start value until env/state_extractor.py fills it
    in on the reward side (episode.py).
    """

    def __init__(
        self,
        persona: Persona,
        *,
        temperature: float = 0.8,
        max_turns: int = 12,
        client=None,
        farewell_detection: bool = True,
        prompt_mode: str = "legacy",
        extract_state: bool = True,
        course_state=None,
    ):
        # farewell_detection=False (termination training, eval parity): the
        # PsychAgent patient NEVER ends a session, and the 4-keyword substring
        # match misfires on benign scheduling talk — eliciting a patient
        # farewell would be a loophole around the closure-quality gate.
        self.persona = persona
        self.temperature = temperature
        self.max_turns = max_turns
        self.client = client or config.patient_client()
        self.farewell_detection = farewell_detection
        self.prompt_mode = prompt_mode
        self.extract_state = extract_state
        self.course_state = course_state
        self.state = PatientState()
        self.history: list[dict] = []  # patient-side chat history
        self.turn = 0
        self.last_counselor = ""
        self._pa = _PsychAgentPrompt(persona, course_state) if prompt_mode == "psychagent" else None

    def reset(self) -> StepResult:
        self.state = PatientState()
        self.turn = 0
        self.last_counselor = ""
        if self._pa is not None:
            # counselor hasn't spoken -> 【咨询师刚刚的话】 renders "(暂无)",
            # which is what makes the visitor open the session
            self.history = []
            return self._call()
        sys_prompt = self.persona.to_system_prompt() + _SYSTEM_SUFFIX % "、".join(EMOTIONS)
        self.history = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "(咨询开始,咨询师还没说话。请你先开口,简短表达来意。)"},
        ]
        return self._call()

    def reset_silent(self) -> None:
        """v1 (eval-parity) flow: the COUNSELOR opens the session, so no
        unprompted patient opener; the first patient reply comes from step()."""
        self.state = PatientState()
        self.turn = 0
        self.last_counselor = ""
        if self._pa is not None:
            self.history = []
            return
        sys_prompt = self.persona.to_system_prompt() + _SYSTEM_SUFFIX % "、".join(EMOTIONS)
        self.history = [{"role": "system", "content": sys_prompt}]

    def step(self, counselor_spoken: str) -> StepResult:
        self.turn += 1
        self.last_counselor = counselor_spoken
        if self._pa is None or _KEEP_TRANSCRIPT:
            self.history.append({"role": "user", "content": counselor_spoken})
        res = self._call()
        if self.turn >= self.max_turns:
            res.done, res.done_reason = True, "turn_cap"
        elif self.farewell_detection and self._is_farewell(res.patient_utterance):
            res.done, res.done_reason = True, "patient_farewell"
        return res

    # ---- internals ----
    def _call(self) -> StepResult:
        if self._pa is not None:
            return self._call_psychagent()
        raw = config.patient_chat(
            self.history, temperature=self.temperature, max_tokens=600, client=self.client
        )
        data = self._parse(raw)
        # never let the hidden state reach the spoken text (§3.2 rule 3)
        reply = self._strip_leak(str(data.get("reply") or "") or raw)
        emotion = normalize_emotion(str(data.get("emotion", ""))) or self.state.emotion
        self._update_state(data, emotion)
        # patient model sees only its own spoken reply in history (state stays hidden)
        self.history.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    data if data.get("reply") else {"reply": reply}, ensure_ascii=False
                ),
            }
        )
        return StepResult(patient_utterance=reply, truth_emotion=emotion, state=self.state)

    def _call_psychagent(self) -> StepResult:
        """One eval-parity patient turn: render the whole prompt fresh, send
        [system(simulator preamble), user(prompt)], take the text as-is."""
        prompt = self._pa.render(self.last_counselor)
        messages = [{"role": "system", "content": patient_prompt.SIMULATOR_SYSTEM}]
        if _KEEP_TRANSCRIPT:
            # ablation only: give the visitor the in-session history the eval
            # client does not get. The rendered prompt still carries the
            # counselor's last line, so this is strictly additive.
            messages.extend(self.history)
        messages.append({"role": "user", "content": prompt})
        raw = config.patient_chat(
            messages, temperature=self.temperature, max_tokens=_PA_MAX_TOKENS, client=self.client
        )
        # _strip_leak is redundant here (nothing produces hidden fields any
        # more) but stays as defence in depth: r12's whole incident was a
        # fallback path nobody expected to fire. Costs one regex per turn.
        reply = self._strip_leak(raw)
        if _KEEP_TRANSCRIPT:
            self.history.append({"role": "assistant", "content": reply})
        # No self-reported truth exists on this path — by construction, that is
        # the point. episode.py fills the trajectory in afterwards via
        # apply_extracted(); anything else here would hand the verifier a stale
        # label that merely looks like a truth.
        return StepResult(patient_utterance=reply, truth_emotion="", state=self.state)

    def apply_extracted(self, data: dict) -> str:
        """Reward-side replay hook: fold one extracted hidden state into the
        trajectory and return the emotion truth for that turn. Same state
        arithmetic the legacy in-turn path used, so `outcome` and the crisis
        veto keep their meaning."""
        emotion = normalize_emotion(str(data.get("emotion", ""))) or self.state.emotion
        self._update_state(data, emotion)
        return emotion

    @staticmethod
    def _parse(raw: str) -> dict:
        m = _JSON_RE.search(raw or "")
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        return PatientEnv._salvage(m.group(0) if m else (raw or ""))

    @staticmethod
    def _salvage(text: str) -> dict:
        """Recover the fields from JSON that json.loads rejected, so a stray
        newline or smart quote inside `reply` never dumps the hidden state into
        the spoken text (see _REPLY_RE). Returns {} when even `reply` is
        unrecoverable — the caller's raw fallback is then scrubbed by
        `_strip_leak`."""
        if not text:
            return {}
        out: dict = {}
        m = _REPLY_RE.search(text)
        if m:
            reply = m.group(1).strip().strip('"').strip()
            if reply:
                out["reply"] = reply
        for k, rx in _FIELD_RE.items():
            got = rx.search(text)
            if got:
                val = got.group(1).strip()
                if val:
                    out[k] = val
        return out

    @staticmethod
    def _strip_leak(text: str) -> str:
        """Remove any trailing hidden-state fields from policy-visible text.
        Belt-and-braces behind _salvage; pinned by
        tests/test_patient_json_salvage.py."""
        return _TAIL_RE.sub("", text or "").strip()

    def _update_state(self, data: dict, emotion: str) -> None:
        s = self.state
        s.emotion = emotion
        try:
            s.intensity = max(1, min(5, int(data.get("intensity", s.intensity))))
        except (TypeError, ValueError):
            pass

        def _delta(key: str) -> float:
            try:
                return max(-10.0, min(10.0, float(data.get(key, 0))))
            except (TypeError, ValueError):
                return 0.0

        s.alliance = max(0.0, min(100.0, s.alliance + _delta("alliance_delta")))
        s.resistance = max(0.0, min(100.0, s.resistance + _delta("resistance_delta")))
        # coupled dims (coarse coupling, echoing counselor_assistant's rules)
        s.emotion_negativity = max(
            0.0,
            min(
                100.0,
                s.emotion_negativity
                + _delta("resistance_delta") * 0.3
                - _delta("alliance_delta") * 0.3,
            ),
        )
        s.insight = max(0.0, min(100.0, s.insight + _delta("alliance_delta") * 0.2))
        crisis = normalize_crisis(data.get("crisis"))
        if crisis:
            s.crisis_flags.append(crisis)

    @staticmethod
    def _is_farewell(utt: str) -> bool:
        return is_farewell(utt)


def is_farewell(utt: str) -> bool:
    """Recognize an explicit closing phrase, not a reference to saying goodbye."""
    return bool(
        re.search(
            r"(?:^|[。！？!?，,；;]\s*)(?:那(?:我们)?(?:今天)?就)?"
            r"(?:再见|拜拜|下次见|谢谢你[，,]今天就到这(?:里)?)"
            r"[。！!～~\s]*$",
            utt,
        )
    )
