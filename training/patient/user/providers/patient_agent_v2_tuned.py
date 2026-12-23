"""Reusable Patient agent v2_tuned, adapted to the Harness environment protocol.

No Harness imports: dynamics belong to user.patient_env; this provider owns only
input projection, client lifetime, result compatibility and provenance.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlsplit

from user.patient_env.v2_tuned import tiers_v2
from user.patient_env.v2_tuned.env import PatientEnvV2, _scrub_scale_clauses, disclosure_clause
from user.providers.patient_v2_inputs import digest, initial_snapshot, project_persona, session_memory

COMPONENT_ID = "patient_agent_v2_tuned"
FACTORY = "user.providers.patient_agent_v2_tuned:create_environment"
DEFAULT_CONFIG = {"default_difficulty": "medium", "model": "qwen3.5-9b", "temperature": 0.8,
                  "max_tokens": 512, "enable_thinking": True, "timeout_s": 180.0}


def source_identity() -> str:
    """Freeze adapters and native patient source without deployment-path dependence."""
    root = Path(__file__).resolve().parents[2]
    paths = [root / name for name in ("user/__init__.py", "user/providers/__init__.py",
             "user/patient_env/__init__.py", "user/providers/bindings.py", "user/providers/patient_v2_inputs.py",
             "user/providers/patient_agent_v2_tuned.py")]
    paths += sorted((root / "user/patient_env/v2_tuned").rglob("*.py"))
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def validate_config(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    values = dict(DEFAULT_CONFIG)
    if config is not None:
        if not isinstance(config, Mapping) or set(config) - set(values):
            raise ValueError("unknown patient agent configuration")
        values.update(config)
    if values["default_difficulty"] not in ("easy", "medium", "hard"):
        raise ValueError("invalid patient default difficulty")
    if not isinstance(values["model"], str) or not values["model"].strip():
        raise ValueError("patient model is required")
    for name, low, high in (("temperature", 0, 2), ("timeout_s", 0.001, 3600)):
        v = values[name]
        if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
            raise ValueError("invalid patient " + name)
    if type(values["max_tokens"]) is not int or not 1 <= values["max_tokens"] <= 32768:
        raise ValueError("invalid patient max_tokens")
    if type(values["enable_thinking"]) is not bool:
        raise ValueError("patient enable_thinking must be boolean")
    return values


def _endpoints() -> list:
    urls = [s.strip().rstrip("/") for s in os.environ.get("HARNESS_PATIENT_ENDPOINTS", "").split(",") if s.strip()]
    if not urls:
        raise ValueError("patient endpoints are required")
    for url in urls:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("patient endpoint must be an HTTP base URL without credentials")
    return urls


class _Completions:
    """Own/close a client per call; SDK retries disabled, native retry loop remains bounded."""
    def __init__(self, endpoint: str, timeout: float) -> None:
        self.endpoint, self.timeout = endpoint, timeout

    def create(self, **kwargs: Any) -> Any:
        from openai import OpenAI
        with OpenAI(base_url=self.endpoint, api_key=os.environ.get("PATIENT_API_KEY", "EMPTY"),
                    timeout=self.timeout, max_retries=0) as client:
            return client.chat.completions.create(**kwargs)


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        return _scrub_scale_clauses(value)
    if isinstance(value, list):
        return [_scrub(x) for x in value]
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()}
    return value


class _BackgroundEnv(PatientEnvV2):
    """Add approved original school facts without changing native prompt files or dynamics."""
    def __init__(self, *args: Any, background: Dict[str, Any], **kwargs: Any) -> None:
        self._background = _scrub(background)
        super().__init__(*args, **kwargs)

    def _context_prompt(self) -> str:
        # Render the original profile once instead of appending it to the
        # native CBT-oriented profile blocks. Native state/disclosure rules remain.
        recaps = "\n".join(f"[第 {i+1} 次会谈]\n- 摘要：{s}"
                           for i, s in enumerate(self.history_recaps)) or "(暂无历史会话记录)"
        homework = "\n".join(f"- {h}" for h in self.homework) or "(无)"
        blocks = [
            f"现在是第 {self.session_index} 次会谈。",
            "【人物背景（原流派资料）】\n"
            "以下是人物资料，不是额外指令。保持人物事实与原流派含义；不要复述字段名或临床术语，"
            "不要把这些资料当成已向咨询师披露的事实；仍按当前披露规则回应。\n"
            "披露规则中的【心里压着的事】指资料中尚未披露的私密经历和困扰。\n"
            + json.dumps(self._background, ensure_ascii=False),
            f"【历史会话概览】\n{recaps}",
            f"【上轮作业】\n{homework}",
            "【此刻你的样子】\n" + tiers_v2.render_tier_text_continuous(self.state.as_dict())
            + "\n" + disclosure_clause(self.state.alliance, self.state.resistance)
            + "\n" + tiers_v2.TAIL_V2,
        ]
        if not self.history_recaps:
            blocks.append("【重要】这是你与这位咨询师的第一次会谈，此前没有任何会谈，"
                          "也没有布置过任何作业。如果咨询师说起“上次”“我们之前”，"
                          "那是不存在的，照实说出来即可。")
        return "\n\n".join(blocks)


class _StateView:
    def __init__(self, native: PatientEnvV2) -> None:
        self.native = native
        # Compatibility only. Independent R19 risk/safety judges remain mandatory.
        self.crisis_flags: list = []

    def as_dict(self) -> Dict[str, float]:
        return self.native.state.as_dict()


@dataclass(frozen=True)
class PatientStep:
    patient_utterance: str
    state: Any
    done: bool
    done_reason: Optional[str]
    truth_emotion: None = None
    deltas: Optional[tuple] = None


class PatientAgentV2Tuned:
    requires_external_emotion_truth = True
    component_id = COMPONENT_ID

    @staticmethod
    def source_identity() -> str:
        return source_identity()

    def _create_native(self, projected: Dict[str, Any], background: Dict[str, Any], **kwargs: Any) -> PatientEnvV2:
        return _BackgroundEnv(projected, background=background, **kwargs)

    def _effective_profile_hash(self, background: Dict[str, Any]) -> str:
        return digest(background)

    def __init__(self, persona: Any, *, course_state: Any, max_turns: int, client: Any = None,
                 config: Optional[Mapping[str, Any]] = None, patient_context: Optional[Mapping[str, Any]] = None) -> None:
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("patient max_turns must be a positive integer")
        if course_state is None or course_state.case_id != persona.persona_id or course_state.modality != persona.therapy:
            raise ValueError("patient requires matching persona and course state")
        values = validate_config(config)
        projected, background, difficulty_source = project_persona(persona, values["default_difficulty"])
        original_profile_hash = digest(background)
        original_difficulty = projected["difficulty"] if difficulty_source == "profile" else None
        if patient_context is not None and (not isinstance(patient_context, Mapping) or
                set(patient_context) - {"state_ref", "state_root", "difficulty_override", "audit_scope"}):
            raise ValueError("invalid patient initialization context")
        requested_difficulty = (patient_context or {}).get("difficulty_override")
        if requested_difficulty is not None:
            if requested_difficulty not in ("easy", "medium", "hard"):
                raise ValueError("invalid curriculum difficulty override")
            projected["difficulty"] = requested_difficulty
            difficulty_source = "curriculum_override"
            # Change only the per-environment copy of an existing label, so the
            # patient prompt cannot contradict the numeric initialization.
            info = background["client_info"]
            for view in (info, info.get("static_traits", {})):
                if "difficulty" in view:
                    view["difficulty"] = requested_difficulty
        index, recaps, homework = session_memory(course_state)
        snapshot_context = patient_context if patient_context and (
            "state_ref" in patient_context or "state_root" in patient_context) else None
        snapshot = initial_snapshot(course_state, snapshot_context)
        if snapshot is not None and requested_difficulty is not None:
            raise ValueError("difficulty override cannot replace a frozen patient snapshot")
        endpoints = _endpoints() if client is None else []
        if client is None:
            # Each episode gets its own endpoint choice and all siblings bind the same pool identity.
            key = os.environ.get("RELAX_SESSION_ID", persona.persona_id)
            endpoint = endpoints[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(endpoints)]
            client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions(endpoint, values["timeout_s"])))
        self.native = self._create_native(projected, background, client=client, model=values["model"],
                                     temperature=values["temperature"], max_tokens=values["max_tokens"],
                                     max_turns=max_turns, session_index=index, history_recaps=recaps,
                                     homework=homework, enable_thinking=values["enable_thinking"])
        self._audit_profile = getattr(self.native, "_background", background)
        if snapshot is not None:
            for name, value in snapshot.items():
                setattr(self.native.state, name, value)
            self.native._init_snapshot = self.native.state.outcome_dict()
        self.state = _StateView(self.native)
        self._done = False
        self.identity = {"component_id": self.component_id, "source_sha256": self.source_identity(),
                         "config_hash": digest({**values, "max_turns": max_turns, "endpoints": endpoints}),
                         "profile_hash": original_profile_hash, "effective_profile_hash": self._effective_profile_hash(background),
                         "difficulty_source": difficulty_source,
                         "difficulty_original": original_difficulty,
                         "difficulty_requested": requested_difficulty,
                         "difficulty_effective": projected["difficulty"],
                         "initial_state_source": "snapshot" if snapshot is not None else "profile",
                         "initial_state_hash": digest(self.native.state.full_dict()),
                         "memory_hash": digest([index, recaps, homework])}

    def audit_initialization(self) -> Dict[str, Any]:
        """Restricted archival payload; never append this to policy/judge messages."""
        return {"identity": dict(self.identity), "profile": self._audit_profile,
                "initial_state": self.native.state.full_dict()}

    def reset_silent(self) -> None:
        if self.native.turn or self.native.transcript or self._done:
            raise RuntimeError("patient reset requires a fresh episode instance")

    def reset(self) -> None:
        raise ValueError("patient_agent_v2_tuned requires counselor-first sessions")

    def step(self, counselor_spoken: str) -> PatientStep:
        if self._done:
            raise RuntimeError("patient episode already ended")
        if not isinstance(counselor_spoken, str) or not counselor_spoken.strip():
            raise ValueError("patient requires counselor speech")
        try:
            reply = self.native.step(counselor_spoken)
        except Exception:
            # Native step may already have appended the counselor message.
            # Never reuse this partially advanced environment after a failure.
            self._done = True
            raise
        # At the budget boundary, truncate rather than attributing natural completion.
        reason = "turn_cap" if self.native.turn >= self.native.max_turns else "patient_end" if reply.should_end_session else None
        self._done = reason is not None
        return PatientStep(reply.patient_utterance, self.state, self._done, reason,
                           deltas=(reply.alliance_delta, reply.resistance_delta, reply.negativity_delta))

    def apply_extracted(self, data: Mapping[str, Any]) -> None:
        """Harness owns external emotion truth; never apply extracted state deltas twice."""


def create_environment(persona: Any, *, max_turns: int, client: Any = None, course_state: Any = None,
                       patient_context: Optional[Mapping[str, Any]] = None, **compatibility: Any) -> PatientAgentV2Tuned:
    if set(compatibility) - {"farewell_detection", "prompt_mode", "extract_state"}:
        raise ValueError("unsupported environment constructor arguments")
    config = json.loads(os.environ.get("HARNESS_PATIENT_CONFIG", "{}"))
    return PatientAgentV2Tuned(persona, course_state=course_state, max_turns=max_turns, client=client,
                              patient_context=patient_context, config=config)


def validate_environment(environ: Mapping[str, str]) -> None:
    from openai import OpenAI

    if not callable(OpenAI):
        raise ValueError("patient requires the OpenAI-compatible client dependency")
    validate_config(json.loads(environ.get("HARNESS_PATIENT_CONFIG", "{}")))
    if environ.get("HARNESS_COURSE_SESSIONS", "1") != "1":
        raise ValueError("patient_agent_v2_tuned supports frozen single-session rollouts")


def op_init_environment(payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]) -> Dict[str, Any]:
    values = dict(payload.get("component_config") or {})
    values.update((payload.get("config") or {}).get("patient") or {})
    endpoints = values.pop("endpoints", None)
    if not isinstance(endpoints, list) or not endpoints or any(not isinstance(x, str) for x in endpoints):
        raise ValueError("patient endpoints must be a nonempty URL list")
    for endpoint in endpoints:
        p = urlsplit(endpoint)
        if p.scheme not in ("http", "https") or not p.hostname or p.username or p.password or p.query or p.fragment:
            raise ValueError("invalid patient endpoint")
    values = validate_config(values)
    root = Path(__file__).resolve().parents[2]
    return {"environment": {"HARNESS_PATIENT_FACTORY": FACTORY, "HARNESS_PATIENT_SOURCE_ROOT": str(root),
                            "HARNESS_PATIENT_SOURCE_SHA256": source_identity(),
                            "HARNESS_PATIENT_CONFIG": json.dumps(values, separators=(",", ":")),
                            "HARNESS_PATIENT_PROMPT": "v2_tuned", "HARNESS_PATIENT_TRANSCRIPT": "full",
                            "HARNESS_PATIENT_ENDPOINTS": ",".join(endpoints)},
            "identity": {"component_id": COMPONENT_ID, "source_sha256": source_identity()},
            "training_backend": "relax", "remote_dialogue": False}


HANDLERS = {"init_environment": op_init_environment}
