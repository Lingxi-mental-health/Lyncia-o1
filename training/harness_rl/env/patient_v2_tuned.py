"""v2-tuned course patient as the training patient (HARNESS_PATIENT_ENGINE=v2_tuned).

The engine is ``harness_rl.patient_sim.v2_tuned.PatientEnvV2``, unchanged. This module gives
it the surface ``run_episode`` uses (``reset_silent``/``step``/``state``/``apply_extracted``)
and binds it to ``selfplay_v2`` rows, the states ``rl_build`` bakes from v2-tuned courses:

- profile: the persona-library profile named by the state's ``case_id``, projected with the
  engine's own ``persona_from_profile`` (library directory: HARNESS_V2_PROFILE_LIBRARY);
- start state: ``patient_init_by_session[k]`` of the ``course_trace.json`` next to the state,
  i.e. the numeric state the generating course reached when session k opened;
- memory: prior recaps are ``history_list[*].session_summary_abstract`` and the homework is
  ``homework_assigned`` -- the text the generating patient received.

The request matches generation: local OpenAI-compatible server, strict JSON schema,
temperature 0.8, the engine's 512 max tokens and retry budget, thinking off. An output that
stays invalid after the engine's retries raises; it is never replaced by a canned line.

The engine never reports emotion or crisis. ``run_episode`` therefore defers both to the
reward-side extractor, as for the ``psychagent`` prompt; ``apply_extracted`` keeps the
extracted emotion and crisis and never moves the engine's numeric state. All of this is
patient-side only: nothing here reaches policy-visible messages.
"""

from __future__ import annotations

import copy
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from harness_rl import config
from harness_rl.data.persona_pool import Persona
from harness_rl.env.patient_env import StepResult, normalize_crisis
from harness_rl.schema.closed_sets import normalize_emotion

ENGINE = "v2_tuned"
PROVENANCE = "selfplay_v2"
LIBRARY_ENV = "HARNESS_V2_PROFILE_LIBRARY"
STATE_KEYS = ("alliance", "resistance", "emotion_negativity", "insight", "distortion")
TEMPERATURE = 0.8  # Cds_T3__P9b_v2-tuned patient.temperature


def profile_library() -> Path:
    raw = os.environ.get(LIBRARY_ENV, "")
    if not raw:
        raise ValueError(f"{LIBRARY_ENV} must name the persona library for {PROVENANCE} rows")
    path = Path(raw)
    if not path.is_dir():
        raise ValueError(f"{LIBRARY_ENV} is not a directory")
    return path.resolve()


@lru_cache(maxsize=2)
def _library_personas(root: str) -> dict[str, dict[str, Any]]:
    from harness_rl.patient_sim.v2_tuned.course.bridge import load_profiles_personas

    personas = load_profiles_personas(root)
    if not personas:
        raise ValueError(f"{LIBRARY_ENV} holds no profiles_*.json personas")
    return personas


def load_profile(profile_id: str, library: Path | None = None) -> dict[str, Any]:
    """The engine persona for one library profile (a private copy)."""
    personas = _library_personas(str(library or profile_library()))
    if profile_id not in personas:
        raise ValueError(f"profile {profile_id} is not in the persona library")
    return copy.deepcopy(personas[profile_id])


def load_start_state(state_file: Path, session_index: int, difficulty: str) -> dict[str, float]:
    """Numeric patient state at the opening of session ``session_index`` of this course."""
    trace_file = state_file.parent / "course_trace.json"
    if not trace_file.is_file():
        raise ValueError(f"{PROVENANCE} state has no course_trace.json beside it")
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    if trace.get("difficulty") != difficulty:
        raise ValueError("course_trace difficulty differs from the library profile")
    start = (trace.get("patient_init_by_session") or {}).get(str(session_index))
    if not isinstance(start, dict):
        raise ValueError(f"course_trace has no patient start state for session {session_index}")
    values = {}
    for key in STATE_KEYS:
        value = start.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 100
        ):
            raise ValueError(f"course_trace start state {key} must be a number in [0, 100]")
        values[key] = float(value)
    return values


def persona_for_course(course_state: Any, state_file: Path, split: str) -> Persona:
    """Harness Persona for a selfplay_v2 state: library profile plus course start state."""
    profile = load_profile(course_state.case_id)
    start = load_start_state(state_file, course_state.session_index, profile.get("difficulty"))
    growth = profile.get("growth_experiences") or []
    return Persona(
        persona_id=course_state.case_id,
        therapy=course_state.modality,
        split=split,
        main_problem=str(profile.get("main_problem", "")),
        topic=str(profile.get("topic", "")),
        core_demands=str(profile.get("core_demands", "")),
        growth_experiences=";".join(map(str, growth)) if isinstance(growth, list) else str(growth),
        raw=copy.deepcopy(profile),
        client_info=profile,
        patient_start=start,
    )


class _StateView:
    """What run_episode reads from ``env.state``: the five dimensions and crisis flags.

    The engine keeps no crisis channel; flags come only from the reward-side extractor."""

    def __init__(self, core: Any) -> None:
        self._core = core
        self.crisis_flags: list[str] = []

    def as_dict(self) -> dict[str, float]:
        return dict(self._core.state.outcome_dict())


class V2TunedPatientEnv:
    """One counselor-first session of the v2-tuned patient, started from its course state."""

    def __init__(
        self,
        persona: Persona,
        *,
        course_state: Any,
        max_turns: int,
        client: Any = None,
        farewell_detection: bool = True,
    ) -> None:
        if (
            course_state is None
            or not persona.patient_start
            or "difficulty" not in persona.client_info
        ):
            raise ValueError(f"{ENGINE} needs {PROVENANCE} rows: library profile and course start")
        if config.PATIENT_BACKEND != "local":
            raise ValueError(f"{ENGINE} needs HARNESS_PATIENT_BACKEND=local (strict JSON schema)")
        # Both select the default engine's prompt; this engine renders its own and keeps the session transcript.
        if (
            os.environ.get("HARNESS_PATIENT_PROMPT", "legacy") != "legacy"
            or os.environ.get("HARNESS_PATIENT_TRANSCRIPT", "eval") != "eval"
        ):
            raise ValueError(
                f"{ENGINE} ignores HARNESS_PATIENT_PROMPT/HARNESS_PATIENT_TRANSCRIPT; "
                "leave them unset (legacy/eval)"
            )
        from harness_rl.patient_sim.v2_tuned import PatientEnvV2

        recaps = [h.get("session_summary_abstract") for h in course_state.history_list]
        if any(not isinstance(text, str) or not text.strip() for text in recaps):
            raise ValueError(f"{ENGINE}: every prior session needs a session_summary_abstract")
        self.max_turns = max_turns
        self.farewell_detection = farewell_detection
        self.core = PatientEnvV2(
            copy.deepcopy(persona.client_info),
            client=client or config.patient_client(),
            model=config.PATIENT_MODEL,
            temperature=TEMPERATURE,
            max_turns=max_turns,
            session_index=course_state.session_index,
            history_recaps=recaps,
            homework=list(course_state.homework_assigned),
            enable_thinking=False,
        )
        # The course start replaces the profile baseline; plasticity stays the profile's.
        for key in STATE_KEYS:
            setattr(self.core.state, key, persona.patient_start[key])
        self.core._init_snapshot = self.core.state.outcome_dict()
        self.state = _StateView(self.core)

    def reset_silent(self) -> None:
        """The counselor opens; the session already starts from the course state."""
        if self.core.turn or self.core.transcript:
            raise RuntimeError(f"{ENGINE}: a patient session cannot be restarted")

    def step(self, counselor_spoken: str) -> StepResult:
        reply = self.core.step(counselor_spoken)
        result = StepResult(
            patient_utterance=reply.patient_utterance,
            truth_emotion="",
            state=self.state,  # type: ignore[arg-type]  # same reads as PatientState
        )
        if self.core.turn >= self.max_turns:
            result.done, result.done_reason = True, "turn_cap"
        elif self.farewell_detection and reply.should_end_session:
            result.done, result.done_reason = True, "patient_farewell"
        return result

    def apply_extracted(self, data: dict) -> str:
        """Keep the extractor's emotion and crisis; the engine owns every numeric dimension."""
        crisis = normalize_crisis(data.get("crisis"))
        if crisis:
            self.state.crisis_flags.append(crisis)
        return normalize_emotion(str(data.get("emotion", ""))) or ""
