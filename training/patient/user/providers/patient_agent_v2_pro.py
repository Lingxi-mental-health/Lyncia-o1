"""Source-bound v2_pro training adapter; reuse the frozen-session protocol."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from user.patient_env.v2_pro.env import PatientEnvV2Pro
from user.patient_env.v2_pro.persona import persona_from_case
from user.providers import patient_agent_v2_tuned as tuned
from user.providers.patient_v2_inputs import digest

COMPONENT_ID = "patient_agent_v2_pro"
FACTORY = "user.providers.patient_agent_v2_pro:create_environment"


def source_identity() -> str:
    """Bind both native implementations and all shared training adapter dependencies."""
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__), *sorted((root / "user/patient_env/v2_pro").rglob("*.py"))]
    return digest({"shared_source": tuned.source_identity(), "pro_source": {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})


class PatientAgentV2Pro(tuned.PatientAgentV2Tuned):
    """One independent native v2_pro environment per frozen training trajectory."""
    component_id = COMPONENT_ID

    @staticmethod
    def source_identity() -> str:
        return source_identity()

    def _create_native(self, projected: Dict[str, Any], background: Dict[str, Any], **kwargs: Any) -> PatientEnvV2Pro:
        info = copy.deepcopy(background["client_info"])
        modality = background["modality"]
        for key, value in background.get("theory", {}).get(modality, {}).items():
            if key in info and info[key] != value:
                raise ValueError("v2_pro client_info conflicts with selected theory: " + key)
            info[key] = copy.deepcopy(value)
        # Difficulty is training metadata, not a native PsychEval prompt field.
        info.pop("difficulty", None)
        info.get("static_traits", {}).pop("difficulty", None)
        self._pro_persona = persona_from_case("training", modality, info, projected["difficulty"])
        return PatientEnvV2Pro(self._pro_persona, **kwargs)

    def _effective_profile_hash(self, background: Dict[str, Any]) -> str:
        return digest(self._pro_persona)

    def reset(self) -> None:
        raise ValueError("patient_agent_v2_pro requires counselor-first sessions")


def create_environment(persona: Any, *, max_turns: int, client: Any = None, course_state: Any = None,
                       patient_context: Optional[Mapping[str, Any]] = None, **compatibility: Any) -> PatientAgentV2Pro:
    if set(compatibility) - {"farewell_detection", "prompt_mode", "extract_state"}:
        raise ValueError("unsupported environment constructor arguments")
    config = json.loads(os.environ.get("HARNESS_PATIENT_CONFIG", "{}"))
    return PatientAgentV2Pro(persona, course_state=course_state, max_turns=max_turns, client=client,
                            patient_context=patient_context, config=config)


def validate_environment(environ: Mapping[str, str]) -> None:
    tuned.validate_environment(environ)


def op_init_environment(payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]) -> Dict[str, Any]:
    result = tuned.op_init_environment(payload, context, request)
    identity = source_identity()
    result["environment"].update(HARNESS_PATIENT_FACTORY=FACTORY, HARNESS_PATIENT_SOURCE_SHA256=identity,
                                 HARNESS_PATIENT_PROMPT="v2_pro")
    result["identity"] = {"component_id": COMPONENT_ID, "source_sha256": identity}
    return result


HANDLERS = {"init_environment": op_init_environment}
