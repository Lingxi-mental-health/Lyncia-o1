"""relax_harness: identity and consistency of the Harness agentic process (training_harness role).

Runs with cwd = this repository. It never imports the agent modules: ``validate`` checks
that the Relax agentic entry and the counselor prompt templates exist, hashes them, and
repeats the native launch guard of ``harness_rl.agent.relax_app`` (the emotion closed
set baked into ``prompts/counsel/<modality>/system_ours.jinja2`` must match the
``HARNESS_EMOTION_SET`` the parser will use). ``execute``/``reconcile`` are not offered:
the harness runs inside the native Relax job, not as a workspace process. ``environment``
turns the same configuration into the ``HARNESS_*`` settings the launched agent reads.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict

from harness_rl.workspace.port import BackendFailure, Handler, WorkspacePort

COMPONENT_ID = "relax_harness"
AGENT_FILES = (
    "harness_rl/agent/relax_app.py",
    "harness_rl/agent/episode.py",
    "harness_rl/agent/r16_course.py",
)
MODALITIES = ("cbt", "pdt", "pmt", "bt", "het")
# Configuration key -> environment variable read by the agent (closed_sets / relax_app).
ENVIRONMENT = {"emotion_set": "HARNESS_EMOTION_SET", "prompt_version": "HARNESS_PROMPT_VERSION"}


def _root() -> Path:
    root = Path(os.environ.get("RELAX_HARNESS_ROOT") or os.getcwd()).resolve()
    if not (root / "harness_rl/agent/relax_app.py").is_file():
        raise BackendFailure(
            "native_root",
            "relax_harness: cwd must be the harness repository (harness_rl/agent/relax_app.py missing)",
        )
    return root


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(
    payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]
) -> Dict[str, Any]:
    root = _root()
    config = {
        **(payload.get("component_config") or {}),
        **((payload.get("config") or {}).get("training_harness") or {}),
    }
    emotion_set = str(config.get("emotion_set") or os.environ.get("HARNESS_EMOTION_SET") or "v0")
    agent = {}
    for relative in AGENT_FILES:
        path = root / relative
        if not path.is_file():
            raise BackendFailure(
                "native_missing", f"relax_harness: {relative} is missing from the harness checkout"
            )
        agent[relative] = _sha256(path)
    templates: Dict[str, Dict[str, Any]] = {}
    for modality in MODALITIES:
        path = root / "prompts" / "counsel" / modality / "system_ours.jinja2"
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        templates[modality] = {"sha256": _sha256(path), "has_intensity": "<intensity>" in text}
    if "cbt" not in templates:
        raise BackendFailure(
            "template_missing", "relax_harness: prompts/counsel/cbt/system_ours.jinja2 is missing"
        )
    wants_intensity = emotion_set == "v2"
    mismatched = [m for m, t in templates.items() if t["has_intensity"] != wants_intensity]
    if mismatched:
        raise BackendFailure(
            "template_emotion_mismatch",
            f"relax_harness: HARNESS_EMOTION_SET={emotion_set!r} but templates {mismatched} "
            f"{'lack' if wants_intensity else 'carry'} <intensity>; regenerate with bin/sync_ours_templates.py",
        )
    return {
        "validated": True,
        "agent_entry": "harness_rl.agent.relax_app",
        "agent_files": agent,
        "templates": templates,
        "emotion_set": emotion_set,
        "patient_prompt_sha256": _sha256(root / "prompts/patient/dialogue.jinja2")
        if (root / "prompts/patient/dialogue.jinja2").is_file()
        else None,
    }


def environment(config: Dict[str, Any]) -> Dict[str, str]:
    """Launch settings of a bound harness configuration, after the same template guard as ``validate``."""
    unsupported = sorted(set(config) - set(ENVIRONMENT))
    if unsupported:
        raise BackendFailure(
            "role_binding_unsupported",
            f"relax_harness: {unsupported} have no native launch setting; "
            f"supported keys: {sorted(ENVIRONMENT)}",
        )
    validate({"config": {"training_harness": config}}, {}, {})
    return {ENVIRONMENT[key]: str(value) for key, value in config.items() if value is not None}


def operations(port: WorkspacePort) -> Dict[str, Handler]:
    """``relax_harness`` handlers by operation name; the port is unused (no workspace contract needed)."""
    return {"validate": validate}
