"""Validated, patient-only projections of frozen training inputs; no model calls."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

DIMENSIONS = ("alliance", "resistance", "emotion_negativity", "insight", "distortion")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def project_persona(persona: Any, default_difficulty: str) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Separate numeric initialization inputs from original school-specific prompt facts."""
    info = copy.deepcopy(persona.client_info)
    raw = copy.deepcopy(persona.raw)
    if not isinstance(info, dict) or not info:
        raise ValueError("patient requires a complete client_info profile")
    traits = info.get("static_traits", info)
    if not isinstance(traits, dict):
        raise ValueError("patient static_traits must be an object")
    # This private view feeds numeric initialization only; it is never rendered.
    projected = {key: copy.deepcopy(info.get(key, traits.get(key)))
                 for key in ("medical_history", "growth_experiences", "core_beliefs", "distortion_types")
                 if key in info or key in traits}
    difficulty = info.get("difficulty", traits.get("difficulty"))
    source = "profile" if difficulty is not None else "config_default"
    projected["difficulty"] = default_difficulty if difficulty is None else difficulty
    if projected["difficulty"] not in ("easy", "medium", "hard"):
        raise ValueError("patient difficulty must be easy, medium or hard")
    for key in ("growth_experiences", "core_beliefs", "distortion_types"):
        value = projected.get(key, [])
        if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
            raise ValueError("patient " + key + " must be a list of strings")
    if not isinstance(projected.get("medical_history", ""), str):
        raise ValueError("patient medical_history must be text")
    background = {"modality": persona.therapy, "client_info": info}
    theory = raw.get("theory") if isinstance(raw, dict) else None
    selected = theory.get(persona.therapy) if isinstance(theory, dict) else None
    if isinstance(selected, dict):
        # Some loaders retain the same fields both inline and under theory.
        # Only omit exact duplicates; conflicting originals remain visible.
        additional = {k: v for k, v in selected.items() if k not in info or info[k] != v}
        if additional:
            background["theory"] = {persona.therapy: additional}
    digest(background)  # reject non-JSON/NaN before requests
    return projected, background, source


def session_memory(state: Any) -> Tuple[int, list, list]:
    index = state.session_index
    if type(index) is not int or index < 1:
        raise ValueError("patient session_index must be a positive integer")
    if not isinstance(state.history_list, list) or len(state.history_list) != index - 1:
        raise ValueError("patient history must contain exactly the preceding sessions")
    recaps = []
    for row in state.history_list:
        summary = row.get("session_summary_abstract") if isinstance(row, dict) else None
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("patient history summary missing")
        recaps.append(summary)
    homework = state.homework_assigned
    if not isinstance(homework, list) or any(not isinstance(x, str) for x in homework):
        raise ValueError("patient homework must be a list of strings")
    if index == 1 and homework:
        raise ValueError("first session cannot contain previous homework")
    return index, recaps, list(homework)


def initial_snapshot(state: Any, context: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Read only patient_init_by_session[k], never the course's final carryover."""
    if not context:
        return None
    if not isinstance(context.get("state_root"), str) or not Path(context["state_root"]).is_absolute():
        raise ValueError("patient state root must be absolute")
    root = Path(context["state_root"]).resolve()
    ref = context["state_ref"]
    if not isinstance(ref, str) or Path(ref).is_absolute():
        raise ValueError("patient state_ref must be relative")
    path = (root / ref).resolve()
    if root not in path.parents:
        raise ValueError("patient state_ref escapes state root")
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored.get("case_id") != state.case_id or stored.get("session_index") != state.session_index:
        raise ValueError("patient state identity mismatch")
    trace = (path.parent / "course_trace.json").resolve()
    if root not in trace.parents:
        raise ValueError("patient trace escapes state root")
    if not trace.exists():
        return None
    data = json.loads(trace.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("patient trace must be an object")
    snapshots = data.get("patient_init_by_session", {})
    if not isinstance(snapshots, dict):
        raise ValueError("patient snapshots must be an object")
    key = str(state.session_index)
    if key not in snapshots:
        return None
    snapshot = snapshots[key]
    if not isinstance(snapshot, dict) or not set(DIMENSIONS) <= set(snapshot):
        raise ValueError("patient snapshot must contain all five dimensions")
    allowed = {*DIMENSIONS, "plasticity", "ema_lambda", "update_rule"}
    if set(snapshot) - allowed:
        raise ValueError("patient snapshot has unsupported fields")
    for field, value in snapshot.items():
        if field == "update_rule":
            if value != "logit":
                raise ValueError("patient snapshot update rule differs from v2_tuned")
            continue
        upper = 100 if field in DIMENSIONS else 1 if field == "ema_lambda" else 10
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper:
            raise ValueError("invalid numeric patient snapshot")
    return dict(snapshot)
