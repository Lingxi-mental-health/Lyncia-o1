"""Immutable, source-bound existing-history snapshot for single-session C6."""

import copy
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


VERSION = "r18-history-v2-existing"


def prepare_history(state):
    """Freeze existing annotations verbatim; no model calls or rewriting."""
    if state.session_index < 2 or not state.history_list:
        raise ValueError("C6 input requires prior history")
    if len(state.history_list) != state.session_index - 1:
        raise ValueError("history must cover exactly the preceding sessions")
    if any(not h["session_summary_abstract"].strip() for h in state.history_list):
        raise ValueError("blank preceding history summary")
    return dict(
        version=VERSION,
        source_kind="existing_annotation_history",
        source_state_sha256=digest(state.to_dict()),
        history_list=copy.deepcopy(state.history_list),
        frozen_goals=copy.deepcopy(state.session_focus),
        homework_assigned=copy.deepcopy(state.homework_assigned),
    )


def apply_frozen_history(state, metadata):
    path = Path(metadata["r18_history_ref"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["r18_history_sha256"]:
        raise ValueError("R18 history cache changed")
    data = json.loads(raw)
    if data.get("version") != VERSION or data.get("source_kind") != "existing_annotation_history":
        raise ValueError("R18 requires existing-history snapshot v2")
    if data["history_list"] != state.history_list:
        raise ValueError("R18 history must equal existing annotations verbatim")
    prepare_history(state)  # validate coverage and nonblank summaries
    if data["source_state_sha256"] != digest(state.to_dict()):
        raise ValueError("R18 history belongs to another state")
    if (
        data["frozen_goals"] != state.session_focus
        or data["homework_assigned"] != state.homework_assigned
    ):
        raise ValueError("R18 goals/homework changed")
    result = copy.deepcopy(state)
    result.history_list = data["history_list"]
    if not result.history_list or len(result.history_list) >= result.session_index:
        raise ValueError("invalid preceding history")
    return result.validate()
