"""Course-state loading + annotated-case bridging (session-slice sampling).

A course state is the eval 5-tuple for session k of a case, precomputed
offline (bin/build_course_states.py) and referenced from RL prompt rows by
`state_ref`. Determinism of the state FILE is the byte-identity anchor for
GSPO groups: every group member loads the same bytes.

Leakage rule: the sibling `truth.json` (global_plan stage truth, annotated
suggest_skills) is reward-side only — `load_state` cannot read it; use
`load_truth` explicitly from reward code.
"""

from __future__ import annotations

import json
from pathlib import Path

from harness_rl import config
from harness_rl.util.atomic_io import contained_path
from harness_rl.data.persona_pool import Persona
from harness_rl.orchestra.schemas import CourseState

STATES_ROOT = config.REPO_ROOT / "artifacts" / "course_states"


def state_path(source: str, case_id: str, k: int, root: Path | None = None) -> Path:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("Session index must be a positive integer")
    for part in (source, case_id):
        if not isinstance(part, str) or not part or Path(part).name != part or part in {".", ".."}:
            raise ValueError("Invalid course path segment")
    return contained_path(root or STATES_ROOT, f"{source}/{case_id}/s{k}.json")


def load_state(state_ref: str, root: Path | None = None) -> CourseState:
    """state_ref is relative to artifacts/, e.g.
    "course_states/annotations/cbt_115/s3.json"."""
    fp = contained_path(root or config.REPO_ROOT / "artifacts", state_ref)
    return CourseState.from_dict(json.loads(fp.read_text(encoding="utf-8")))


def load_truth(state_ref: str, root: Path | None = None) -> dict:
    """Reward-side ONLY (stage_appropriateness etc.). Never feed into any
    prompt the policy sees."""
    fp = contained_path(root or config.REPO_ROOT / "artifacts", state_ref)
    base = (root or config.REPO_ROOT / "artifacts").resolve()
    tp = contained_path(base, str((fp.parent / "truth.json").relative_to(base)))
    if not tp.is_file():
        return {}
    return json.loads(tp.read_text(encoding="utf-8"))


def persona_for_case(case: dict, therapy: str, case_id: str) -> Persona:
    """Bridge an annotated PsychEval case to the patient-env Persona.

    The PATIENT gets the full ground-truth client_info; the policy only ever
    sees the evolving obtain_client_info from the course state (empty at k=1)
    — persona discovery stays part of the task.

    r13: `client_info` now actually reaches the patient prompt. Until then the
    four flat fields below were all it rendered, so "the patient gets the full
    ground truth" was true of this function and false of the prompt."""
    info = case.get("client_info", {})
    growth = info.get("growth_experiences") or []
    if isinstance(growth, list):
        growth = ";".join(str(g) for g in growth)
    return Persona(
        persona_id=case_id,
        therapy=therapy,
        split="annot",
        main_problem=str(info.get("main_problem", "")),
        topic=str(info.get("topic", "")),
        core_demands=str(info.get("core_demands", "")),
        growth_experiences=str(growth),
        raw={"basic_info": info, "client_id": case.get("client_id", case_id)},
        client_info=info,
    )


def load_annotated_case(therapy: str, stem: str, data_dir: Path | None = None) -> dict:
    if therapy not in {"bt", "cbt", "het", "pdt", "pmt"}:
        raise ValueError("Unsupported annotated-case therapy")
    fp = contained_path(data_dir or config.PSYCHEVAL_DATA_DIR, f"{therapy}/{stem}.json")
    return json.loads(fp.read_text(encoding="utf-8"))
