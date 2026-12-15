"""Authenticated course API over the native training renderer and archive roles.

Storage uses atomic course snapshots; legacy course files migrate on mutation.
Set HARNESS_PRODUCT_SECRET and an explicit HARNESS_CHAT_BASE_URL for archival.
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from harness_rl import config
from harness_rl.env.outer_harness import COUNSELOR_SYSTEM, HarnessBlock
from harness_rl.orchestra.renderer import render_counselor_system
from harness_rl.orchestra.roles import summarize_session, update_profile
from harness_rl.orchestra.schemas import (
    DEFAULT_SESSION_FOCUS,
    INITIAL_STAGE,
    STAGE_TO_MACRO,
    CourseState,
)
from harness_rl.schema.closed_sets import EMOTIONS, SKILLS
from harness_rl.service.core import archive_transition, call_role, pair_turns
from harness_rl.service.inference import archive_chat as _demo_chat
from harness_rl.service.security import ServiceBoundary
from harness_rl.service.storage import COURSE_ID_PATTERN, Course, CourseSnapshot, CourseStore

log = logging.getLogger("harness.service")
COURSES_ROOT = Path(
    os.environ.get("HARNESS_COURSES_DIR", str(config.REPO_ROOT / "artifacts" / "harness_courses"))
)
DEFAULT_PROMPT_VERSION = os.environ.get("HARNESS_PROMPT_VERSION", "v0")


def _store() -> CourseStore:
    return CourseStore(COURSES_ROOT)


def render_v0_system(st: CourseState) -> str:
    """The r8-era system message, built from the SAME training-repo pieces
    (COUNSELOR_SYSTEM + HarnessBlock.render). Course context that v0 training
    left empty (dossier, homework) rides the block's own optional fields —
    same line formats, just filled."""
    dossier = st.obtain_client_info or {}
    parts = []
    if st.session_index > 1:
        parts.append(f"这是第{st.session_index}次会话")
    # intake basics (demo preload / later extraction) — same keys the v1
    # template's 基本信息 block reads (static_traits.name/gender/age).
    traits = dossier.get("static_traits") or {}
    basic = "、".join(str(traits[k]) for k in ("name", "gender", "age") if traits.get(k))
    if basic:
        parts.append(f"来访者:{basic}")
    for key, label in (("main_problem", "主诉"), ("topic", "主题"), ("core_demands", "核心诉求")):
        v = dossier.get(key)
        if v:
            parts.append(f"{label}:{v}")
    if st.history_list:
        parts.append(
            "上次会话:" + str(st.history_list[-1].get("session_summary_abstract", ""))[:120]
        )
    block = HarnessBlock(
        macro_stage=STAGE_TO_MACRO.get(st.stage, "conceptualization"),
        session_goals=[g[:60] for g in st.session_focus[:4]],
        homework_assigned="；".join(st.homework_assigned),
        homework_review="",
        memory_summary="；".join(parts),
    )
    sys0 = COUNSELOR_SYSTEM.format(emotions="、".join(EMOTIONS), skills=", ".join(SKILLS))
    return sys0 + "\n\n" + block.render()


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CourseCreate(InputModel):
    modality: Literal["bt", "cbt", "het", "pdt", "pmt"] = "cbt"
    case_id: str = Field(default="", max_length=200)
    client_info: dict[str, Any] | None = None
    suggested_skills: list[dict] = Field(default_factory=list, max_length=1000)
    prompt_version: Literal["", "v0", "v1"] = ""
    client_name: str = Field(default="", max_length=200)
    user_id: str = Field(default="", max_length=200)


class SessionStartReq(InputModel):
    course_id: str = Field(pattern=COURSE_ID_PATTERN)


class Turn(InputModel):
    speaker: Literal["counselor", "client"]
    text: str = Field(min_length=1, max_length=131072)


class SessionFinishReq(SessionStartReq):
    session_index: int = Field(ge=1, le=9999, strict=True)
    transcript: list[Turn] = Field(min_length=1, max_length=2000)


app = FastAPI(title="counselor harness service", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(ServiceBoundary)


@app.get("/harness/health")
def health() -> dict:
    return {"ok": True}


@app.post("/harness/course")
def create_course(req: CourseCreate) -> dict:
    course = Course(
        course_id=uuid.uuid4().hex[:12],
        modality=req.modality,
        case_id=req.case_id or "demo",
        prompt_version=req.prompt_version,
        client_name=req.client_name.strip(),
        user_id=(req.user_id or req.client_name).strip(),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    state = CourseState(
        case_id=course.case_id,
        modality=course.modality,
        session_index=1,
        stage=INITIAL_STAGE,
        session_focus=list(DEFAULT_SESSION_FOCUS),
        suggested_skills=req.suggested_skills,
    )
    if req.client_info:
        state.obtain_client_info = req.client_info
        state.extra["demo_preloaded_profile"] = True
    try:
        if not isinstance(state.obtain_client_info.get("static_traits", {}), dict):
            raise ValueError("Invalid intake profile")
        replace(state, obtain_client_info={}).validate()
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise HTTPException(422, "Invalid course intake") from exc
    if (course.prompt_version or DEFAULT_PROMPT_VERSION) == "v1":
        try:
            render_counselor_system(state)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(422, "Session candidates are required for the v1 prompt") from exc
    store = _store()
    with store.locked(course.course_id):
        store.save(CourseSnapshot(course, {"1": state.to_dict()}))
    log.info("course %s created", course.course_id)
    return {
        "course_id": course.course_id,
        "session_index": 1,
        "user_id": course.user_id,
        "client_name": course.client_name,
    }


def _course_brief(course: Course) -> dict:
    return {
        "course_id": course.course_id,
        "modality": course.modality,
        "user_id": course.user_id,
        "client_name": course.client_name,
        "prompt_version": course.prompt_version,
        "created_at": course.created_at,
        "next_session_index": course.next_session_index,
        "finished_sessions": course.created_sessions,
    }


def _session_rows(snapshot: CourseSnapshot) -> list[dict]:
    history = snapshot.state(snapshot.course.next_session_index).history_list
    return [
        {
            "session_index": index,
            "turns": len(snapshot.transcripts.get(str(index), [])),
            "stage": history[index - 1].get("session_stage", ""),
            "summary_abstract": history[index - 1].get("session_summary_abstract", ""),
        }
        for index in snapshot.course.created_sessions
    ]


@app.get("/harness/courses")
def list_courses() -> dict:
    store = _store()
    courses = []
    for course_id in store.identifiers():
        with store.locked(course_id):
            try:
                courses.append(_course_brief(store.load(course_id).course))
            except HTTPException as exc:
                if exc.status_code != 404:
                    raise
    courses.sort(key=lambda course: course["created_at"], reverse=True)
    return {"courses": courses}


@app.get("/harness/course/{course_id}")
def get_course(course_id: str) -> dict:
    store = _store()
    with store.locked(course_id):
        snapshot = store.load(course_id)
        return {
            **_course_brief(snapshot.course),
            "sessions": _session_rows(snapshot),
            "state": snapshot.state(snapshot.course.next_session_index).to_dict(),
        }


@app.delete("/harness/course/{course_id}")
def delete_course(course_id: str) -> dict:
    store = _store()
    with store.locked(course_id):
        store.delete(course_id)
    return {"deleted": course_id}


@app.delete("/harness/course/{course_id}/session/{k}")
def delete_session(course_id: str, k: int) -> dict:
    """Atomically restore the course to just before a completed session."""
    store = _store()
    with store.locked(course_id):
        snapshot = store.load(course_id)
        if k not in snapshot.course.created_sessions:
            raise HTTPException(409, "Session is not a finished session of this course")
        snapshot.states = {
            index: state for index, state in snapshot.states.items() if int(index) <= k
        }
        snapshot.transcripts = {
            index: turns for index, turns in snapshot.transcripts.items() if int(index) < k
        }
        snapshot.course.created_sessions = list(range(1, k))
        snapshot.course.next_session_index = k
        store.save(snapshot)
        return {**_course_brief(snapshot.course), "sessions": _session_rows(snapshot)}


@app.post("/harness/session/start")
def session_start(req: SessionStartReq) -> dict:
    store = _store()
    with store.locked(req.course_id):
        snapshot = store.load(req.course_id)
        course = snapshot.course
        state = snapshot.state(course.next_session_index)
        version = course.prompt_version or DEFAULT_PROMPT_VERSION
        if version not in ("v0", "v1"):
            raise HTTPException(503, "Invalid configured prompt version")
        try:
            system = render_v0_system(state) if version == "v0" else render_counselor_system(state)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(
                409, "Stored course cannot render with the configured protocol"
            ) from exc
        return {
            "course_id": course.course_id,
            "session_index": state.session_index,
            "prompt_version": version,
            "opener": "" if version == "v0" else f"这是第{state.session_index}次会话",
            "counselor_speaks_first": version == "v1",
            "system_text": system,
            "stage": state.stage,
            "session_focus": state.session_focus,
            "client_info": state.obtain_client_info,
            "history_list": state.history_list,
            "homework_assigned": state.homework_assigned,
        }


@app.post("/harness/session/analyze")
def session_analyze(req: SessionFinishReq) -> dict:
    store = _store()
    with store.locked(req.course_id):
        snapshot = store.load(req.course_id)
        snapshot.require_next(req.session_index)
        state = snapshot.state(req.session_index)
        profile = call_role(
            update_profile,
            pair_turns(req.transcript),
            chat=_demo_chat,
            modality=state.modality,
            client_info=state.obtain_client_info,
            facts_only=True,
        )
    return {"course_id": req.course_id, "session_index": req.session_index, "profile": profile}


@app.post("/harness/session/finish")
def session_finish(req: SessionFinishReq) -> dict:
    store = _store()
    with store.locked(req.course_id):
        snapshot = store.load(req.course_id)
        snapshot.require_next(req.session_index)
        next_state, summary, profile = archive_transition(
            snapshot.state(req.session_index),
            pair_turns(req.transcript),
            chat=_demo_chat,
            summarize=summarize_session,
            profile_update=update_profile,
            provenance="demo",
        )
        snapshot.states[str(next_state.session_index)] = next_state.to_dict()
        snapshot.transcripts[str(req.session_index)] = [
            turn.model_dump() for turn in req.transcript
        ]
        snapshot.course.created_sessions.append(req.session_index)
        snapshot.course.next_session_index = next_state.session_index
        store.save(snapshot)
    return {
        "course_id": req.course_id,
        "session_index": req.session_index,
        "summary": summary,
        "profile": profile,
        "next_session_index": next_state.session_index,
    }
