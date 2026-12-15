"""Stateless authenticated facade over a verified native harness deployment."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from harness_rl.orchestra.renderer import render_counselor_system
from harness_rl.orchestra.roles import summarize_session, update_profile
from harness_rl.orchestra.schemas import CourseState
from harness_rl.service.core import archive_transition, pair_turns, parse_state
from harness_rl.service.identity import source_digest as deployment_digest, verified_revision
from harness_rl.service.inference import archive_chat
from harness_rl.service.security import ServiceBoundary, authorize as authorize

app = FastAPI(title="Stateless product harness", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(ServiceBoundary)
PROFILE = "r16-atomic-product"


def source_digest() -> str:
    return deployment_digest(Path(__file__).resolve().parents[2])


def identity() -> dict[str, str]:
    revision = os.environ.get("HARNESS_PRODUCT_SOURCE_REVISION", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise HTTPException(503, "Frozen harness source revision must be configured")
    if revision != verified_revision(Path(__file__).resolve().parents[2]):
        raise HTTPException(503, "Configured harness revision does not match deployment")
    return {"profile": PROFILE, "source_revision": revision, "digest": source_digest()}


class RenderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    identity: dict[str, str]
    state: dict | None = None
    case_id: str = Field(default="", max_length=200)
    modality: Literal["bt", "cbt", "het", "pdt", "pmt"] = "cbt"
    suggested_skills: list[dict] = Field(default_factory=list)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    speaker: Literal["client", "counselor"]
    text: str = Field(min_length=1, max_length=131072)


class ArchiveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    identity: dict[str, str]
    state: dict
    transcript: list[Turn] = Field(min_length=1, max_length=2000)


def check_identity(expected: dict[str, str]) -> None:
    if expected != identity():
        raise HTTPException(409, "Frozen harness identity mismatch")


@app.get("/product/identity")
def product_identity() -> dict:
    return {"protocol_version": 1, **identity(), "cancel_archive": False}


@app.post("/product/render")
def render(body: RenderInput) -> dict:
    check_identity(body.identity)
    state = (
        parse_state(body.state)
        if body.state is not None
        else CourseState(
            case_id=body.case_id,
            modality=body.modality,
            session_index=1,
            suggested_skills=body.suggested_skills,
        )
    )
    try:
        state.validate()
        return {
            "state": state.to_dict(),
            "rendered_system": render_counselor_system(state),
            "opener": f"这是第{state.session_index}次会话",
            "counselor_speaks_first": True,
        }
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise HTTPException(422, "Invalid course state") from exc


@app.post("/product/archive")
def archive(body: ArchiveInput) -> dict:
    check_identity(body.identity)
    if os.environ.get(
        "HARNESS_ARCHIVE_DEDICATED_CAPACITY", ""
    ).lower() != "true" or not os.environ.get("HARNESS_CHAT_BASE_URL"):
        raise HTTPException(
            503, "Dedicated archive inference deployment must be explicitly configured"
        )
    state = parse_state(body.state)
    next_state, summary, profile = archive_transition(
        state,
        pair_turns(body.transcript),
        chat=archive_chat,
        summarize=summarize_session,
        profile_update=update_profile,
        provenance="product",
    )
    return {"next_state": next_state.to_dict(), "summary": summary, "profile": profile}
