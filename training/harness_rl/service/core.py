"""Shared service transitions, independent of either application's routes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import httpx
from fastapi import HTTPException

from harness_rl.orchestra.schemas import CourseState, validate_profile, validate_summary


class TranscriptTurn(Protocol):
    speaker: str
    text: str


def pair_turns(transcript: Sequence[TranscriptTurn]) -> list[tuple[str, str]]:
    """Preserve caller chronology for the native archival roles."""
    turns: list[tuple[str, str]] = []
    for turn in transcript:
        if turn.speaker == "counselor":
            turns.append((turn.text, ""))
        elif turns and not turns[-1][1]:
            turns[-1] = (turns[-1][0], turn.text)
        else:
            turns.append(("", turn.text))
    return turns


def parse_state(data: dict) -> CourseState:
    """Classify invalid caller state before invoking an upstream role."""
    try:
        for name in ("history_list", "session_focus", "homework_assigned", "suggested_skills"):
            if name in data and not isinstance(data[name], list):
                raise ValueError("Expected list")
        for name in ("obtain_client_info", "extra"):
            if name in data and not isinstance(data[name], dict):
                raise ValueError("Expected object")
        if type(data.get("session_index")) is not int:
            raise ValueError("Expected integer session_index")
        return CourseState.from_dict(data)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise HTTPException(422, "Invalid course state") from exc


def call_role(
    role: Callable[..., dict], turns: list[tuple[str, str]], *, chat: Callable, **kwargs: Any
) -> dict:
    """Retain transport classification across native role retry wrappers.

    An inference failure is remembered per operation so native JSON-repair or
    retry loops cannot issue more requests after a transport failure.
    """
    failure: Exception | None = None

    def observed_chat(messages: list[dict]) -> str:
        nonlocal failure
        if failure is not None:
            raise failure
        try:
            return chat(messages)
        except (httpx.HTTPError, HTTPException) as exc:
            failure = exc
            raise

    try:
        return role(turns, chat=observed_chat, no_fabrication=True, max_retries=1, **kwargs)
    except (httpx.HTTPError, HTTPException, ValueError, TypeError, KeyError, RuntimeError) as exc:
        cause = failure or exc
        if isinstance(cause, HTTPException):
            raise HTTPException(cause.status_code, cause.detail) from exc
        if isinstance(cause, httpx.TimeoutException):
            raise HTTPException(504, "Archive inference timed out") from exc
        raise HTTPException(502, "Archive inference returned an invalid response") from exc


def archive_transition(
    state: CourseState,
    turns: list[tuple[str, str]],
    *,
    chat: Callable,
    summarize: Callable,
    profile_update: Callable,
    provenance: str,
) -> tuple[CourseState, dict, dict]:
    """Compute and validate a complete next state before storage is touched."""
    summary = call_role(
        summarize,
        turns,
        chat=chat,
        modality=state.modality,
        stage=state.stage,
        client_info=state.obtain_client_info,
        session_focus=state.session_focus,
        history_list=state.history_list,
    )
    profile = call_role(
        profile_update,
        turns,
        chat=chat,
        modality=state.modality,
        client_info=state.obtain_client_info,
    )
    try:
        validate_summary(summary, state.modality)
        validate_profile(profile)
        plan = summary["next_session_plan"]
        next_state = CourseState(
            case_id=state.case_id,
            modality=state.modality,
            session_index=state.session_index + 1,
            stage=plan.get("next_session_stage") or state.stage,
            session_focus=list(plan.get("next_session_focus") or state.session_focus),
            history_list=state.history_list + [summary],
            obtain_client_info=profile,
            homework_assigned=list(summary.get("homework") or []),
            suggested_skills=state.suggested_skills,
            provenance=provenance,
            template_version=state.template_version,
            extra=dict(state.extra),
        ).validate()
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise HTTPException(502, "Archive inference returned an invalid transition") from exc
    return next_state, summary, profile
