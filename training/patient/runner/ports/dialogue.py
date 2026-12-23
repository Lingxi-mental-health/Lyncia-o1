"""Role ports (architecture v0.2 §4.2): dialogue data classes, agent protocols and native stream builders.

``DialogueAgent.open/respond/close`` is the only shape the runtime knows. Each native
patient or counselor service is wrapped by a process adapter that translates this
port into its own API. Two stream builders keep the legacy practice API
(``data: [DONE]`` terminal) and the platform platform (``done``/``session_end`` events)
strictly apart: a token without the right terminal frame is never success, and a
frame of the other protocol is never accepted. Private planning and state never
enter a ``PublicTurn``; they go to restricted audit files referenced by ``audit_ref``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol, Tuple

from runner.contracts import ContractError, public_text

JsonObject = Dict[str, Any]
PUBLIC_ROLES = ("counselor", "client")
END_REASONS = ("counselor_end", "patient_farewell", "turn_cap", "context_budget", "crisis_stop", "service_error")
OPEN, RESPOND, CLOSE = "open", "respond", "close"


class DialogueError(ValueError):
    """A dialogue value or native stream violates the port contract."""


class StreamError(DialogueError):
    """The native stream reported a failure or ended without its terminal frame."""


class StreamUnknown(StreamError):
    """The connection dropped after the native side may have recorded state."""


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DialogueError(f"{where}: expected nonblank text")
    return value


@dataclass(frozen=True)
class SessionContext:
    run_id: str
    case_id: str
    course_id: str
    session_index: int  # 0-based, as in counselor.public/v1
    request_id: str

    def __post_init__(self) -> None:
        for key in ("run_id", "case_id", "course_id", "request_id"):
            _text(getattr(self, key), f"session.{key}")
        if type(self.session_index) is not int or self.session_index < 0:
            raise DialogueError("session.session_index: expected integer >= 0")

    @classmethod
    def from_json(cls, data: Any) -> "SessionContext":
        if not isinstance(data, dict) or set(data) != {"run_id", "case_id", "course_id", "session_index", "request_id"}:
            raise DialogueError("session context: expected run_id/case_id/course_id/session_index/request_id")
        return cls(**data)

    def to_json(self) -> JsonObject:
        return asdict(self)


@dataclass(frozen=True)
class SessionHandle:
    id: str  # opaque local reference; native ids live in restricted state

    def __post_init__(self) -> None:
        _text(self.id, "handle.id")

    @classmethod
    def from_json(cls, data: Any) -> "SessionHandle":
        if not isinstance(data, dict) or set(data) != {"id"}:
            raise DialogueError("handle: expected {id}")
        return cls(**data)

    def to_json(self) -> JsonObject:
        return asdict(self)


@dataclass(frozen=True)
class PublicTurn:
    role: str
    content: str
    turn_index: int

    def __post_init__(self) -> None:
        if self.role not in PUBLIC_ROLES:
            raise DialogueError(f"turn.role: expected counselor|client, got {self.role!r}")
        try:
            public_text(self.content, "turn.content")
        except ContractError as exc:
            raise DialogueError(str(exc)) from exc
        if type(self.turn_index) is not int or self.turn_index < 0:
            raise DialogueError("turn.turn_index: expected integer >= 0")

    @classmethod
    def from_json(cls, data: Any) -> "PublicTurn":
        if not isinstance(data, dict) or set(data) != {"role", "content", "turn_index"}:
            raise DialogueError("turn: expected {role, content, turn_index}")
        return cls(**data)

    def to_json(self) -> JsonObject:
        return asdict(self)


@dataclass(frozen=True)
class AgentReply:
    turn: PublicTurn
    ended: bool
    end_reason: str
    audit_ref: str  # reference to a restricted audit record, never private text

    def __post_init__(self) -> None:
        if not isinstance(self.ended, bool):
            raise DialogueError("reply.ended: expected boolean")
        if self.ended and self.end_reason not in END_REASONS:
            raise DialogueError(f"reply.end_reason: expected one of {END_REASONS}")
        if not self.ended and self.end_reason != "":
            raise DialogueError("reply.end_reason: must be empty unless ended")
        _text(self.audit_ref, "reply.audit_ref")

    @classmethod
    def from_json(cls, data: Any) -> "AgentReply":
        if not isinstance(data, dict) or set(data) != {"turn", "ended", "end_reason", "audit_ref"}:
            raise DialogueError("reply: expected {turn, ended, end_reason, audit_ref}")
        return cls(turn=PublicTurn.from_json(data["turn"]), ended=data["ended"], end_reason=data["end_reason"],
                   audit_ref=data["audit_ref"])

    def to_json(self) -> JsonObject:
        return {"turn": self.turn.to_json(), "ended": self.ended, "end_reason": self.end_reason, "audit_ref": self.audit_ref}


class DialogueAgent(Protocol):
    def open(self, context: SessionContext, state_ref: str) -> SessionHandle: ...
    def respond(self, handle: SessionHandle, public_history: List[PublicTurn], request_id: str) -> AgentReply: ...
    def close(self, handle: SessionHandle, reason: str) -> str: ...  # snapshot reference


class CounselorAgent(DialogueAgent, Protocol):
    ...


class PatientAgent(DialogueAgent, Protocol):
    ...


def history_from_json(items: Any) -> List[PublicTurn]:
    if not isinstance(items, list):
        raise DialogueError("public_history: expected list")
    turns = [PublicTurn.from_json(item) for item in items]
    for index, turn in enumerate(turns):
        if turn.turn_index != index:
            raise DialogueError("public_history: turn_index must be contiguous from zero")
    return turns


def expect_last_counselor(history: List[PublicTurn]) -> PublicTurn:
    """A patient replies to the counselor's latest public utterance, never to itself."""
    if not history:
        raise DialogueError("public_history is empty; this provider needs a counselor utterance first")
    last = history[-1]
    if last.role != "counselor":
        raise DialogueError("the latest public turn must be the counselor's before the patient responds")
    return last


# --- SSE parsing ------------------------------------------------------------------

def iter_sse_events(lines: Iterable[str]) -> Iterable[Tuple[str, str]]:
    """Yield (event, data) per blank-line-separated SSE block; comments are skipped."""
    event, data = "", []
    for raw in lines:
        line = raw.rstrip("\r\n") if isinstance(raw, str) else raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield event, "\n".join(data)


class LegacyStreamBuilder:
    """Legacy practice API: ``data: {"token"}`` frames, ``event: session_end``, terminal ``data: [DONE]``."""

    protocol = "legacy"

    def __init__(self) -> None:
        self.tokens: List[str] = []
        self.planning: Optional[JsonObject] = None
        self.ended = False
        self.reason: Optional[str] = None
        self.complete = False
        self.terminals = 0

    def feed(self, event: str, data: str) -> None:
        if self.complete:
            self.terminals += 1
            raise StreamError("legacy stream: frame received after the terminal [DONE]")
        if data == "[DONE]":
            self.complete = True
            self.terminals += 1
            return
        try:
            payload = json.loads(data)
        except ValueError as exc:
            raise StreamError(f"legacy stream: non-JSON frame: {exc}") from exc
        if not isinstance(payload, dict):
            raise StreamError("legacy stream: frame must be an object")
        if "error" in payload or event == "error":
            raise StreamError(f"legacy stream: service reported a failed turn: {payload.get('error', payload)}")
        if event == "planning":
            self.planning = payload
        elif event == "session_end":
            self.ended, self.reason = True, str(payload.get("reason") or "unknown")
        elif event in ("", "token", "message") and "token" in payload:
            if not isinstance(payload["token"], str):
                raise StreamError("legacy stream: token must be text")
            self.tokens.append(payload["token"])
        elif event in ("feedback", "approaching_limit"):
            return
        elif event == "done":
            raise StreamError("legacy stream: received a platform 'done' frame; protocols are not interchangeable")

    def finish(self) -> JsonObject:
        if not self.complete:
            raise StreamUnknown("legacy stream ended before [DONE]; the service may have recorded this turn")
        message = "".join(self.tokens)
        if not message.strip() and not self.ended:
            raise StreamError("legacy stream completed without speech")
        return {"message": message, "planning": self.planning, "ended": self.ended, "reason": self.reason}


class PlatformStreamBuilder:
    """platform /v1/practice turns: ``planning``/``token``/``done``/``session_end``/``error`` events."""

    protocol = "platform"

    def __init__(self) -> None:
        self.tokens: List[str] = []
        self.planning: Optional[JsonObject] = None
        self.done: Optional[JsonObject] = None
        self.session_end: Optional[JsonObject] = None
        self.terminals = 0

    def feed(self, event: str, data: str) -> None:
        if data == "[DONE]":
            raise StreamError("platform stream: received a legacy [DONE] frame; protocols are not interchangeable")
        try:
            payload = json.loads(data)
        except ValueError as exc:
            raise StreamError(f"platform stream: non-JSON frame: {exc}") from exc
        if not isinstance(payload, dict):
            raise StreamError("platform stream: frame must be an object")
        if event == "error":
            raise StreamError(f"platform stream: {payload.get('code', 'error')}: {payload.get('message', '')}")
        if event == "planning":
            self.planning = payload
        elif event == "token":
            if self.done is not None:
                raise StreamError("platform stream: token after done")
            if not isinstance(payload.get("token"), str):
                raise StreamError("platform stream: token must be text")
            self.tokens.append(payload["token"])
        elif event == "done":
            if self.done is not None:
                self.terminals += 1
                raise StreamError("platform stream: duplicate done frame")
            self.done = payload
            self.terminals += 1
        elif event == "session_end":
            if self.session_end is not None:
                raise StreamError("platform stream: duplicate session_end frame")
            self.session_end = payload
        else:
            raise StreamError(f"platform stream: unknown event {event!r}")

    def finish(self) -> JsonObject:
        if self.done is None:
            raise StreamUnknown("platform stream ended before done; the turn may or may not be persisted")
        message = "".join(self.tokens)
        ended = self.session_end is not None or self.done.get("end_reason") is not None
        reason = None
        if ended:
            reason = str((self.session_end or {}).get("end_reason") or self.done.get("end_reason") or "unknown")
        if not message.strip() and not ended:
            raise StreamError("platform stream completed without speech")
        return {"message": message, "planning": self.planning, "ended": ended, "reason": reason,
                "client_message_id": self.done.get("client_message_id"), "state": self.done.get("state")}


def map_end_reason(native: Optional[str], *, provider: str) -> str:
    """Native end reasons -> the port's closed vocabulary; unknown reasons are service errors, not success."""
    if not native:
        return "service_error"
    text = native.lower()
    if any(key in text for key in ("farewell", "goodbye", "client_end", "patient_end", "natural")):
        return "patient_farewell"
    if any(key in text for key in ("max_turn", "turn_cap", "round_cap", "limit", "time")):
        return "turn_cap"
    if "context" in text or "budget" in text:
        return "context_budget"
    if "crisis" in text or "risk" in text:
        return "crisis_stop"
    if any(key in text for key in ("counselor", "user_ended", "completed", "abandon", "session_ending", "therapist")):
        return "counselor_end"
    return "service_error"


# --- restricted state for adapters ----------------------------------------------------

class RestrictedStore:
    """Per-component restricted state under the attempt directory: handle maps, pending markers, audit records."""

    def __init__(self, run_dir: Path, attempt: int, component_id: str):
        self.root = Path(run_dir) / "attempts" / f"{attempt:04d}" / "restricted" / component_id
        self.run_dir = Path(run_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.handles_path = self.root / "handles.json"

    def _load(self) -> JsonObject:
        if self.handles_path.is_file():
            return json.loads(self.handles_path.read_text(encoding="utf-8"))
        return {"schema_version": "counselor.restricted-handles/v1", "handles": {}}

    def _save(self, data: JsonObject) -> None:
        temporary = self.handles_path.with_name(self.handles_path.name + ".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.handles_path)

    def put_handle(self, handle_id: str, native: JsonObject) -> None:
        data = self._load()
        if handle_id in data["handles"]:
            raise DialogueError(f"handle {handle_id} already exists")
        data["handles"][handle_id] = native
        self._save(data)

    def get_handle(self, handle_id: str) -> JsonObject:
        data = self._load()
        if handle_id not in data["handles"]:
            raise DialogueError(f"unknown handle {handle_id}")
        return data["handles"][handle_id]

    def update_handle(self, handle_id: str, **changes: Any) -> JsonObject:
        data = self._load()
        if handle_id not in data["handles"]:
            raise DialogueError(f"unknown handle {handle_id}")
        data["handles"][handle_id].update(changes)
        self._save(data)
        return data["handles"][handle_id]

    def _request_path(self, kind: str, request_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in request_id)
        path = self.root / kind / f"{safe}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def pending(self, request_id: str) -> Optional[JsonObject]:
        path = self._request_path("pending", request_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def mark_pending(self, request_id: str, payload: JsonObject) -> None:
        self._request_path("pending", request_id).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear_pending(self, request_id: str) -> None:
        path = self._request_path("pending", request_id)
        if path.is_file():
            path.unlink()

    def completed(self, request_id: str) -> Optional[JsonObject]:
        path = self._request_path("audit", request_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def record(self, request_id: str, audit: JsonObject) -> str:
        """Persist the private audit record and return its run-relative reference."""
        path = self._request_path("audit", request_id)
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return str(path.relative_to(self.run_dir))

    def snapshot(self, handle_id: str, payload: JsonObject) -> str:
        path = self.root / "snapshots" / f"{handle_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return str(path.relative_to(self.run_dir))
