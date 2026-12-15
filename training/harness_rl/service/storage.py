"""Course snapshots with one atomic commit point and per-course process locks.

New writes use snapshot.json (metadata, states and transcripts together).
Legacy course.json/sN.json/tN.json remain readable and are migrated on the next
successful mutation. Legacy files are retained as historical inputs; snapshot
wins thereafter. The API never observes a partially committed transition.
Local filesystems with flock/atomic rename are required; this is not an NFS
coordination protocol. Locks live outside course directories so deletion cannot
replace the inode while another worker is waiting.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import stat
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from fastapi import HTTPException

from harness_rl.orchestra.schemas import MODALITIES, CourseState
from harness_rl.util.atomic_io import atomic_write_json, contained_path

COURSE_ID_PATTERN = r"^[0-9a-f]{12}$"


@dataclass
class Course:
    course_id: str
    modality: str = "cbt"
    case_id: str = "demo"
    next_session_index: int = 1
    created_sessions: list[int] = field(default_factory=list)
    prompt_version: str = ""
    user_id: str = ""
    client_name: str = ""
    created_at: str = ""


@dataclass
class CourseSnapshot:
    course: Course
    states: dict[str, dict]
    transcripts: dict[str, list[dict]] = field(default_factory=dict)

    def state(self, index: int) -> CourseState:
        """Return a validated state, retaining the explicit demo intake exception."""
        if type(index) is not int or index < 1:
            raise HTTPException(422, "Invalid session index")
        if str(index) not in self.states:
            raise HTTPException(409, "Course has no state for this session")
        data = self.states[str(index)]
        try:
            state = CourseState(
                **{k: data[k] for k in CourseState.__dataclass_fields__ if k in data}
            )
            if index == 1 and state.extra.get("demo_preloaded_profile"):
                if not isinstance(state.obtain_client_info, dict) or not isinstance(
                    state.obtain_client_info.get("static_traits", {}), dict
                ):
                    raise ValueError("Invalid intake profile")
                replace(state, obtain_client_info={}).validate()
            else:
                state.validate()
            if (
                state.session_index != index
                or state.case_id != self.course.case_id
                or state.modality != self.course.modality
            ):
                raise ValueError("Stored state identity mismatch")
            return state
        except (TypeError, ValueError, AttributeError, KeyError) as exc:
            raise HTTPException(500, "Stored course state is invalid") from exc

    def require_next(self, index: int) -> None:
        if index != self.course.next_session_index:
            raise HTTPException(409, "Session is not the next unfinished session")


class CourseStore:
    """A request-scoped store; caller holds locked() for read/modify/write work."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @staticmethod
    def _secure_directory(path: Path, *, create: bool = False) -> None:
        """Restrict owned real directories before accessing retained legacy data."""
        try:
            if path.is_symlink():
                raise HTTPException(503, "Course storage directories must not be symlinks")
            if create:
                path.mkdir(mode=0o700, parents=True, exist_ok=True)
            elif not path.exists():
                return
            descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                info = os.fstat(descriptor)
                if info.st_uid != os.geteuid():
                    raise HTTPException(503, "Course storage must be owned by the service user")
                if stat.S_IMODE(info.st_mode) != 0o700:
                    os.fchmod(descriptor, 0o700)
            finally:
                os.close(descriptor)
        except OSError as exc:
            raise HTTPException(503, "Course storage is unavailable") from exc

    def directory(self, course_id: str) -> Path:
        if not isinstance(course_id, str) or not re.fullmatch(COURSE_ID_PATTERN, course_id):
            raise HTTPException(422, "Invalid course identifier")
        self._secure_directory(self.root)
        candidate = self.root / course_id
        if candidate.is_symlink():
            raise HTTPException(422, "Course storage directories must not be symlinks")
        try:
            directory = contained_path(self.root, course_id)
            self._secure_directory(directory)
            return directory
        except ValueError as exc:
            raise HTTPException(422, "Invalid course storage path") from exc

    def _file(self, course_id: str, name: str) -> Path:
        try:
            return contained_path(self.directory(course_id), name)
        except ValueError as exc:
            raise HTTPException(422, "Invalid course storage path") from exc

    @contextmanager
    def locked(self, course_id: str, timeout: float = 5.0) -> Iterator[None]:
        """Serialize workers with a bounded wait; never unlink a live lock file."""
        self.directory(course_id)
        self._secure_directory(self.root, create=True)
        try:
            lock_directory = self.root / ".locks"
            if lock_directory.is_symlink():
                raise HTTPException(503, "Course lock directory must not be a symlink")
            locks = contained_path(self.root, ".locks")
            self._secure_directory(locks, create=True)
            lock_path = contained_path(locks, course_id + ".lock")
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "Course storage is unavailable") from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
                raise HTTPException(503, "Invalid course lock ownership")
            os.fchmod(fd, 0o600)
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    if time.monotonic() >= deadline:
                        raise HTTPException(
                            409, "Course is busy; retry after the active request"
                        ) from exc
                    time.sleep(0.01)
            yield
        finally:
            os.close(fd)

    def load(self, course_id: str) -> CourseSnapshot:
        """Load one coherent snapshot, or import the existing legacy layout."""
        snapshot_path = self._file(course_id, "snapshot.json")
        try:
            if snapshot_path.is_file():
                data = json.loads(snapshot_path.read_text(encoding="utf-8"))
                if data.get("version") != 1:
                    raise ValueError("Unknown snapshot version")
                snapshot = CourseSnapshot(
                    Course(**data["course"]), data["states"], data["transcripts"]
                )
            else:
                metadata = self._file(course_id, "course.json")
                if not metadata.is_file():
                    raise HTTPException(404, "Course not found")
                course = Course(**json.loads(metadata.read_text(encoding="utf-8")))
                states, transcripts = {}, {}
                self._validate_course(course, course_id)
                for index in range(1, course.next_session_index + 1):
                    path = self._file(course_id, f"s{index}.json")
                    states[str(index)] = json.loads(path.read_text(encoding="utf-8"))
                    transcript = self._file(course_id, f"t{index}.json")
                    if transcript.is_file():
                        transcripts[str(index)] = json.loads(transcript.read_text(encoding="utf-8"))
                snapshot = CourseSnapshot(course, states, transcripts)
            self._validate_course(snapshot.course, course_id)
            if not isinstance(snapshot.states, dict) or not isinstance(snapshot.transcripts, dict):
                raise ValueError("Invalid snapshot collections")
            snapshot.state(snapshot.course.next_session_index)
            return snapshot
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(500, "Stored course is invalid or unavailable") from exc

    @staticmethod
    def _validate_course(course: Course, requested: str) -> None:
        if (
            course.course_id != requested
            or type(course.next_session_index) is not int
            or not 1 <= course.next_session_index <= 10000
        ):
            raise ValueError("Invalid course identity or session index")
        if course.modality not in MODALITIES or course.prompt_version not in ("", "v0", "v1"):
            raise ValueError("Invalid stored protocol")
        if any(
            not isinstance(value, str)
            for value in (course.case_id, course.user_id, course.client_name, course.created_at)
        ):
            raise ValueError("Invalid stored metadata")
        if course.created_sessions != list(range(1, course.next_session_index)):
            raise ValueError("Invalid finished session sequence")

    def save(self, snapshot: CourseSnapshot) -> None:
        """Publish metadata, state and transcript in a single atomic replacement."""
        self._validate_course(snapshot.course, snapshot.course.course_id)
        snapshot.state(snapshot.course.next_session_index)
        self._secure_directory(self.root, create=True)
        directory = self.directory(snapshot.course.course_id)
        self._secure_directory(directory, create=True)
        try:
            atomic_write_json(
                self._file(snapshot.course.course_id, "snapshot.json"),
                {
                    "version": 1,
                    "course": asdict(snapshot.course),
                    "states": snapshot.states,
                    "transcripts": snapshot.transcripts,
                },
            )
        except (OSError, ValueError, TypeError) as exc:
            raise HTTPException(503, "Course transition could not be persisted") from exc

    def delete(self, course_id: str) -> None:
        self.load(course_id)
        directory = self.directory(course_id)
        retired = contained_path(self.root, ".deleted-" + course_id + "-" + uuid.uuid4().hex)
        try:
            os.replace(directory, retired)
        except OSError as exc:
            raise HTTPException(503, "Course deletion could not be persisted") from exc
        try:
            shutil.rmtree(retired)
        except OSError:
            # Logical deletion is committed. Keep the restricted retired data
            # for operator cleanup; it cannot reappear via legacy fallback.
            logging.getLogger(__name__).warning(
                "Course %s deleted; physical cleanup pending", course_id
            )

    def identifiers(self) -> list[str]:
        self._secure_directory(self.root)
        if not self.root.is_dir():
            return []
        return sorted(
            path.name
            for path in self.root.iterdir()
            if re.fullmatch(COURSE_ID_PATTERN, path.name) and path.is_dir()
        )
