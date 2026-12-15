"""Seed-only append/checkpoint transaction; public files are repairable projections.

Old generations are intentionally retained. Never remove the generation referenced
by the canonical checkpoint; offline cleanup may remove other generations while
no builder holds the output lock.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
from typing import BinaryIO
import uuid

from harness_rl.util.atomic_io import atomic_write_json, atomic_write_text, contained_path

LOCK_TIMEOUT = 5.0
_HEX = re.compile(r"[0-9a-f]{64}")
_GENERATION = re.compile(r"[0-9a-f]{32}\.jsonl")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_checkpoint(path: Path, state: dict) -> None:
    atomic_write_json(path, state)
    _sync_directory(path.parent)


def _open_private(path: Path, flags: int) -> int:
    descriptor = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
            raise ValueError("Seed storage requires an owned regular file")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _integer(value: object) -> bool:
    return type(value) is int and value >= 0


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _schema(state: object, identity: str) -> dict:
    error = "Invalid seed checkpoint; restore a valid checkpoint or rebuild explicitly"
    if (
        not isinstance(state, dict)
        or type(state.get("version")) is not int
        or state["version"] != 1
    ):
        raise ValueError(error)
    if state.get("identity") != identity:
        raise ValueError("Seed conversion identity changed; rebuild explicitly with resume=False")
    if not isinstance(state.get("generation"), str) or not _GENERATION.fullmatch(
        state["generation"]
    ):
        raise ValueError(error)
    if (
        not _integer(state.get("committed_bytes"))
        or not isinstance(state.get("sha256"), str)
        or not _HEX.fullmatch(state["sha256"])
    ):
        raise ValueError(error)
    if not isinstance(state.get("cases"), list) or not _strings(state.get("vocab")):
        raise ValueError(error)
    keys: set[str] = set()
    vocab: set[str] = set()
    previous_end = 0
    for case in state["cases"]:
        if not isinstance(case, dict) or not isinstance(case.get("key"), str):
            raise ValueError(error)
        parts = case["key"].split("/")
        if len(parts) != 2 or any(
            not part or part in (".", "..") or "\n" in part or "\r" in part or "\\" in part
            for part in parts
        ):
            raise ValueError(error)
        if case["key"] in keys or case.get("source") != case["key"] + ".json":
            raise ValueError(error)
        if not isinstance(case.get("source_sha256"), str) or not _HEX.fullmatch(
            case["source_sha256"]
        ):
            raise ValueError(error)
        if (
            any(not _integer(case.get(field)) for field in ("rows", "turns", "kept", "end"))
            or case["kept"] > case["turns"]
            or case["end"] < previous_end
        ):
            raise ValueError(error)
        if not _strings(case.get("skills")):
            raise ValueError(error)
        previous_end = case["end"]
        keys.add(case["key"])
        vocab.update(case["skills"])
    if previous_end != state["committed_bytes"] or sorted(vocab) != state["vocab"]:
        raise ValueError(error)
    return state


class SeedCheckpoint:
    """Own the bounded output lock, generation descriptor and committed state."""

    def __init__(self, output: Path, source_root: Path, identity: str, *, resume: bool):
        self.output = Path(output).absolute()
        self.root = source_root.resolve()
        self.identity = identity
        self.resume = resume
        self.namespace = self.output.parent / ("." + self.output.name + ".seed")
        self.canonical = self.output.with_suffix(self.output.suffix + ".checkpoint.json")
        self.done_path = self.output.with_suffix(".done")
        self.vocab_path = self.output.parent / "atomic_skill_vocab.json"
        self.lock: int | None = None
        self.stream: BinaryIO | None = None
        self.state: dict = {}
        self.digest = hashlib.sha256()
        self.resumed = False

    def __enter__(self) -> SeedCheckpoint:
        try:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.namespace.mkdir(mode=0o700, exist_ok=True)
            info = self.namespace.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
                raise ValueError("Seed storage requires an owned directory without symlinks")
            self.namespace.chmod(0o700)
            self.lock = _open_private(self.namespace / "build.lock", os.O_RDWR | os.O_CREAT)
            os.fchmod(self.lock, 0o600)
            deadline = time.monotonic() + LOCK_TIMEOUT
            while True:
                try:
                    fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Seed output is locked by another builder") from None
                    time.sleep(min(0.05, max(0, deadline - time.monotonic())))
            self._load()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args: object) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.lock is not None:
            os.close(self.lock)
            self.lock = None

    def _load(self) -> None:
        if self.resume and self.canonical.exists():
            try:
                descriptor = _open_private(self.canonical, os.O_RDONLY)
                with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
                    self.state = _schema(json.load(stream), self.identity)
                self._verify_sources()
                path = self.namespace / self.state["generation"]
                self.stream = os.fdopen(_open_private(path, os.O_RDWR), "r+b")
                self._verify_prefix()
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "Seed checkpoint/data unavailable or invalid; restore or rebuild explicitly"
                ) from exc
            self.checkpoint = self.canonical
            self.stream.truncate(self.state["committed_bytes"])
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.resumed = True
            return
        legacy = any(
            path.exists() and path.stat().st_size for path in (self.output, self.done_path)
        )
        if self.resume and legacy:
            raise ValueError(
                "Legacy seed has no checkpoint; use resume=False for an explicit rebuild"
            )
        generation = uuid.uuid4().hex + ".jsonl"
        self.stream = os.fdopen(
            _open_private(self.namespace / generation, os.O_RDWR | os.O_CREAT | os.O_EXCL), "w+b"
        )
        self.stream.flush()
        os.fsync(self.stream.fileno())
        _sync_directory(self.namespace)
        self.state = {
            "version": 1,
            "identity": self.identity,
            "generation": generation,
            "committed_bytes": 0,
            "sha256": self.digest.hexdigest(),
            "cases": [],
            "vocab": [],
        }
        prior = self.canonical.exists() or legacy
        self.checkpoint = (
            self.namespace / (generation + ".checkpoint.json") if prior else self.canonical
        )
        _write_checkpoint(self.checkpoint, self.state)

    def _verify_sources(self) -> None:
        for case in self.state["cases"]:
            source = contained_path(self.root, case["source"])
            if not source.is_file() or file_sha256(source) != case["source_sha256"]:
                raise ValueError("Committed seed source changed or is missing; rebuild explicitly")

    def _verify_prefix(self) -> None:
        assert self.stream is not None
        for case in self.state["cases"]:
            rows = 0
            while self.stream.tell() < case["end"]:
                line = self.stream.readline(case["end"] - self.stream.tell())
                if not line or not line.endswith(b"\n"):
                    raise ValueError("Seed committed data is truncated or invalid")
                self.digest.update(line)
                row = json.loads(line)
                meta = row.get("meta") if isinstance(row, dict) else None
                therapy, name = case["key"].split("/")
                if (
                    not isinstance(meta, dict)
                    or meta.get("therapy") != therapy
                    or meta.get("case") != name
                ):
                    raise ValueError("Seed committed row identity is invalid")
                rows += 1
            if rows != case["rows"]:
                raise ValueError("Seed committed row count is invalid")
        if self.digest.hexdigest() != self.state["sha256"]:
            raise ValueError("Seed committed prefix checksum mismatch")

    @property
    def done(self) -> set[str]:
        return {case["key"] for case in self.state["cases"]}

    def append(self, source: Path, source_hash: str, rows: list[dict], stats: dict) -> None:
        """Durably append one converted case, then commit its completion metadata."""
        assert self.stream is not None
        relative = source.relative_to(self.root).as_posix()
        payload = b"".join(
            (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            for row in rows
        )
        digest = self.digest.copy()
        digest.update(payload)
        end = self.state["committed_bytes"] + len(payload)
        case = {
            "key": relative[:-5],
            "source": relative,
            "source_sha256": source_hash,
            "rows": len(rows),
            "turns": stats["turns"],
            "kept": stats["kept"],
            "end": end,
            "skills": sorted(set(stats["skill_vocab"])),
        }
        state = {
            **self.state,
            "cases": [*self.state["cases"], case],
            "committed_bytes": end,
            "sha256": digest.hexdigest(),
            "vocab": sorted(set(self.state["vocab"]) | set(case["skills"])),
        }
        _schema(state, self.identity)
        self.stream.seek(self.state["committed_bytes"])
        self.stream.write(payload)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        _write_checkpoint(self.checkpoint, state)
        self.state = state
        self.digest = digest

    def activate(self) -> None:
        """Switch a successfully built staging generation to canonical authority."""
        self._verify_sources()
        if self.checkpoint != self.canonical:
            _write_checkpoint(self.canonical, self.state)
            self.checkpoint = self.canonical

    def publish(self) -> None:
        """Atomically repair projections from the already committed authority."""
        assert self.stream is not None
        descriptor, temporary = tempfile.mkstemp(
            prefix="." + self.output.name + ".", dir=self.output.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as target:
                self.stream.seek(0)
                shutil.copyfileobj(self.stream, target)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, self.output)
            _sync_directory(self.output.parent)
            atomic_write_text(
                self.done_path, "".join(case["key"] + "\n" for case in self.state["cases"])
            )
            atomic_write_json(self.vocab_path, self.state["vocab"])
            _sync_directory(self.output.parent)
        except OSError as exc:
            raise RuntimeError(
                "Seed checkpoint is committed but projections are incomplete; resume to repair"
            ) from exc
        finally:
            Path(temporary).unlink(missing_ok=True)
