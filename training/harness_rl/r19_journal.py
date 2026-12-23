"""Restricted immutable shards and content-addressed replay artifacts (single run lock)."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

from harness_rl.r19_curriculum import digest
from harness_rl.util.atomic_io import contained_path


class Journal:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        self._sync_directory(self.root.parent)

    @contextmanager
    def lock(self, name: str = "run") -> Iterator[None]:
        path = contained_path(self.root, name + ".lock")
        with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR, 0o600), "a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("R19 journal already has an active owner") from exc
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def exists(self, name: str) -> bool:
        return contained_path(self.root, name).is_file()

    def read(self, name: str) -> Any:
        record = json.loads(contained_path(self.root, name).read_text())
        if set(record) != {"sha256", "value"} or digest(record["value"]) != record["sha256"]:
            raise ValueError("journal checksum mismatch: " + name)
        return record["value"]

    def write(self, name: str, value: Any) -> str:
        payload = (
            json.dumps(
                {"sha256": digest(value), "value": value},
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
            + "\n"
        ).encode()
        self._publish(name, payload)
        return digest(value)

    def blob(self, payload: bytes) -> str:
        sha = hashlib.sha256(payload).hexdigest()
        self._publish("objects/" + sha, payload)
        return sha

    def read_blob(self, sha: str) -> bytes:
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("invalid object hash")
        payload = contained_path(self.root, "objects/" + sha).read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError("artifact checksum mismatch")
        return payload

    def _publish(self, name: str, payload: bytes) -> None:
        path = contained_path(self.root, name)
        parent = self.root
        for part in path.parent.relative_to(self.root).parts:
            child = parent / part
            child.mkdir(exist_ok=True, mode=0o700)
            self._sync_directory(parent)
            parent = child
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError("immutable journal identity drift: " + name)
            return
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise ValueError("concurrent journal identity drift: " + name) from None
            self._sync_directory(path.parent)
        finally:
            Path(temporary).unlink(missing_ok=True)

    @staticmethod
    def _sync_directory(path: Path) -> None:
        directory = os.open(path, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
