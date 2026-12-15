"""Session-local thread-safe timing; cumulative call time is not wall time."""

import contextvars
import threading

current = contextvars.ContextVar("scoring_timing", default=None)


class Collector:
    def __init__(self):
        self.lock = threading.Lock()
        self.values = {}

    def add(self, kind, seconds):
        with self.lock:
            row = self.values.setdefault(kind, dict(calls=0, total_seconds=0.0, max_seconds=0.0))
            row["calls"] += 1
            row["total_seconds"] += seconds
            row["max_seconds"] = max(row["max_seconds"], seconds)


def record(kind, seconds):
    value = current.get()
    if value is not None:
        value.add(kind, seconds)
