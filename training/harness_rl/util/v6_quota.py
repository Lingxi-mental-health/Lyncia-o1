"""Strict node-sharded, process-shared rolling-minute RPM and TPM admission.

Numeric v6 only. Reserve UTF-8 input bytes + framing + maximum output tokens before
EVERY transport attempt. Successful, verified usage can reduce a reservation;
in-flight and failed requests retain their full budget. A corrupt ledger or
excessive wait is an infrastructure error, never a
permission to bypass limits. All consumers of an account/model must use the
same node allocation and ledger; other independent jobs are outside this quota.
"""

import json
import math
import os
from pathlib import Path
import threading
import time
import uuid

_LOCK = threading.Lock()


def reservation_tokens(messages, max_tokens, response_format=None):
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("invalid output token budget")
    # UTF-8 byte count is deliberately conservative without a vendor tokenizer.
    payload = json.dumps(
        {"messages": messages, "response_format": response_format}, ensure_ascii=False
    )
    return len(payload.encode("utf-8")) + max_tokens + 1024 + 64 * len(messages)


class RollingQuota:
    def __init__(self, path, rpm, tpm, *, max_wait=3600, clock=time.time, sleep=time.sleep):
        if not all(math.isfinite(v) and v >= 1 for v in (rpm, tpm, max_wait)):
            raise ValueError("RPM, TPM and max wait must be positive")
        self.path = Path(path)
        self.rpm = int(rpm)
        self.tpm = int(tpm)
        self.max_wait = max_wait
        self.clock = clock
        self.sleep = sleep

    def try_acquire(self, tokens):
        return self._try_acquire(tokens, uuid.uuid4().hex)[0]

    def _save(self, data):
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, self.path)

    def _try_acquire(self, tokens, identifier):
        import fcntl

        if type(tokens) is not int or not 1 <= tokens <= self.tpm:
            raise ValueError("one request exceeds per-node TPM allocation")
        with _LOCK, self.path.with_suffix(".lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                data = (
                    json.loads(self.path.read_text())
                    if self.path.exists()
                    else {"quota": [self.rpm, self.tpm], "last": 0, "events": []}
                )
                if data["quota"] != [self.rpm, self.tpm]:
                    raise RuntimeError(
                        "quota configuration changed on an active ledger; drain and remove ledger first"
                    )
                now = max(self.clock(), data["last"])  # backwards wallclock never mints budget
                events = [e for e in data["events"] if e[0] > now - 60]
                used = sum(e[1] for e in events)
                if len(events) < self.rpm and used + tokens <= self.tpm:
                    events.append([now, tokens, identifier])
                    wait = 0.0
                else:
                    remaining = len(events)
                    wait = 60.0
                    for entry in events:
                        stamp, cost = entry[:2]
                        remaining -= 1
                        used -= cost
                        if remaining < self.rpm and used + tokens <= self.tpm:
                            wait = max(0.001, stamp + 60 - now)
                            break
                # Separate lock inode and atomic replacement: a killed writer
                # cannot turn the active ledger into an empty (fresh) budget.
                self._save({"quota": [self.rpm, self.tpm], "last": now, "events": events})
                return wait, dict(requests=len(events), tokens=sum(e[1] for e in events))
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def acquire(self, tokens):
        return self.reserve(tokens)[0]

    def reserve(self, tokens):
        start = time.monotonic()
        identifier = uuid.uuid4().hex
        while True:
            wait, snapshot = self._try_acquire(tokens, identifier)
            if wait == 0:
                return time.monotonic() - start, identifier, snapshot
            remaining = self.max_wait - (time.monotonic() - start)
            if remaining <= 0:
                raise TimeoutError("RPM/TPM quota wait exhausted; request not sent")
            self.sleep(min(wait, remaining, 1.0))

    def settle(self, identifier, actual_tokens):
        """Only decrease this successful request's reservation; never its RPM."""
        import fcntl

        if type(actual_tokens) is not int or actual_tokens < 1:
            raise ValueError("actual usage must be a positive integer")
        with _LOCK, self.path.with_suffix(".lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                data = json.loads(self.path.read_text())
                if data["quota"] != [self.rpm, self.tpm]:
                    raise RuntimeError("quota changed")
                for entry in data["events"]:
                    if len(entry) > 2 and entry[2] == identifier:
                        if actual_tokens > entry[1]:
                            raise ValueError("usage exceeds reservation")
                        entry[1] = actual_tokens
                        self._save(data)
                        return
                # Already expired; do not add fresh capacity or touch another event.
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
