"""Cross-process token bucket for the qianfan RPM cap (r13).

Why this exists
---------------
r13 moves the patient simulator from local SGLang to the qianfan API, whose
`deepseek-v4-flash` quota is **RPM 500 / TPM 5,000,000** (user-confirmed
2026-08-17). Rollout concurrency is far above that: one Relax agent process
per episode, 24 prompts x 8 samples = 192 episodes in flight, each blocking on
its own patient call. At ~2.5s per call that is ~4,600 RPM of demand against a
500 RPM ceiling — without a limiter every step turns into a 429 storm and the
existing exponential backoff (2s -> 90s) burns the wall clock it was meant to
save.

TPM is NOT the binding constraint: a rendered patient turn is ~3k input +
~170 output tokens, so 500 RPM is ~1.6M TPM — about a third of the budget.
Only requests need rationing.

Design
------
A node-local token bucket in /dev/shm (tmpfs, node-local, survives the agent
processes that come and go) guarded by `fcntl.flock`. Each training node gets
`RPM / n_nodes` and the global ceiling holds by construction — no coordinator
process to launch, babysit, or lose. Do NOT put the state file on the shared network filesystem:
it is shared, and flock over NFS is not dependable.

Operational limiter failures **fail open**; invalid explicit RPM configuration
is rejected before using a bucket. A limiter that raises, or blocks forever, would
零 out an entire GSPO group over an ops detail; a limiter that lets a burst
through costs a few 429s that the caller already retries. On any OSError, or
after `max_wait` seconds of waiting, `acquire()` returns and the call proceeds.
"""

from __future__ import annotations

import math
import os
import stat
import struct
import threading
import time
import warnings

_STATE = struct.Struct("<dd")  # (last_refill_monotonic_wallclock, tokens)


class TokenBucket:
    """`rate` tokens per second, burst capacity `capacity` (default = rate,
    i.e. one second of budget). Shared by every process that opens `path`."""

    def __init__(
        self, path: str, rate: float, capacity: float | None = None, max_wait: float = 120.0
    ):
        self.path = path
        self.rate = max(float(rate), 0.0)
        self.capacity = float(capacity if capacity is not None else max(rate, 1.0))
        self.max_wait = max_wait
        self._fd: int | None = None
        self._broken = False
        self._closed = False
        self._warned = False
        # flock is per open-file-DESCRIPTION, so two threads sharing this
        # object's fd both "hold" the lock and race on the read-modify-write.
        # Episodes are separate processes (fine), but the judge pool and the
        # r13 state-extractor pool are threads inside one process — without
        # this mutex a 60-thread pool measured 7,296 RPM against a 600 RPM
        # bucket.
        self._mu = threading.Lock()

    # ---- internals ----
    def _warn_degraded(self) -> None:
        """Caller holds _mu; emit no paths, credentials or underlying payloads."""
        if not self._warned:
            self._warned = True
            warnings.warn(
                "Rate limiter unavailable; requests are no longer throttled", RuntimeWarning
            )

    def _disable(self) -> None:
        """Caller holds _mu; release any owned descriptor and fail open."""
        self._broken = True
        descriptor, self._fd = self._fd, None
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass  # The limiter is already disabled and the degradation is reported below.
        self._warn_degraded()

    def _open(self) -> int | None:
        with self._mu:
            if self._broken or self._closed:
                return None
            if self._fd is None:
                try:
                    # Never seed outside flock: simultaneous openers must not
                    # reset an existing shared bucket to full capacity.
                    self._fd = os.open(
                        self.path,
                        os.O_RDWR | os.O_CREAT | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0),
                        0o600,
                    )
                    info = os.fstat(self._fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
                        raise OSError("Unsafe rate limiter file")
                    os.fchmod(self._fd, 0o600)
                except OSError:
                    self._disable()
                    return None
            return self._fd

    def close(self) -> None:
        """Permanently retire this instance and release its owned descriptor."""
        with self._mu:
            self._closed = True
            descriptor, self._fd = self._fd, None
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    self._warn_degraded()

    def _try_take(self) -> float:
        """Take one token. Returns 0.0 on success, else the seconds to wait
        before a token could exist (never negative). Fails open (0.0)."""
        import fcntl

        fd = self._open()
        if fd is None or self.rate <= 0:
            return 0.0
        try:
            with self._mu:
                # A settings/cache replacement may close this instance after
                # _open returns. Do not touch a possibly reused OS descriptor.
                if self._fd != fd or self._closed or self._broken:
                    return 0.0
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    raw = os.pread(fd, _STATE.size, 0)
                    now = time.time()
                    if len(raw) == _STATE.size:
                        last, tokens = _STATE.unpack(raw)
                        # a backwards clock (ntp step) must not mint tokens
                        elapsed = max(0.0, min(now - last, 60.0))
                        tokens = min(self.capacity, tokens + elapsed * self.rate)
                    else:
                        tokens = self.capacity
                    if tokens >= 1.0:
                        os.pwrite(fd, _STATE.pack(now, tokens - 1.0), 0)
                        return 0.0
                    os.pwrite(fd, _STATE.pack(now, tokens), 0)
                    return (1.0 - tokens) / self.rate
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            with self._mu:
                self._disable()
            return 0.0

    # ---- api ----
    def acquire(self) -> float:
        """Block until a token is available. Returns the seconds spent
        waiting (0.0 when the bucket was not contended, or when the limiter is
        disabled / broken)."""
        if self.rate <= 0:
            return 0.0
        t0 = time.monotonic()
        while True:
            wait = self._try_take()
            if wait <= 0.0:
                return time.monotonic() - t0
            waited = time.monotonic() - t0
            if waited >= self.max_wait:
                # give up rather than stall the episode; the caller's retry
                # loop handles the 429 this may cause
                with self._mu:
                    self._warn_degraded()
                return waited
            # jitter so N blocked processes don't wake in lockstep and
            # stampede the same token
            time.sleep(min(wait, self.max_wait - waited, 0.5) * (0.5 + (os.getpid() % 100) / 100.0))


_BUCKETS: dict[str, TokenBucket | None] = {}
_BUCKET_KEYS: dict[str, tuple] = {}
_CACHE_LOCK = threading.Lock()
_DIRECTORY_WARNED = False

# Quotas are PER MODEL on qianfan, so the buckets must be too. r13 puts the
# patient + extractor on deepseek-v4-flash and the rubric/skill judge on
# deepseek-v4-pro; sharing one bucket would make the judge eat the patient's
# 500 RPM and stretch the run from ~8.6 to ~12.9 days for no reason.
# `pool_for` maps a model name to its quota pool; anything unrecognized gets
# its own pool keyed by the model name, which is the safe default (a model we
# have not thought about does not silently borrow another's budget).
_JUDGE_MARKERS = ("-pro", "-r1", "-thinking")


def pool_for(model: str) -> str:
    m = (model or "").strip().lower()
    if not m:
        return "default"
    if any(k in m for k in _JUDGE_MARKERS):
        return "judge"
    if "flash" in m:
        return "flash"
    return m


def _env_rpm(pool: str) -> float:
    """Per-pool override falls back to the global knob, so an existing
    HARNESS_QIANFAN_RPM=450 keeps working unchanged for a single-model run."""
    name = f"HARNESS_QIANFAN_{pool.upper()}_RPM"
    raw = os.environ.get(name)
    if raw in (None, ""):
        name = "HARNESS_QIANFAN_RPM"
        raw = os.environ.get(name, "0")
    try:
        rpm = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite nonnegative number") from None
    if not math.isfinite(rpm) or rpm < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return rpm


def _retire_pool(pool: str) -> None:
    """Caller holds the cache lock; preserve shared file bytes for other processes."""
    previous = _BUCKETS.pop(pool, None)
    _BUCKET_KEYS.pop(pool, None)
    if previous is not None:
        previous.close()


def qianfan_bucket(model: str = "") -> TokenBucket | None:
    """Bucket for one qianfan quota pool, or None when disabled.

    `HARNESS_QIANFAN_RPM` is the GLOBAL budget for a pool and
    `HARNESS_QIANFAN_NODES` the number of nodes sharing it; the per-node rate
    is the quotient. Per-pool overrides: `HARNESS_QIANFAN_FLASH_RPM`,
    `HARNESS_QIANFAN_JUDGE_RPM`. Set the applicable knob to 0 to switch the
    limiter off for that pool (smoke tests, single-box runs)."""
    pool = pool_for(model)
    rpm = _env_rpm(pool)
    nodes = max(int(os.environ.get("HARNESS_QIANFAN_NODES", "1")), 1)
    import hashlib
    import tempfile
    from pathlib import Path

    import re

    with _CACHE_LOCK:
        if rpm == 0:
            _retire_pool(pool)
            return None
        private_root = Path(tempfile.gettempdir()) / f"harness-rpm-{os.geteuid()}"
        try:
            private_root.mkdir(mode=0o700, exist_ok=True)
            if private_root.is_symlink() or private_root.stat().st_uid != os.geteuid():
                raise OSError("Unsafe rate limiter directory")
            private_root.chmod(0o700)
        except OSError:
            global _DIRECTORY_WARNED
            _retire_pool(pool)
            if not _DIRECTORY_WARNED:
                _DIRECTORY_WARNED = True
                warnings.warn(
                    "Rate limiter unavailable; requests are no longer throttled", RuntimeWarning
                )
            return None
        base = os.environ.get("HARNESS_QIANFAN_RPM_STATE", str(private_root / "quota"))
        safe_pool = (
            pool
            if re.fullmatch(r"[A-Za-z0-9_-]+", pool)
            else hashlib.sha256(pool.encode()).hexdigest()[:16]
        )
        path = f"{base}.{safe_pool}"
        key = (rpm, nodes, path)
        if _BUCKETS.get(pool) is None or _BUCKET_KEYS.get(pool) != key:
            _retire_pool(pool)
            rate = rpm / nodes / 60.0
            # Keep the existing two-second burst and shared per-user/pool path.
            _BUCKETS[pool] = TokenBucket(path, rate=rate, capacity=max(rate * 2.0, 1.0))
            _BUCKET_KEYS[pool] = key
        return _BUCKETS[pool]
