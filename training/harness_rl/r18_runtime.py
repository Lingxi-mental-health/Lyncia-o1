"""Freeze each session's actual admitted update, after prepare/prefetch."""

import copy
import functools
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path


def admission_path(session_id):
    if not session_id:
        raise ValueError("R18 admission requires a session id")
    return Path(os.environ["HARNESS_R18_ADMISSION_DIR"]) / (
        hashlib.sha256(session_id.encode()).hexdigest() + ".json"
    )


def freeze_admission(session_id, index):
    path = admission_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(session_id=session_id, completed_updates=max(0, index))
    # Records are written synchronously before deferred runner processes start.
    try:
        with path.open("x") as f:
            json.dump(record, f)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        if json.loads(path.read_text()) != record:
            raise ValueError("R18 session was admitted at a different update")


def admitted_update(session_id):
    data = json.loads(admission_path(session_id).read_text())
    if (
        data["session_id"] != session_id
        or type(data["completed_updates"]) is not int
        or data["completed_updates"] < 0
    ):
        raise ValueError("Invalid R18 admission record")
    return data["completed_updates"]


def patch_domain(cls):
    if getattr(cls, "_r18_schedule", False):
        return
    original_build, original_start = cls._build_managed_session_input, cls.start_batch

    @functools.wraps(original_build)
    def build(self, **kwargs):
        result = original_build(self, **kwargs)
        if result.rollout_mode != "train":
            payload = copy.deepcopy(result.input_payload)
            payload.setdefault("metadata", {})["r18_completed_updates"] = max(
                0, self.require_rollout_id()
            )
            result = replace(result, input_payload=payload)
        return result

    @functools.wraps(original_start)
    async def start(self, *, batch_input):
        # Prepared groups may have been queued at an older rollout id. Only
        # the leased batch identifies the update they will actually train on.
        for _, _, envelope, _ in self._leased_request_views(batch_input):
            freeze_admission(envelope.session_id, batch_input.rollout_id)
        return await original_start(self, batch_input=batch_input)

    cls._build_managed_session_input, cls.start_batch = build, start
    cls._r18_schedule = True


def install():
    if os.environ.get("HARNESS_R18") == "1":
        from relax.agentic.pipeline.runtime import RuntimeDomain

        patch_domain(RuntimeDomain)
