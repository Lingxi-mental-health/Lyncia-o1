"""C2-H native builder for versioned D4 task requests (no training imports)."""

from __future__ import annotations
import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from harness_rl.orchestra.schemas import CourseState


def content_hash(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def validate_request(request, state):
    if (
        request.get("schema_version") != "counselor.task-request/v1"
        or request.get("backend") != "harness"
    ):
        raise ValueError("Expected a Harness D4 task request")
    k = request.get("session_index")
    if request.get("split") != "train":
        raise ValueError("Only the train partition may build native training tasks")
    if (
        type(k) is not int
        or k < 0
        or type(request.get("state_as_of")) is not int
        or not -1 <= request["state_as_of"] < k
    ):
        raise ValueError("Invalid session or future state")
    if content_hash(state) != request.get("state_hash"):
        raise ValueError("Native course-state fingerprint mismatch")
    native = CourseState.from_dict(state)
    if native.case_id != request["case_id"] or native.session_index != k + 1:
        raise ValueError("Native case/session differs from D4 request")
    if native.provenance not in {"annotation", "selfplay", "selfplay_v2"}:
        raise ValueError("Unsupported native state provenance")
    if native.provenance == "annotation":
        prefix = native.modality + "_"
        stem = native.case_id[len(prefix) :]
        if (
            not native.case_id.startswith(prefix)
            or not stem
            or stem in {".", ".."}
            or "/" in stem
            or "\\" in stem
        ):
            raise ValueError("Annotated case_id must identify a native modality_stem file")
    return native


def build_task(request, state, *, persona_id=None):
    native = validate_request(request, state)
    if native.provenance == "selfplay" and not persona_id:
        raise ValueError("Selfplay requests require an explicit native persona_id")
    if native.provenance == "selfplay" and persona_id != request.get("group_id"):
        raise ValueError("Selfplay persona identity must equal the visitor group")
    if native.provenance == "selfplay_v2" and (
        persona_id is not None or request.get("group_id") != native.case_id
    ):
        # The library profile is resolved from case_id at rollout; it is the visitor.
        raise ValueError("selfplay_v2 visitors are their case_id; no separate persona_id")
    metadata = {
        "case_id": native.case_id,
        "session_index": native.session_index,
        "therapy": native.modality,
        "state_ref": request["state_ref"],
        "provenance": native.provenance,
        "prompt_version": "v1",
        "task_request": deepcopy(request),
        "split": "rft",
    }
    if persona_id:
        metadata["persona_id"] = persona_id
    return {
        "messages": [
            {
                "role": "user",
                "content": f"[counseling-episode-v1] case={native.case_id} k={native.session_index}",
            }
        ],
        "metadata": metadata,
    }


def load_requested_state(metadata, root):
    request = metadata["task_request"]
    if metadata["state_ref"] != request["state_ref"]:
        raise ValueError("Task metadata and request state_ref differ")
    state = json.loads((Path(root) / request["state_ref"]).read_text(encoding="utf-8"))
    native = validate_request(request, state)
    expected = build_task(request, state, persona_id=metadata.get("persona_id"))["metadata"]
    for key in ("case_id", "session_index", "therapy", "provenance", "prompt_version", "split"):
        if metadata.get(key) != expected[key]:
            raise ValueError(f"Task metadata differs from the verified native state: {key}")
    return native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--persona-id")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    state = json.loads((args.state_root / request["state_ref"]).read_text())
    print(json.dumps(build_task(request, state, persona_id=args.persona_id), ensure_ascii=False))


if __name__ == "__main__":
    main()
