"""Generation diagnostics; raw policy material stays in restricted artifacts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from harness_rl.reward.r19_online import fingerprint, private_write


def diagnostics(result: Any) -> dict[str, int]:
    turns = result.turns
    generations = getattr(result, "policy_generations", [])
    return {
        "turns": len(turns),
        "isolated_turns": sum(bool(t.spoken_isolated) for t in turns),
        "observed_generations": sum(bool(g) for g in generations),
        "length_limited_generations": sum(g.get("finish_reason") == "length" for g in generations),
    }


def empty_generation_failure(result: Any, public: dict[str, Any]) -> bool:
    """Only completed, wholly isolated policy failures qualify; missing data does not."""
    trace = getattr(result, "patient_trace", {}).get("turns", [])
    return bool(
        getattr(result, "fixed_protocol", False)
        and result.ended_by == "turn_cap"
        and result.turns
        and not public
        and len(trace) == len(result.turns)
        and all(t.get("kind") == "format_retry" for t in trace)
        and all(t.spoken_isolated and not t.reward.format_ok for t in result.turns)
    )


def archive_generation(result: Any) -> str | None:
    """Preserve failed/isolated output for diagnosis, never in public metrics."""
    root = os.environ.get("HARNESS_R19_LEDGER")
    if not root:
        return None
    folder = Path(root)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise ValueError("R19 generation ledger must be a private directory")
    record = {
        "episode": os.environ.get("RELAX_SESSION_ID"),
        "group": os.environ.get("RELAX_GROUP_ID"),
        "ended_by": result.ended_by,
        "messages": getattr(result, "full_messages", None),
        "generations": getattr(result, "policy_generations", []),
        "turns": [
            {"raw": t.counselor_raw, "isolated": t.spoken_isolated}
            for t in result.turns
            if hasattr(t, "counselor_raw")
        ],
    }
    identity = fingerprint(record)
    private_write(folder / ("generation-" + identity + ".json"), record)
    return identity
