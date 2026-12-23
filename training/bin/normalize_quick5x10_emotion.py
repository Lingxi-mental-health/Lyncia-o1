#!/usr/bin/env python3
"""Losslessly normalize rollout formatting for emotion-only evaluation.

This deliberately never invents or edits an emotion label or intensity.  It
only applies the rollout-compatible missing-opening-``<think>`` repair and,
when both tags occur exactly once, relocates already emitted emotion tags into
``<client_state>``.  The original input is retained and an audit is emitted.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from harness_rl.schema.action import TAG_RES, THINK_RE, canonical_think, parse  # noqa: E402


def normalize(text: str) -> tuple[str, list[str]]:
    original = text or ""
    normalized = canonical_think(original)
    changes = []
    if normalized != original:
        changes.append("add_missing_think_open")

    match = THINK_RE.match(normalized)
    if not match:
        return normalized, changes
    think, spoken = match.groups()
    client_states = TAG_RES["client_state"].findall(think)
    emotions = TAG_RES["emotion"].findall(think)
    intensities = TAG_RES["intensity"].findall(think)
    if len(client_states) != 1 or len(emotions) != 1 or len(intensities) != 1:
        return normalized, changes

    state = client_states[0]
    has_emotion = len(TAG_RES["emotion"].findall(state)) == 1
    has_intensity = len(TAG_RES["intensity"].findall(state)) == 1
    if has_emotion and has_intensity:
        return normalized, changes

    # Relocation is allowed only when neither tag is already inside the state;
    # mixed/duplicate placement is ambiguous and must remain untouched.
    if has_emotion or has_intensity:
        return normalized, changes
    emotion_tag = f"<emotion>{emotions[0]}</emotion>"
    intensity_tag = f"<intensity>{intensities[0]}</intensity>"
    without = think.replace(emotion_tag, "", 1).replace(intensity_tag, "", 1)
    old_state_tag = f"<client_state>{state}</client_state>"
    new_state_tag = (
        f"<client_state>{state}{emotion_tag}{intensity_tag}</client_state>"
    )
    if old_state_tag not in without:
        return normalized, changes
    think = without.replace(old_state_tag, new_state_tag, 1)
    normalized = f"<think>{think}</think>{spoken}"
    changes.append("relocate_emotion_tags_into_client_state")
    return normalized, changes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()

    rows, audit_rows = [], []
    raw_ok = normalized_ok = 0
    changes = Counter()
    for line in args.input.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        meta = row["meta"]
        raw = meta.get("counselor_response") or ""
        fixed, applied = normalize(raw)
        before, after = parse(raw), parse(fixed)
        raw_ok += before.format_ok
        normalized_ok += after.format_ok
        changes.update(applied)
        copied = {**row, "meta": {**meta, "counselor_response": fixed}}
        rows.append(copied)
        audit_rows.append({
            "key": "/".join(str(meta[k]) for k in
                            ("model", "therapy", "case", "session", "turn")),
            "changes": applied,
            "raw_format_ok": before.format_ok,
            "normalized_format_ok": after.format_ok,
            "raw_violations": before.violations,
            "normalized_violations": after.violations,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n"
                                   for x in rows), encoding="utf-8")
    summary = {
        "n": len(rows),
        "raw_format_ok": raw_ok,
        "raw_format_ok_rate": raw_ok / len(rows) if rows else 0.0,
        "normalized_format_ok": normalized_ok,
        "normalized_format_ok_rate": normalized_ok / len(rows) if rows else 0.0,
        "change_counts": changes,
        "rows": audit_rows,
    }
    args.audit.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
