#!/usr/bin/env python3
"""Summarize raw and execution-view formatting in rollout session JSONs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bin"))

from harness_rl.schema.action import parse  # noqa: E402
from score_quick5x10_emotion import _prediction  # noqa: E402


def _raw_response(item: dict) -> str:
    provider = item.get("provider_response") or {}
    content = str(provider.get("content") or "")
    reasoning = provider.get("reasoning_content")
    if reasoning:
        return f"<think>{str(reasoning).strip()}</think>\n{content}"
    return content


def summarize(root: Path) -> dict:
    files = sorted(root.glob("*/*/session_*.json"))
    raw_actions, execution_actions = [], []
    usages = []
    per_session = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assistants = [x for x in payload.get("transcript", [])
                      if x.get("role") == "assistant"]
        local_raw = [_raw_response(x) for x in assistants]
        local_execution = [str(x.get("execution_view") or "")
                           for x in assistants]
        usages.extend(x.get("provider_usage") or {} for x in assistants)
        raw_actions.extend(local_raw)
        execution_actions.extend(local_execution)
        per_session.append({
            "path": str(path.relative_to(root)),
            "turns": len(assistants),
            "raw_format_ok": sum(parse(x).format_ok for x in local_raw),
            "raw_emotion_valid": sum(
                bool(pred) and not violations
                for pred, violations in map(_prediction, local_raw)),
        })

    raw_parsed = [parse(x) for x in raw_actions]
    execution_parsed = [parse(x) for x in execution_actions]
    emotion_results = [_prediction(x) for x in raw_actions]
    n = len(raw_actions)
    raw_ok = sum(x.format_ok for x in raw_parsed)
    execution_ok = sum(x.format_ok for x in execution_parsed)
    emotion_ok = sum(bool(pred) and not violations
                     for pred, violations in emotion_results)
    return {
        "sessions": len(files),
        "turns": n,
        "turns_per_session": [x["turns"] for x in per_session],
        "raw_format_ok": raw_ok,
        "raw_format_ok_rate": raw_ok / n if n else 0.0,
        "execution_format_ok": execution_ok,
        "execution_format_ok_rate": execution_ok / n if n else 0.0,
        "raw_emotion_valid": emotion_ok,
        "raw_emotion_valid_rate": emotion_ok / n if n else 0.0,
        "raw_output_characters": sum(map(len, raw_actions)),
        "provider_usage": {
            "prompt_tokens": sum(int(x.get("prompt_tokens") or 0)
                                 for x in usages),
            "cached_tokens": sum(int(
                (x.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                for x in usages),
            "completion_tokens": sum(int(x.get("completion_tokens") or 0)
                                     for x in usages),
            "total_tokens": sum(int(x.get("total_tokens") or 0)
                                for x in usages),
        },
        "raw_format_violations": Counter(
            violation for action in raw_parsed for violation in action.violations),
        "raw_emotion_violations": Counter(
            violation for _, violations in emotion_results
            for violation in violations),
        "per_session": per_session,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
