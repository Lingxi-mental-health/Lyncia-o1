#!/usr/bin/env python3
"""Independent Gemini review for source-grounded emotion-gold-v1 candidates."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
PROMPT = (REPO / "annotation/emotion_gold_v1/system_grounded_review.txt").read_text(encoding="utf-8")
LABELS = {"恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑",
          "麻木", "无情绪表达", "平静", "积极", "厌恶"}
BOOL_FIELDS = ("is_current_emotion", "is_single_emotion", "event_card_consistent",
               "forbidden_addition_detected", "demographics_consistent", "scenario_consistent",
               "context_coherent", "difficulty_appropriate", "tts_suitable")
FIELDS = {"decision", "observed_label", "evidence", "issues", *BOOL_FIELDS}
LOCK = threading.Lock()


def load_dotenv() -> None:
    for path in (REPO.parent / ".env", REPO / ".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    if key.replace("_", "").isalnum():
                        os.environ.setdefault(key, value.strip().strip("'\""))


def strip_fence(text: str) -> str:
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text.strip(), re.S)
    return match.group(1) if match else text.strip()


def render(row: dict) -> str:
    adapted = row["adapted"]
    payload = {
        "target_label": row["label"],
        "target_speaker": row["speaker"],
        "target_scenario": row["target_scenario"],
        "target_difficulty": row["difficulty"],
        "challenge_type": row["challenge_type"],
        "confusable_label": row["confusable_label"],
        "lexical_mode": row["lexical_mode"],
        "interaction_style": row["interaction_style"],
        "event_card": row["source"]["event_card"],
        "generated": {"background": adapted["background"], "context": adapted["context"], "text": adapted["text"]},
    }
    return json.dumps(payload, ensure_ascii=False)


def validate(vote: dict, row: dict) -> list[str]:
    errors = []
    if set(vote) != FIELDS:
        errors.append("invalid fields")
    if vote.get("decision") not in {"pass", "revise", "reject"}:
        errors.append("invalid decision")
    if vote.get("observed_label") not in LABELS:
        errors.append("invalid label")
    evidence = vote.get("evidence")
    if not isinstance(evidence, str) or not evidence or evidence not in row["adapted"]["text"]:
        errors.append("invalid evidence")
    for key in BOOL_FIELDS:
        if not isinstance(vote.get(key), bool):
            errors.append(f"{key} not bool")
    if not isinstance(vote.get("issues"), list) or not all(isinstance(x, str) for x in vote.get("issues", [])):
        errors.append("issues not string list")
    return errors


def call(row: dict, args: argparse.Namespace, api_key: str) -> dict:
    last = ""
    for attempt in range(args.retries + 1):
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": args.model,
                      "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": render(row)}],
                      "response_format": {"type": "json_object"}, "temperature": 0},
                timeout=args.timeout,
            )
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            payload = response.json()
            vote = json.loads(strip_fence(payload["choices"][0]["message"]["content"]))
            errors = validate(vote, row)
            if errors:
                raise ValueError("; ".join(errors))
            return {"id": row["id"], "review": vote, "provider": "openrouter", "model": args.model,
                    "prompt_version": "emotion-gold-v1-grounded-review-1", "usage": payload.get("usage") or {},
                    "attempts": attempt + 1, "status": "ok"}
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(min(20, 2 ** attempt) * (0.8 + random.random() * 0.4))
    return {"id": row["id"], "model": args.model, "status": "failed", "error": last}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=BASE / "event_card_dialogue_full382.sol.jsonl")
    parser.add_argument("--out", type=Path, default=BASE / "event_card_dialogue_full382.gemini37.review.jsonl")
    parser.add_argument("--model", default="google/gemini-3.7-flash")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if row.get("status") == "ok"]
    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise SystemExit("missing OPENROUTER_API_KEY")
    done = set()
    if args.out.exists():
        done = {row["id"] for row in (json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip())
                if row.get("status") == "ok"}
    work = [row for row in rows if row["id"] not in done]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        completed = 0

        def run(row: dict) -> None:
            nonlocal completed
            result = call(row, args, api_key)
            with LOCK:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                completed += 1
                if completed % 25 == 0 or completed == len(work) or result["status"] != "ok":
                    print(f"[{completed}/{len(work)}] {row['id']} {result['status']}", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, work))
    print(f"completed={len(work)} skipped={len(done)} out={args.out}")


if __name__ == "__main__":
    main()
