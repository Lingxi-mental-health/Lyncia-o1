#!/usr/bin/env python3
"""Blind, resumable single-label voting for emotion-gold-v1 pilot sources."""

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
PROMPT = (REPO / "annotation/emotion_gold_v1/system_relabel.txt").read_text(encoding="utf-8")
DEFAULT_PILOT = REPO / "artifacts/emotion_gold_set_v1/pilot_500.plan.json"
LABELS = {"恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑",
          "麻木", "无情绪表达", "平静", "积极", "厌恶"}
FLAGS = {"too_short", "context_dependent", "mixed_emotions", "unnatural", "privacy_risk", "label_unclear"}
PROVIDERS = {
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}
LOCK = threading.Lock()
PII_PATTERNS = (
    (re.compile(r"\b1[3-9]\d{9}\b"), "<PHONE>"),
    (re.compile(r"\b\d{17}[0-9Xx]\b"), "<ID_NUMBER>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<EMAIL>"),
    (re.compile(r"https?://\S+|www\.\S+"), "<URL>"),
    (re.compile(r"(?:微信|QQ|qq|手机号|电话)(?:号|号码)?[：:]?\s*[A-Za-z0-9_-]{5,}"), "<CONTACT>"),
)


def load_dotenv() -> None:
    for path in (REPO.parent / ".env", REPO / ".env"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                if key.strip().replace("_", "").isalnum():
                    os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def scrub_pii(text: str) -> str:
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def render(row: dict) -> str:
    source = row["source"]
    context = row.get("context") or source.get("context") or []
    background = row.get("background") or source.get("background") or "（无）"
    text = row.get("text") or source.get("text") or ""
    lines = [f"来访者背景：{background}", "", "上文："]
    lines.extend(f"[{x.get('turn_id')}] {x.get('speaker')}：{x.get('text')}" for x in context)
    if not context:
        lines.append("（无）")
    lines.extend(["", "待标注轮：", text])
    return scrub_pii("\n".join(lines))


def validate(value: dict, text: str) -> list[str]:
    errors = []
    required = {"label", "evidence", "confusable_label", "exclusion_reason", "confidence",
                "is_single_emotion", "quality_flags"}
    if set(value) != required:
        errors.append(f"fields={sorted(value)}")
    if value.get("label") not in LABELS:
        errors.append("invalid label")
    if value.get("confusable_label") not in LABELS or value.get("confusable_label") == value.get("label"):
        errors.append("invalid confusable_label")
    evidence = value.get("evidence")
    if not isinstance(evidence, str) or not evidence or evidence not in text:
        errors.append("evidence is not a target-text substring")
    if value.get("confidence") not in {"high", "medium", "low"}:
        errors.append("invalid confidence")
    if not isinstance(value.get("is_single_emotion"), bool):
        errors.append("is_single_emotion must be bool")
    flags = value.get("quality_flags")
    if not isinstance(flags, list) or any(x not in FLAGS for x in flags):
        errors.append("invalid quality_flags")
    return errors


def strip_fence(text: str) -> str:
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text.strip(), re.S)
    return match.group(1) if match else text.strip()


def call(row: dict, args, url: str, key: str) -> dict:
    user = render(row)
    target_text = row.get("text") or row["source"].get("text") or ""
    source_payload = {**row["source"], "text": target_text,
                      "background": row.get("background") or row["source"].get("background") or "（无）",
                      "context": row.get("context") or row["source"].get("context") or []}
    last_error = ""
    for attempt in range(args.retries + 1):
        try:
            response = requests.post(url, headers={"Authorization": f"Bearer {key}",
                                     "Content-Type": "application/json"}, json={
                "model": args.model,
                "messages": [{"role": "system", "content": PROMPT},
                             {"role": "user", "content": user}],
                "response_format": {"type": "json_object"},
                "temperature": 0,
            }, timeout=args.timeout)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            payload = response.json()
            raw = payload["choices"][0]["message"]["content"]
            vote = json.loads(strip_fence(raw))
            errors = validate(vote, scrub_pii(target_text))
            if errors:
                raise ValueError("; ".join(errors))
            return {"id": row["id"], "source": source_payload, "vote": vote,
                    "provider": args.provider, "model": args.model,
                    "prompt_version": "emotion-gold-v1-relabel-1", "usage": payload.get("usage") or {},
                    "attempts": attempt + 1, "status": "ok"}
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(min(30, 2 ** attempt) * (0.8 + random.random() * 0.4))
    return {"id": row["id"], "provider": args.provider, "model": args.model,
            "status": "failed", "error": last_error}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
    ap.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--diff-of", type=Path, nargs=2, default=None,
                    metavar=("VOTE_A", "VOTE_B"),
                    help="only label ids whose successful votes disagree")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rows = [r for r in json.loads(args.pilot.read_text(encoding="utf-8"))["rows"] if r.get("source")]
    if args.diff_of:
        votes = []
        for path in args.diff_of:
            current = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    if item.get("status") == "ok":
                        current[item["id"]] = item["vote"]["label"]
            votes.append(current)
        disagreements = {key for key in set(votes[0]) & set(votes[1])
                         if votes[0][key] != votes[1][key]}
        rows = [r for r in rows if r["id"] in disagreements]
        print(f"disagreements={len(disagreements)}")
    if args.limit:
        rows = rows[:args.limit]
    if args.dry_run:
        print(f"rows={len(rows)} prompt_chars={len(PROMPT)} user_chars={sum(len(render(r)) for r in rows)}")
        return 0
    load_dotenv()
    url, key_name = PROVIDERS[args.provider]
    key = os.environ.get(key_name, "")
    if not key:
        raise SystemExit(f"missing {key_name}")
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item.get("status") == "ok":
                    done.add(item["id"])
    work = [r for r in rows if r["id"] not in done]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fh = args.out.open("a", encoding="utf-8")
    completed = 0

    def run(row):
        nonlocal completed
        result = call(row, args, url, key)
        with LOCK:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            fh.flush()
            completed += 1
            if completed % 25 == 0 or result["status"] == "failed":
                print(f"[{completed}/{len(work)}] {result['id']} {result['status']}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, work))
    fh.close()
    print(f"completed={completed} skipped={len(done)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
