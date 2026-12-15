#!/usr/bin/env python3
"""Resumable scenario classification for the consolidated v1 source pool."""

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
UTTERANCE_PROMPT = (REPO / "annotation/emotion_gold_v1/system_scenario.txt").read_text(encoding="utf-8")
CASE_PROMPT = (REPO / "annotation/emotion_gold_v1/system_case_scenario.txt").read_text(encoding="utf-8")
SCENARIOS = {"学业校园", "职场就业", "亲密关系", "婚姻家庭", "亲子育儿", "原生家庭",
             "社交人际", "健康疾病", "丧失哀伤", "经济生活", "自我评价", "其他"}
LOCK = threading.Lock()


def load_dotenv() -> None:
    for path in (REPO.parent / ".env", REPO / ".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    if key.strip().replace("_", "").isalnum():
                        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def scrub(text: str) -> str:
    patterns = [(r"\b1[3-9]\d{9}\b", "<PHONE>"), (r"\b\d{17}[0-9Xx]\b", "<ID_NUMBER>"),
                (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<EMAIL>"),
                (r"https?://\S+|www\.\S+", "<URL>")]
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)
    return text


def render(row: dict) -> str:
    source = row["source"]
    lines = [f"背景：{source.get('background') or '（无）'}", "", "历史："]
    context = source.get("context") or []
    lines.extend(f"{x.get('speaker')}：{x.get('text')}" for x in context)
    if not context:
        lines.append("（无）")
    lines.extend(["", "待标注轮：", source["text"]])
    return scrub("\n".join(lines))


def render_case(row: dict) -> str:
    return scrub("来访者背景：" + str(row["source"].get("background") or "（无）"))


def validate(value: dict, rendered: str) -> list[str]:
    errors = []
    if set(value) != {"scenario", "population_tags", "life_event", "scenario_evidence", "confidence"}:
        errors.append("invalid fields")
    if value.get("scenario") not in SCENARIOS:
        errors.append("invalid scenario")
    if not isinstance(value.get("population_tags"), list) or len(value.get("population_tags", [])) > 4:
        errors.append("invalid population_tags")
    evidence = value.get("scenario_evidence")
    if not isinstance(evidence, str) or not evidence or evidence not in rendered:
        errors.append("ungrounded scenario_evidence")
    if value.get("confidence") not in {"high", "medium", "low"}:
        errors.append("invalid confidence")
    return errors


def classify(row: dict, args, key: str) -> dict:
    rendered = render_case(row) if args.task == "case" else render(row)
    prompt = CASE_PROMPT if args.task == "case" else UTTERANCE_PROMPT
    last_error = ""
    for attempt in range(args.retries + 1):
        try:
            response = requests.post("https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": args.model, "messages": [{"role": "system", "content": prompt},
                      {"role": "user", "content": rendered}],
                      "response_format": {"type": "json_object"}, "temperature": 0},
                timeout=args.timeout)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
            payload = response.json()
            value = json.loads(payload["choices"][0]["message"]["content"])
            errors = validate(value, rendered)
            if errors:
                raise ValueError("; ".join(errors))
            return {"id": row["id"], "source": row["source"], "classification": value,
                    "provider": "openrouter", "model": args.model,
                    "prompt_version": ("emotion-gold-v1-case-scenario-1" if args.task == "case"
                                       else "emotion-gold-v1-utterance-scenario-1"),
                    "task": args.task, "usage": payload.get("usage") or {},
                    "attempts": attempt + 1, "status": "ok"}
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(min(30, 2 ** attempt) * (0.8 + random.random() * 0.4))
    return {"id": row["id"], "status": "failed", "error": last_error}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=BASE / "raw_pool.consolidated.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "raw_scenarios.jsonl")
    ap.add_argument("--model", default="google/gemini-3.7-flash")
    ap.add_argument("--task", choices=["utterance", "case"], default="utterance")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.input.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["disposition"] != "rejected"]
    if args.limit:
        rows = rows[:args.limit]
    if args.dry_run:
        renderer = render_case if args.task == "case" else render
        model_rows = [r for r in rows if not (args.task == "case" and
                      str(r["source"].get("background") or "").strip() in {"", "（无）", "未知"})]
        print(f"rows={len(rows)} model_rows={len(model_rows)} task={args.task} "
              f"input_chars={sum(len(renderer(r)) for r in model_rows)}")
        return 0
    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("missing OPENROUTER_API_KEY")
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item.get("status") == "ok":
                    done.add(item["id"])
    pending = [r for r in rows if r["id"] not in done]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fh = args.out.open("a", encoding="utf-8")
    if args.task == "case":
        no_background = [r for r in pending if
                         str(r["source"].get("background") or "").strip() in {"", "（无）", "未知"}]
        for row in no_background:
            fh.write(json.dumps({"id": row["id"], "source": row["source"],
                "classification": {"scenario": "其他", "population_tags": [],
                                   "life_event": "未明确", "scenario_evidence": "（无）",
                                   "confidence": "low"},
                "provider": "local", "model": "missing-background-rule",
                "prompt_version": "emotion-gold-v1-case-scenario-1", "task": "case",
                "usage": {}, "attempts": 0, "status": "ok",
                "classification_note": "missing_background"}, ensure_ascii=False) + "\n")
        fh.flush()
        pending = [r for r in pending if r not in no_background]
    work = pending
    completed = 0
    def run(row):
        nonlocal completed
        result = classify(row, args, key)
        with LOCK:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n"); fh.flush()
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
