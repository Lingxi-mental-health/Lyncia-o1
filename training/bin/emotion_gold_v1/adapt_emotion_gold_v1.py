#!/usr/bin/env python3
"""Generate controlled adaptations for emotion-gold-v1 quota slots."""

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
PROMPT = (REPO / "annotation/emotion_gold_v1/system_adapt.txt").read_text(encoding="utf-8")
SCENARIOS = {"学业校园", "职场就业", "亲密关系", "婚姻家庭", "亲子育儿", "原生家庭",
             "社交人际", "健康疾病", "丧失哀伤", "经济生活", "自我评价", "其他"}
ROLES = ["Supporter", "Seeker", "Supporter", "Seeker", "Supporter"]
LOCK = threading.Lock()
IMPLICIT_MARKERS = {
    "恐惧": r"害怕|恐惧|吓|怕", "愤怒": r"生气|愤怒|火大|恼火|气死|气得",
    "焦虑": r"焦虑|担心|紧张|不安|忐忑|慌", "羞耻": r"羞耻|丢脸|难堪|羞愧|没脸",
    "内疚": r"内疚|愧疚|对不起|亏欠|自责", "悲伤": r"难过|伤心|悲伤|心痛|想哭",
    "抑郁": r"抑郁|低落|提不起劲|没精神|什么都不想", "无望": r"绝望|没希望|看不到希望|不会好了|没救",
    "孤独": r"孤独|孤单|没人陪|没人懂", "困惑": r"困惑|迷茫|搞不懂|想不明白|不知道怎么办",
    "麻木": r"麻木|没感觉|感觉不到|空掉|像不是自己", "无情绪表达": r"(?!)",
    "平静": r"平静|放松|踏实|安心|安定|坦然", "积极": r"开心|高兴|期待|有希望|有信心|轻松|振奋",
    "厌恶": r"厌恶|恶心|反感|嫌恶|膈应|受不了",
}


def load_dotenv() -> None:
    for path in (REPO.parent / ".env", REPO / ".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    if key.replace("_", "").isalnum():
                        os.environ.setdefault(key, value.strip().strip("'\""))


def render(row: dict) -> str:
    source = row["source"]
    target = {"id": row["id"], "label": row["label"], "speaker": row["speaker"],
              "target_scenario": row["target_scenario"],
              "interaction_style": row["interaction_style"],
              "difficulty": row.get("difficulty"), "challenge_type": row.get("challenge_type"),
              "confusable_label": row.get("confusable_label"),
              "lexical_mode": row.get("lexical_mode")}
    if source.get("event_card"):
        return json.dumps({"target": target, "event_card": source["event_card"]}, ensure_ascii=False)
    return json.dumps({
        "target": target,
        "original": {"background": source.get("background"), "context": source.get("context", []),
                     "text": source.get("text"), "case_scenario": row.get("source_case_scenario"),
                     "utterance_scenario": row.get("source_utterance_scenario")},
    }, ensure_ascii=False)


def strip_fence(text: str) -> str:
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text.strip(), re.S)
    return match.group(1) if match else text.strip()


def validate(value: dict, row: dict) -> list[str]:
    errors = []
    if set(value) != {"background", "context", "text", "case_scenario", "change_summary"}:
        errors.append("invalid fields")
    context = value.get("context")
    if not isinstance(context, list) or len(context) != 5:
        errors.append("context must contain exactly five turns")
    elif [item.get("speaker") for item in context] != ROLES or any(not item.get("text") for item in context):
        errors.append("invalid context roles or empty text")
    if not isinstance(value.get("text"), str) or not value.get("text", "").strip():
        errors.append("empty text")
    elif not 12 <= len(value["text"].strip()) <= 120:
        errors.append("target text length must be 12..120")
    elif row.get("lexical_mode") == "implicit" and re.search(IMPLICIT_MARKERS[row["label"]], value["text"]):
        errors.append("implicit text contains direct target-emotion marker")
    background = value.get("background")
    age = str(row["speaker"]["age"])
    if not isinstance(background, str) or not re.search(rf"(?<!\d){re.escape(age)}\s*岁", background):
        errors.append("target age missing from background")
    wanted = "女性" if row["speaker"]["gender"] == "female" else "男性"
    if not isinstance(background, str) or not re.match(rf"^{re.escape(age)}岁{wanted}[，,]", background):
        errors.append(f"background must start with {age}岁{wanted}")
    if value.get("case_scenario") not in SCENARIOS:
        errors.append("invalid case_scenario")
    if not isinstance(value.get("change_summary"), list) or not value.get("change_summary"):
        errors.append("empty change_summary")
    return errors


def normalize_demographic(value: dict, row: dict) -> dict:
    """Make an omitted explicit gender marker deterministic without changing story content."""
    background = value.get("background")
    if not isinstance(background, str):
        return value
    wanted = "女性" if row["speaker"]["gender"] == "female" else "男性"
    age = str(row["speaker"]["age"])
    if not re.match(rf"^{re.escape(age)}岁{wanted}[，,]", background):
        prefix = re.compile(rf"^(?:来访者(?:是)?|一名)?\s*{re.escape(age)}\s*岁(?:的)?(?:男性|女性|男生|女生|男士|女士|来访者|年轻人)?[，,：:]?\s*")
        rest = prefix.sub("", background, count=1) or background
        value["background"] = f"{age}岁{wanted}，{rest}"
        value.setdefault("change_summary", []).append("按目标元数据规范化背景中的显式年龄和性别。")
    return value


def canonicalize(path: Path) -> None:
    """Keep one row per id, preferring the latest successful generation."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen, order = {}, []
    for row in rows:
        row_id = row["id"]
        if row_id not in chosen:
            order.append(row_id)
        if row_id not in chosen or row.get("status") == "ok":
            chosen[row_id] = row
    path.write_text("".join(json.dumps(chosen[row_id], ensure_ascii=False) + "\n"
                            for row_id in order), encoding="utf-8")


def call(row: dict, args, key: str) -> dict:
    last_error = ""
    for attempt in range(args.retries + 1):
        try:
            response = requests.post("https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": args.model,
                      "messages": [{"role": "system", "content": PROMPT},
                                   {"role": "user", "content": render(row)}],
                      "response_format": {"type": "json_object"}, "temperature": 0.4},
                timeout=args.timeout)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            payload = response.json()
            adapted = json.loads(strip_fence(payload["choices"][0]["message"]["content"]))
            adapted = normalize_demographic(adapted, row)
            errors = validate(adapted, row)
            if errors:
                raise ValueError("; ".join(errors))
            return {"id": row["id"], "label": row["label"], "speaker": row["speaker"],
                    "target_scenario": row["target_scenario"],
                    "interaction_style": row["interaction_style"],
                    "difficulty": row.get("difficulty"), "challenge_type": row.get("challenge_type"),
                    "confusable_label": row.get("confusable_label"), "lexical_mode": row.get("lexical_mode"),
                    "adapted": adapted,
                    "source_candidate_id": row["source_candidate_id"], "source": row["source"],
                    "split_group": row["split_group"], "provider": "openrouter", "model": args.model,
                    "prompt_version": args.prompt_version, "usage": payload.get("usage") or {},
                    "attempts": attempt + 1, "status": "ok"}
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(min(20, 2 ** attempt) * (0.8 + random.random() * 0.4))
    return {"id": row["id"], "model": args.model, "status": "failed", "error": last_error}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=BASE / "adapted_pilot_30.plan.json")
    ap.add_argument("--out", type=Path, default=BASE / "adapted_pilot_30.sol.jsonl")
    ap.add_argument("--model", default="openai/gpt-5.6-sol")
    ap.add_argument("--prompt", type=Path,
                    default=REPO / "annotation/emotion_gold_v1/system_adapt.txt")
    ap.add_argument("--prompt-version", default="emotion-gold-v1-adapt-1")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-id", action="append", default=[],
                    help="regenerate an id even if already successful; repeatable")
    args = ap.parse_args()
    global PROMPT
    PROMPT = args.prompt.read_text(encoding="utf-8")
    rows = json.loads(args.plan.read_text(encoding="utf-8"))["rows"]
    if args.dry_run:
        print(f"rows={len(rows)} prompt_chars={len(PROMPT)}")
        return 0
    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("missing OPENROUTER_API_KEY")
    done = {json.loads(line)["id"] for line in args.out.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("status") == "ok"} if args.out.exists() else set()
    force_ids = set(args.force_id)
    work = [row for row in rows if (row["id"] in force_ids if force_ids
                                    else row["id"] not in done)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as fh:
        completed = 0
        def run(row):
            nonlocal completed
            result = call(row, args, key)
            with LOCK:
                fh.write(json.dumps(result, ensure_ascii=False) + "\n"); fh.flush()
                completed += 1
                if completed % 25 == 0 or result["status"] == "failed":
                    print(f"[{completed}/{len(work)}] {row['id']} {result['status']}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, work))
    canonicalize(args.out)
    print(f"completed={len(work)} skipped={len(done)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
