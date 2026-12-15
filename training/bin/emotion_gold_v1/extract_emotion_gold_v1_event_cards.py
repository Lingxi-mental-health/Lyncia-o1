#!/usr/bin/env python3
"""Extract neutral event cards from grounded-generation source evidence."""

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
PROMPT_PATH = REPO / "annotation/emotion_gold_v1/system_event_card.txt"
SCENARIOS = {"学业校园", "职场就业", "亲密关系", "婚姻家庭", "亲子育儿", "原生家庭",
             "社交人际", "健康疾病", "丧失哀伤", "经济生活", "自我评价", "其他"}
LOCK = threading.Lock()
AFFECT = re.compile(r"害怕|恐惧|焦虑|担心|紧张|愤怒|生气|厌恶|恶心|羞耻|羞愧|内疚|愧疚|悲伤|伤心|抑郁|低落|绝望|无望|孤独|困惑|迷茫|麻木|平静|开心|高兴|手心|心跳|胸口|发抖|出汗|想哭")


def load_dotenv():
    for path in (REPO.parent / ".env", REPO / ".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    if key.strip().replace("_", "").isalnum():
                        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def strip_fence(text: str) -> str:
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text.strip(), re.S)
    return match.group(1) if match else text.strip()


def input_payload(row: dict) -> str:
    source = row["source"]
    evidence = source.get("text")
    if evidence is None:
        evidence = source.get("event_evidence", {}).get(row["target_scenario"], source["background"])
    return json.dumps({"target_scenario": row["target_scenario"],
                       "source_background": source["background"],
                       "source_event_evidence": evidence,
                       "source_topic": source.get("topic", "未知")}, ensure_ascii=False)


def row_id(row: dict) -> str:
    return row.get("id") or row["slot_id"]


def source_provenance(row: dict) -> dict:
    source = row["source"]
    return {"source_candidate_id": row.get("source_candidate_id") or source["source_candidate_id"],
            "split_group": row.get("split_group") or source["split_group"],
            "corpus": source["corpus"], "dialog_id": source["dialog_id"]}


def canonicalize(path: Path) -> None:
    """Keep one row per slot, preferring the latest successful attempt."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen, order = {}, []
    for row in rows:
        slot_id = row["slot_id"]
        if slot_id not in chosen:
            order.append(slot_id)
        if slot_id not in chosen or row.get("status") == "ok":
            chosen[slot_id] = row
    path.write_text("".join(json.dumps(chosen[slot_id], ensure_ascii=False) + "\n"
                            for slot_id in order), encoding="utf-8")


def validate(card: dict, row: dict) -> list[str]:
    expected = {"support_level", "people_relation", "anchor_facts", "life_context",
                "missing_details", "allowed_enrichment", "forbidden_additions",
                "scenario", "factual_basis"}
    errors = []
    if set(card) != expected:
        errors.append("invalid fields")
    if card.get("support_level") not in {"strong", "partial", "weak"}:
        errors.append("invalid support_level")
    if card.get("scenario") != row["target_scenario"] or card.get("scenario") not in SCENARIOS:
        errors.append("scenario mismatch")
    for key in ("people_relation", "life_context"):
        if not isinstance(card.get(key), str):
            errors.append(f"{key} must be string")
    for key, minimum in (("anchor_facts", 1), ("missing_details", 0),
                         ("allowed_enrichment", 1), ("forbidden_additions", 1)):
        value = card.get(key)
        if not isinstance(value, list) or not minimum <= len(value) <= 4:
            errors.append(f"{key} must contain {minimum}..4 rows")
    if not isinstance(card.get("factual_basis"), list) or not 1 <= len(card.get("factual_basis", [])) <= 3:
        errors.append("factual_basis must contain 1..3 rows")
    neutral = " ".join(str(card.get(k, "")) for k in ("people_relation", "life_context"))
    for key in ("anchor_facts", "missing_details", "allowed_enrichment", "factual_basis"):
        neutral += " " + " ".join(map(str, card.get(key, [])))
    if AFFECT.search(neutral):
        errors.append("affect or bodily-reaction leakage")
    return errors


def call(row: dict, args, prompt: str, key: str) -> dict:
    last_error = ""
    for attempt in range(args.retries + 1):
        try:
            response = requests.post("https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": args.model, "messages": [{"role": "system", "content": prompt},
                      {"role": "user", "content": input_payload(row)}],
                      "response_format": {"type": "json_object"}, "temperature": 0.1}, timeout=args.timeout)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
            payload = response.json()
            card = json.loads(strip_fence(payload["choices"][0]["message"]["content"]))
            errors = validate(card, row)
            if errors:
                raise ValueError("; ".join(errors))
            return {"slot_id": row_id(row), "target_scenario": row["target_scenario"],
                    "event_card": card, "source": source_provenance(row), "provider": "openrouter",
                    "model": args.model, "prompt_version": args.prompt_version,
                    "usage": payload.get("usage") or {}, "attempts": attempt + 1, "status": "ok"}
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(min(15, 2 ** attempt) * (0.8 + random.random() * 0.4))
    return {"slot_id": row_id(row), "model": args.model, "status": "failed", "error": last_error}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=BASE / "grounded_generation_smoke15.plan.json")
    ap.add_argument("--out", type=Path, default=BASE / "grounded_event_cards.smoke15.sol.jsonl")
    ap.add_argument("--model", default="openai/gpt-5.6-sol")
    ap.add_argument("--prompt-version", default="emotion-gold-v1-event-card-2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    rows = json.loads(args.plan.read_text(encoding="utf-8"))["rows"]
    if args.dry_run:
        print(f"rows={len(rows)} prompt_chars={len(prompt)}")
        return
    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("missing OPENROUTER_API_KEY")
    done = {json.loads(x)["slot_id"] for x in args.out.read_text(encoding="utf-8").splitlines()
            if x.strip() and json.loads(x).get("status") == "ok"} if args.out.exists() else set()
    work = [r for r in rows if row_id(r) not in done]
    with args.out.open("a", encoding="utf-8") as handle:
        completed = 0
        def run(row):
            nonlocal completed
            result = call(row, args, prompt, key)
            with LOCK:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush(); completed += 1
                if completed % 25 == 0 or result["status"] == "failed":
                    print(f"[{completed}/{len(work)}] {row_id(row)} {result['status']}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, work))
    canonicalize(args.out)
    print(f"completed={len(work)} skipped={len(done)} out={args.out}")


if __name__ == "__main__":
    main()
