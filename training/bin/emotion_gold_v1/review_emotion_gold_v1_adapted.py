#!/usr/bin/env python3
"""Independent model review for adapted emotion-gold-v1 candidates."""

from __future__ import annotations

import argparse, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
PROMPT = (REPO / "annotation/emotion_gold_v1/system_adapt_review.txt").read_text(encoding="utf-8")
LABELS = {"恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑",
          "麻木", "无情绪表达", "平静", "积极", "厌恶"}
LOCK = threading.Lock()

def load_dotenv():
    for path in (REPO.parent / ".env", REPO / ".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    key, value = line.split("=", 1); key = key.strip()
                    if key.replace("_", "").isalnum(): os.environ.setdefault(key, value.strip().strip("'\""))

def strip_fence(text):
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text.strip(), re.S)
    return match.group(1) if match else text.strip()

def render(row):
    a = row["adapted"]
    return json.dumps({"target_label": row["label"], "target_speaker": row["speaker"],
                       "target_scenario": row["target_scenario"], "background": a["background"],
                       "context": a["context"], "text": a["text"]}, ensure_ascii=False)

def validate(v, row):
    fields = {"decision","observed_label","evidence","is_current_emotion","is_single_emotion",
              "demographics_consistent","scenario_consistent","context_coherent","tts_suitable","issues"}
    errors=[]
    if set(v) != fields: errors.append("invalid fields")
    if v.get("decision") not in {"pass","revise","reject"}: errors.append("invalid decision")
    if v.get("observed_label") not in LABELS: errors.append("invalid label")
    if not isinstance(v.get("evidence"),str) or v.get("evidence") not in row["adapted"]["text"]: errors.append("invalid evidence")
    for key in ("is_current_emotion","is_single_emotion","demographics_consistent","scenario_consistent","context_coherent","tts_suitable"):
        if not isinstance(v.get(key),bool): errors.append(f"{key} not bool")
    if not isinstance(v.get("issues"),list): errors.append("issues not list")
    return errors

def call(row,args,key):
    last=""
    for attempt in range(args.retries+1):
        try:
            response=requests.post("https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},
                json={"model":args.model,"messages":[{"role":"system","content":PROMPT},{"role":"user","content":render(row)}],
                      "response_format":{"type":"json_object"},"temperature":0},timeout=args.timeout)
            if response.status_code != 200: raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            payload=response.json(); vote=json.loads(strip_fence(payload["choices"][0]["message"]["content"]))
            errors=validate(vote,row)
            if errors: raise ValueError("; ".join(errors))
            return {"id":row["id"],"review":vote,"provider":"openrouter","model":args.model,
                    "prompt_version":"emotion-gold-v1-adapt-review-1","usage":payload.get("usage") or {},"attempts":attempt+1,"status":"ok"}
        except Exception as exc:
            last=f"{type(exc).__name__}: {exc}"
            if attempt<args.retries: time.sleep(min(20,2**attempt)*(0.8+random.random()*0.4))
    return {"id":row["id"],"model":args.model,"status":"failed","error":last}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",type=Path,default=BASE/"adapted_pilot_30.sol.jsonl")
    ap.add_argument("--out",type=Path,default=BASE/"adapted_pilot_30.gemini37.review.jsonl")
    ap.add_argument("--model",default="google/gemini-3.7-flash"); ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--retries",type=int,default=3); ap.add_argument("--timeout",type=int,default=180)
    ap.add_argument("--force-id",action="append",default=[],help="review an id even if already successful; repeatable"); args=ap.parse_args()
    latest={}
    for line in args.input.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item=json.loads(line)
            if item.get("status")=="ok": latest[item["id"]]=item
    rows=list(latest.values())
    load_dotenv(); key=os.environ.get("OPENROUTER_API_KEY","")
    if not key: raise SystemExit("missing OPENROUTER_API_KEY")
    done={json.loads(x)["id"] for x in args.out.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x).get("status")=="ok"} if args.out.exists() else set()
    force_ids=set(args.force_id)
    work=[r for r in rows if (r["id"] in force_ids if force_ids else r["id"] not in done)]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("a",encoding="utf-8") as fh:
        completed=0
        def run(row):
            nonlocal completed
            result=call(row,args,key)
            with LOCK:
                fh.write(json.dumps(result,ensure_ascii=False)+"\n"); fh.flush(); completed+=1
                print(f"[{completed}/{len(work)}] {row['id']} {result['status']}",flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool: list(pool.map(run,work))
    print(f"completed={len(work)} skipped={len(done)} out={args.out}")

if __name__ == "__main__": main()
