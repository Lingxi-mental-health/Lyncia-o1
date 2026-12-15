#!/usr/bin/env python3
"""Independent Gemini review of repaired samples."""

from __future__ import annotations
import argparse, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

REPO=Path(__file__).resolve().parents[2]; BASE=REPO/"artifacts/emotion_gold_set_v1"
PROMPT=(REPO/"annotation/emotion_gold_v1/system_repair_review.txt").read_text(encoding="utf-8")
LABELS={"恐惧","愤怒","焦虑","羞耻","内疚","悲伤","抑郁","无望","孤独","困惑","麻木","无情绪表达","平静","积极","厌恶"}; BOOLS=("prior_issue_resolved","demographics_consistent","life_stage_consistent","is_current_emotion","is_single_emotion","scenario_consistent","context_coherent","difficulty_appropriate","tts_suitable"); FIELDS={"decision","observed_label","evidence","issues",*BOOLS}; LOCK=threading.Lock()

def dotenv():
    for p in (REPO.parent/".env",REPO/".env"):
        if p.is_file():
            for line in p.read_text(encoding="utf-8",errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    k,v=line.split("=",1); k=k.strip()
                    if k.replace("_","").isalnum(): os.environ.setdefault(k,v.strip().strip("'\""))
def strip(s):
    m=re.match(r"^```(?:json)?\s*(.*?)\s*```$",s.strip(),re.S); return m.group(1) if m else s.strip()
def valid(v,r):
    return set(v)==FIELDS and v.get("decision") in {"pass","revise","reject"} and v.get("observed_label") in LABELS and isinstance(v.get("evidence"),str) and v["evidence"] and v["evidence"] in r["repaired"]["text"] and all(isinstance(v.get(k),bool) for k in BOOLS) and isinstance(v.get("issues"),list)
def call(r,args,key):
    last=""
    for a in range(args.retries+1):
        try:
            q=requests.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},json={"model":args.model,"messages":[{"role":"system","content":PROMPT},{"role":"user","content":json.dumps(r,ensure_ascii=False)}],"response_format":{"type":"json_object"},"temperature":0},timeout=args.timeout)
            if q.status_code!=200: raise RuntimeError(f"HTTP {q.status_code}: {q.text[:400]}")
            p=q.json(); v=json.loads(strip(p["choices"][0]["message"]["content"]))
            if not valid(v,r): raise ValueError("invalid review")
            return {"id":r["id"],"review":v,"provider":"openrouter","model":args.model,"prompt_version":"emotion-gold-v1-repair-review-1","usage":p.get("usage") or {},"attempts":a+1,"status":"ok"}
        except Exception as e:
            last=f"{type(e).__name__}: {e}"
            if a<args.retries: time.sleep(min(20,2**a)*(0.8+random.random()*0.4))
    return {"id":r["id"],"status":"failed","error":last}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",type=Path,default=BASE/"demographic_repair_smoke10.sol.jsonl"); ap.add_argument("--out",type=Path,default=BASE/"demographic_repair_smoke10.gemini37.review.jsonl"); ap.add_argument("--model",default="google/gemini-3.7-flash"); ap.add_argument("--workers",type=int,default=5); ap.add_argument("--retries",type=int,default=3); ap.add_argument("--timeout",type=int,default=180); args=ap.parse_args()
    rows=[json.loads(x) for x in args.input.read_text().splitlines() if x.strip() and json.loads(x).get("status")=="ok"]; dotenv(); key=os.environ.get("OPENROUTER_API_KEY","")
    if not key: raise SystemExit("missing key")
    done={x["id"] for x in map(json.loads,args.out.read_text().splitlines()) if x.get("status")=="ok"} if args.out.exists() else set(); work=[r for r in rows if r["id"] not in done]
    with args.out.open("a",encoding="utf-8") as fh:
        n=0
        def run(r):
            nonlocal n
            z=call(r,args,key)
            with LOCK: fh.write(json.dumps(z,ensure_ascii=False)+"\n"); fh.flush(); n+=1; print(f"[{n}/{len(work)}] {r['id']} {z['status']}",flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool: list(pool.map(run,work))
    print(f"completed={len(work)} skipped={len(done)} out={args.out}")
if __name__=="__main__": main()
