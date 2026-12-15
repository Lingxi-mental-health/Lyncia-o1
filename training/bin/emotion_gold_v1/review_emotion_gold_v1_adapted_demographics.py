#!/usr/bin/env python3
"""Source-aware demographic review for the 748 adapted candidates."""

from __future__ import annotations
import argparse, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

REPO=Path(__file__).resolve().parents[2]; BASE=REPO/"artifacts/emotion_gold_set_v1"
PROMPT=(REPO/"annotation/emotion_gold_v1/system_adapt_source_demographic_review.txt").read_text(encoding="utf-8")
LOCK=threading.Lock(); FIELDS={"decision","target_demographics_consistent","life_stage_consistent","source_migration_consistent","source_facts","generated_conflicts","issues"}

def load_dotenv():
    for path in (REPO.parent/".env",REPO/".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8",errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    k,v=line.split("=",1); k=k.strip()
                    if k.replace("_","").isalnum(): os.environ.setdefault(k,v.strip().strip("'\""))

def strip_fence(s):
    m=re.match(r"^```(?:json)?\s*(.*?)\s*```$",s.strip(),re.S); return m.group(1) if m else s.strip()

def validate(v):
    if set(v)!=FIELDS or v.get("decision") not in {"pass","revise","reject"}: return False
    if not all(isinstance(v.get(k),bool) for k in ("target_demographics_consistent","life_stage_consistent","source_migration_consistent")): return False
    return all(isinstance(v.get(k),list) and all(isinstance(x,str) for x in v[k]) for k in ("source_facts","generated_conflicts","issues"))

def render(r):
    return json.dumps({"id":r["id"],"target_speaker":r["speaker"],"original_source":r["source"],"generated":r["adapted"]},ensure_ascii=False)

def call(r,args,key):
    last=""
    for attempt in range(args.retries+1):
        try:
            q=requests.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},json={"model":args.model,"messages":[{"role":"system","content":PROMPT},{"role":"user","content":render(r)}],"response_format":{"type":"json_object"},"temperature":0},timeout=args.timeout)
            if q.status_code!=200: raise RuntimeError(f"HTTP {q.status_code}: {q.text[:400]}")
            p=q.json(); v=json.loads(strip_fence(p["choices"][0]["message"]["content"]))
            if not validate(v): raise ValueError("invalid review schema")
            return {"id":r["id"],"review":v,"provider":"openrouter","model":args.model,"prompt_version":"emotion-gold-v1-adapt-demographic-review-1","usage":p.get("usage") or {},"attempts":attempt+1,"status":"ok"}
        except Exception as e:
            last=f"{type(e).__name__}: {e}"
            if attempt<args.retries: time.sleep(min(20,2**attempt)*(0.8+random.random()*0.4))
    return {"id":r["id"],"status":"failed","error":last,"model":args.model}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",type=Path,default=BASE/"adapted_748.gemini37.demographic_review.jsonl"); ap.add_argument("--model",default="google/gemini-3.7-flash"); ap.add_argument("--workers",type=int,default=12); ap.add_argument("--retries",type=int,default=3); ap.add_argument("--timeout",type=int,default=180); args=ap.parse_args()
    final=[json.loads(x) for x in (BASE/"emotion_gold_set_v1.candidates.jsonl").read_text().splitlines() if x.strip()]
    wanted={r["construction"].get("source_candidate_id") for r in final if r["construction"]["method"]=="adapted"}
    pool=[]
    for path in (BASE/"adapted_pilot_30.template_heavy.sol.jsonl",BASE/"adapted_difficulty_720.sol.jsonl"):
        pool += [json.loads(x) for x in path.read_text().splitlines() if x.strip() and json.loads(x).get("status")=="ok"]
    rows=[]; seen=set()
    for r in pool:
        sid=r.get("source_candidate_id")
        if sid in wanted and sid not in seen: rows.append(r); seen.add(sid)
    if len(rows)!=748: raise SystemExit(f"expected 748 joined rows, got {len(rows)}")
    load_dotenv(); key=os.environ.get("OPENROUTER_API_KEY","")
    if not key: raise SystemExit("missing OPENROUTER_API_KEY")
    done=set()
    if args.out.exists(): done={x["id"] for x in map(json.loads,args.out.read_text().splitlines()) if x.get("status")=="ok"}
    work=[r for r in rows if r["id"] not in done]; args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("a",encoding="utf-8") as fh:
        n=0
        def run(r):
            nonlocal n
            z=call(r,args,key)
            with LOCK:
                fh.write(json.dumps(z,ensure_ascii=False)+"\n"); fh.flush(); n+=1
                if n%25==0 or n==len(work) or z["status"]!="ok": print(f"[{n}/{len(work)}] {r['id']} {z['status']}",flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as poolx: list(poolx.map(run,work))
    print(f"completed={len(work)} skipped={len(done)} out={args.out}")

if __name__=="__main__": main()
