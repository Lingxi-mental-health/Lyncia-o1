#!/usr/bin/env python3
"""Generate demographic repairs with Sol."""

from __future__ import annotations
import argparse, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

REPO=Path(__file__).resolve().parents[2]; BASE=REPO/"artifacts/emotion_gold_set_v1"
PROMPT=(REPO/"annotation/emotion_gold_v1/system_demographic_repair.txt").read_text(encoding="utf-8")
ROLES=["Supporter","Seeker","Supporter","Seeker","Supporter"]; SCENARIOS={"学业校园","职场就业","亲密关系","婚姻家庭","亲子育儿","原生家庭","社交人际","健康疾病","丧失哀伤","经济生活","自我评价","其他"}; LOCK=threading.Lock()

def dotenv():
    for p in (REPO.parent/".env",REPO/".env"):
        if p.is_file():
            for line in p.read_text(encoding="utf-8",errors="ignore").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    k,v=line.split("=",1); k=k.strip()
                    if k.replace("_","").isalnum(): os.environ.setdefault(k,v.strip().strip("'\""))

def strip(s):
    m=re.match(r"^```(?:json)?\s*(.*?)\s*```$",s.strip(),re.S); return m.group(1) if m else s.strip()

def validate(v,r):
    fields={"background","context","text","case_scenario","change_summary","demographic_adaptation"}; e=[]
    if set(v)!=fields: e.append("fields")
    c=v.get("context");
    if not isinstance(c,list) or len(c)!=5 or [x.get("speaker") for x in c]!=ROLES or any(not x.get("text") for x in c): e.append("context")
    if not isinstance(v.get("text"),str) or not 12<=len(v.get("text","").strip())<=120: e.append("text")
    t=r["target"]; prefix=f"{t['speaker']['age']}岁{'女性' if t['speaker']['gender']=='female' else '男性'}，"
    if not isinstance(v.get("background"),str) or not v["background"].startswith(prefix): e.append("demographic prefix")
    if v.get("case_scenario") not in SCENARIOS: e.append("scenario")
    d=v.get("demographic_adaptation")
    if not isinstance(d,dict) or set(d)!={"kept_core","migrated_details","discarded_conflicts"} or any(not isinstance(d.get(k),list) for k in ("kept_core","migrated_details","discarded_conflicts")): e.append("adaptation")
    return e

def call(r,args,key):
    last=""
    for a in range(args.retries+1):
        try:
            q=requests.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},json={"model":args.model,"messages":[{"role":"system","content":PROMPT},{"role":"user","content":json.dumps(r,ensure_ascii=False)}],"response_format":{"type":"json_object"},"temperature":0.35},timeout=args.timeout)
            if q.status_code!=200: raise RuntimeError(f"HTTP {q.status_code}: {q.text[:400]}")
            p=q.json(); v=json.loads(strip(p["choices"][0]["message"]["content"])); errs=validate(v,r)
            if errs: raise ValueError(",".join(errs))
            return {**{k:r[k] for k in ("id","method","target","source_candidate_id","split_group")},"repaired":v,"audit_basis":r["audit"],"provider":"openrouter","model":args.model,"prompt_version":"emotion-gold-v1-demographic-repair-1","usage":p.get("usage") or {},"attempts":a+1,"status":"ok"}
        except Exception as ex:
            last=f"{type(ex).__name__}: {ex}"
            if a<args.retries: time.sleep(min(20,2**a)*(0.8+random.random()*0.4))
    return {"id":r["id"],"status":"failed","error":last}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--plan",type=Path,default=BASE/"demographic_repair_smoke10.plan.json"); ap.add_argument("--out",type=Path,default=BASE/"demographic_repair_smoke10.sol.jsonl"); ap.add_argument("--model",default="openai/gpt-5.6-sol"); ap.add_argument("--workers",type=int,default=5); ap.add_argument("--retries",type=int,default=3); ap.add_argument("--timeout",type=int,default=240); args=ap.parse_args()
    rows=json.loads(args.plan.read_text())["rows"]; dotenv(); key=os.environ.get("OPENROUTER_API_KEY","")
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
