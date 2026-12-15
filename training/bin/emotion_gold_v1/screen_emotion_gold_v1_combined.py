#!/usr/bin/env python3
"""Blind Gemini screening for emotion, explicit demographics, and dual scenarios."""
from __future__ import annotations
import argparse, importlib.util, json, os, random, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

REPO=Path(__file__).resolve().parents[2]; BASE=REPO/"artifacts/emotion_gold_set_v1"
SPEC=importlib.util.spec_from_file_location("relabel",REPO/"bin/emotion_gold_v1/relabel_emotion_gold_v1.py")
rel=importlib.util.module_from_spec(SPEC); assert SPEC.loader; SPEC.loader.exec_module(rel)
PROMPT=(REPO/"annotation/emotion_gold_v1/system_screen_combined.txt").read_text(encoding="utf-8")
SCENARIOS={"学业校园","职场就业","亲密关系","婚姻家庭","亲子育儿","原生家庭","社交人际","健康疾病","丧失哀伤","经济生活","自我评价","其他"}; LOCK=threading.Lock()

def render(row):
    lines=[f"background：{row.get('background') or '（无）'}","","历史："]
    lines += [f"{x.get('speaker')}：{x.get('text')}" for x in (row.get("context") or [])] or ["（无）"]
    lines += ["","待标注话语：",row.get("text") or ""]
    return rel.scrub_pii("\n".join(lines))

def expected_group(age):
    if not isinstance(age,int) or not 13<=age<=100:return None
    return "13-17" if age<=17 else "18-24" if age<=24 else "25-39" if age<=39 else "40-59" if age<=59 else "60+"

def normalize_enums(v):
    """Normalize model spelling variants only; never infer missing metadata."""
    d=v.get("demographics")
    if not isinstance(d,dict):return v
    gender_map={"女性":"female","女":"female","男性":"male","男":"male","unknown":None,"未知":None,"不明":None,"":None}
    status_map={"明确":"explicit","显式":"explicit","部分":"partial","缺失":"missing","未知":"missing","不明":"missing"}
    if d.get("gender") in gender_map:d["gender"]=gender_map[d["gender"]]
    if d.get("metadata_status") in status_map:d["metadata_status"]=status_map[d["metadata_status"]]
    # age_group is a deterministic representation of the extracted age.
    d["age_group"]=expected_group(d.get("age"))
    return v

def validate(v,row):
    errors=[]
    if set(v)!={"emotion","demographics","case_scenario","utterance_scenario"}:errors.append("top fields")
    e=v.get("emotion") or {}; ef={"label","evidence","confusable_label","exclusion_reason","confidence","is_single_emotion","quality_flags"}
    if set(e)!=ef:errors.append("emotion fields")
    if e.get("label") not in rel.LABELS or e.get("confusable_label") not in rel.LABELS or e.get("label")==e.get("confusable_label"):errors.append("emotion labels")
    target=rel.scrub_pii(row.get("text") or "")
    if not isinstance(e.get("evidence"),str) or not e.get("evidence") or e.get("evidence") not in target:errors.append("emotion evidence")
    if e.get("confidence") not in {"high","medium","low"} or not isinstance(e.get("is_single_emotion"),bool):errors.append("emotion values")
    if not isinstance(e.get("quality_flags"),list) or any(x not in rel.FLAGS for x in e.get("quality_flags",[])):errors.append("flags")
    d=v.get("demographics") or {}; df={"age","age_group","gender","age_evidence","gender_evidence","metadata_status"}
    if set(d)!=df:errors.append("demographic fields")
    if d.get("gender") not in {None,"female","male"} or d.get("metadata_status") not in {"explicit","partial","missing"}:errors.append("demographic values")
    if expected_group(d.get("age"))!=d.get("age_group"):errors.append("age group")
    background=rel.scrub_pii(row.get("background") or "")
    for key in ("age_evidence","gender_evidence"):
        value=d.get(key)
        if value is not None and (not isinstance(value,str) or value not in background):errors.append(key)
    sf={"scenario","population_tags","life_event","evidence","confidence"}
    for key in ("case_scenario","utterance_scenario"):
        s=v.get(key) or {}
        if set(s)!=sf or s.get("scenario") not in SCENARIOS or s.get("confidence") not in {"high","medium","low"} or not isinstance(s.get("population_tags"),list):errors.append(key)
    return errors

def call(row,args,key):
    last=""; raw=""
    for attempt in range(args.retries+1):
        try:
            messages=[{"role":"system","content":PROMPT},{"role":"user","content":render(row)}]
            if raw and last:
                messages += [{"role":"assistant","content":raw},
                             {"role":"user","content":f"上一响应未通过 schema 校验：{last}。请仅按系统要求修正并重新输出完整 JSON；尤其注意 label 与 confusable_label 都只能是系统列出的15种情绪，且二者不同。"}]
            response=requests.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},json={"model":args.model,"messages":messages,"response_format":{"type":"json_object"},"temperature":0},timeout=args.timeout)
            if response.status_code!=200:raise RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
            payload=response.json(); raw=payload["choices"][0]["message"]["content"]; value=json.loads(rel.strip_fence(raw)); value=normalize_enums(value); errors=validate(value,row)
            if errors:raise ValueError("; ".join(errors))
            return {"id":row["id"],"annotation":value,"provider":"openrouter","model":args.model,"prompt_version":"emotion-gold-v1-combined-screen-1","usage":payload.get("usage") or {},"attempts":attempt+1,"status":"ok"}
        except Exception as exc:
            last=f"{type(exc).__name__}: {exc}"
            if attempt<args.retries:time.sleep(min(20,2**attempt)*(0.8+random.random()*0.4))
    return {"id":row["id"],"provider":"openrouter","model":args.model,"status":"failed","error":last,
            "raw_response":raw[:2000]}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--plan",type=Path,default=BASE/"raw_candidates_prescreen.plan.json"); ap.add_argument("--out",type=Path,default=BASE/"raw_candidates_prescreen.gemini37.jsonl"); ap.add_argument("--model",default="google/gemini-3.7-flash"); ap.add_argument("--workers",type=int,default=16); ap.add_argument("--retries",type=int,default=3); ap.add_argument("--timeout",type=int,default=180); ap.add_argument("--limit",type=int,default=0); ap.add_argument("--dry-run",action="store_true"); args=ap.parse_args()
    rows=json.loads(args.plan.read_text(encoding="utf-8"))["rows"]; rows=rows[:args.limit] if args.limit else rows
    if args.dry_run:print(f"rows={len(rows)} prompt_chars={len(PROMPT)} user_chars={sum(len(render(r)) for r in rows)}");return
    rel.load_dotenv(); key=os.environ.get("OPENROUTER_API_KEY","")
    if not key:raise SystemExit("missing OPENROUTER_API_KEY")
    done={json.loads(x)["id"] for x in args.out.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x).get("status")=="ok"} if args.out.exists() else set(); work=[r for r in rows if r["id"] not in done]; args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("a",encoding="utf-8") as fh:
        completed=0
        def run(row):
            nonlocal completed
            result=call(row,args,key)
            with LOCK:
                fh.write(json.dumps(result,ensure_ascii=False)+"\n");fh.flush();completed+=1
                if completed%50==0 or result["status"]=="failed":print(f"[{completed}/{len(work)}] {row['id']} {result['status']}",flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run,work))
    print(f"completed={len(work)} skipped={len(done)} out={args.out}")

if __name__=="__main__":main()
