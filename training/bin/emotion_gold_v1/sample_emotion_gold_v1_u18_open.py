#!/usr/bin/env python3
"""Open-recall one usable seeker turn per remaining explicit 13-17 dialogue."""

from __future__ import annotations

import argparse, hashlib, importlib.util, json, re
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]; BASE=REPO/"artifacts/emotion_gold_set_v1"
SPEC=importlib.util.spec_from_file_location("inv",REPO/"bin/emotion_gold_v1/inventory_emotion_gold_v1_sources.py")
inv=importlib.util.module_from_spec(SPEC); assert SPEC.loader; SPEC.loader.exec_module(inv)

def plan_dialogs(paths):
    out=set()
    for path in paths:
        payload=json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("rows",[]): out.add((row["source"]["corpus"],row["source"]["dialog_id"]))
    return out

def rank(row):
    text=row["text"]; ideal=15<=len(text)<=180
    key=f"{row['source']['corpus']}|{row['source']['dialog_id']}|{row['source']['turn_id']}"
    return (not ideal,not bool(row.get("context")),abs(len(text)-70),hashlib.sha256(key.encode()).hexdigest())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--exclude-plan",type=Path,action="append",default=[])
    ap.add_argument("--allow-old-train",action="store_true")
    ap.add_argument("--out",type=Path,default=BASE/"raw_candidates_u18_open.plan.json"); args=ap.parse_args()
    excluded=inv.old_gold_dialogs(REPO/"artifacts/emotion_sft/emotion_sft.gold.jsonl")|plan_dialogs(args.exclude_plan)
    if not args.allow_old_train:
        excluded |= inv.old_gold_dialogs(REPO/"artifacts/emotion_sft/emotion_sft.train.jsonl")
    roots=inv.parse_roots([]); by_dialog={}
    for row in inv.inventory(roots,["psyinsight","psycheval","smile"],excluded):
        match=re.search(r"(?<!\d)(\d{1,3})\s*岁",row.get("background", ""))
        if not match or not 13<=int(match.group(1))<=17: continue
        key=(row["source"]["corpus"],row["source"]["dialog_id"])
        if key not in by_dialog or rank(row)<rank(by_dialog[key]): by_dialog[key]=row
    rows=[]
    for index,row in enumerate(sorted(by_dialog.values(),key=lambda x:(x["source"]["corpus"],x["source"]["dialog_id"])),1):
        rows.append({**row,"id":f"rawu18-{index:04d}","recall_label":None,
                     "recall_rule":"u18-open-v1","demographic_recall":"explicit_13-17",
                     "status":"planned_for_blind_relabel"})
    payload={"version":"emotion-gold-v1-u18-open-recall-1","rows":rows,"total":len(rows)}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"rows":len(rows),"corpora":{c:sum(r["source"]["corpus"]==c for r in rows) for c in ('psyinsight','psycheval','smile')}},ensure_ascii=False))

if __name__=="__main__": main()
