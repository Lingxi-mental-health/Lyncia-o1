#!/usr/bin/env python3
"""Select a balanced generation batch from the remaining adapted plan."""

from __future__ import annotations

import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"

def select(rows: list[dict], size: int) -> list[dict]:
    labels = list(dict.fromkeys(row["label"] for row in rows))
    pools = defaultdict(list)
    for row in rows: pools[row["label"]].append(row)
    chosen=[]; styles=Counter(); scenarios=Counter(); genders=Counter(); ages=Counter(); per_label=Counter()
    while len(chosen)<size:
        available=[label for label in labels if pools[label]]
        if not available: raise ValueError("not enough remaining rows")
        label=min(available,key=lambda x:(per_label[x],labels.index(x)))
        row=min(pools[label],key=lambda x:(styles[x["interaction_style"]],
                                           scenarios[x["target_scenario"]],
                                           genders[x["speaker"]["gender"]],
                                           ages[x["speaker"]["age_group"]],x["id"]))
        pools[label].remove(row); chosen.append(row); per_label[label]+=1
        styles[row["interaction_style"]]+=1; scenarios[row["target_scenario"]]+=1
        genders[row["speaker"]["gender"]]+=1; ages[row["speaker"]["age_group"]]+=1
    return chosen

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--plan",type=Path,default=BASE/"adapted_full.plan.json")
    ap.add_argument("--size",type=int,default=50); ap.add_argument("--batch",type=int,default=1)
    ap.add_argument("--out",type=Path,default=BASE/"adapted_batch_01_50.plan.json"); args=ap.parse_args()
    plan=json.loads(args.plan.read_text(encoding="utf-8")); remaining=[r for r in plan["rows"] if r["batch"]=="remaining"]
    rows=select(remaining,args.size)
    payload={"version":"emotion-gold-v1-adapted-batch-1","batch":args.batch,"total":len(rows),"rows":rows}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"total":len(rows),"labels":dict(Counter(r["label"] for r in rows)),
                      "gender":dict(Counter(r["speaker"]["gender"] for r in rows)),
                      "ages":dict(Counter(r["speaker"]["age_group"] for r in rows)),
                      "styles":dict(Counter(r["interaction_style"] for r in rows)),
                      "scenarios":dict(Counter(r["target_scenario"] for r in rows))},ensure_ascii=False))

if __name__=="__main__": main()
