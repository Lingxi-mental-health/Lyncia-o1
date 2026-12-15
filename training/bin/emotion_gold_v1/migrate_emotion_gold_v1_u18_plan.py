#!/usr/bin/env python3
"""Build the official U18-aware gap plan around locked completed candidates."""

from __future__ import annotations

import argparse, importlib.util, json
from collections import Counter, defaultdict
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]; BASE=REPO/"artifacts/emotion_gold_set_v1"
SPEC=importlib.util.spec_from_file_location("gold_plan",REPO/"bin/emotion_gold_v1/build_emotion_gold_v1_plan.py")
gold_plan=importlib.util.module_from_spec(SPEC); assert SPEC.loader; SPEC.loader.exec_module(gold_plan)
SCENARIOS=("学业校园","职场就业","亲密关系","婚姻家庭","亲子育儿","原生家庭","社交人际",
           "健康疾病","丧失哀伤","经济生活","自我评价","其他")

def jsonl(path): return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",type=Path,default=BASE/"gap_plan.json"); args=ap.parse_args()
    raw=jsonl(BASE/"raw_pool.consolidated.jsonl"); raw_by_id={r["id"]:r for r in raw}
    completed=[]
    for name in ("direct_candidates.jsonl","adapted_pilot_30.candidates.jsonl"):
        completed += jsonl(BASE/name)
    audit=json.loads((BASE/"u18_migration_report.json").read_text(encoding="utf-8"))
    retired_ids={x for cell in audit["excess_cells"] for x in cell["proposed_retire_or_rework"]}
    retained=[r for r in completed if r["id"] not in retired_ids]
    retired=[r for r in completed if r["id"] in retired_ids]
    (BASE/"u18_locked_candidates.jsonl").write_text(
        "".join(json.dumps({**r,"migration_status":"locked"},ensure_ascii=False)+"\n" for r in retained),
        encoding="utf-8")
    (BASE/"direct_candidates.u18_active.jsonl").write_text(
        "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in retained
                if r["construction"]["method"]=="direct"),encoding="utf-8")
    (BASE/"u18_retired_or_rework.jsonl").write_text(
        "".join(json.dumps({**r,"migration_status":"retired_or_rework","migration_reason":"u18_quota_rebalance"},ensure_ascii=False)+"\n" for r in retired),encoding="utf-8")

    proposed=json.loads((BASE/"gap_plan.u18_proposed.json").read_text(encoding="utf-8"))["rows"]
    desired_methods=Counter((r["label"],r["method"]) for r in proposed)
    used_sources={r["construction"]["source_candidate_id"] for r in retained}
    output=[]; occupied_ids=set(); occupied_cells=Counter(); method_counts=Counter()
    for r in retained:
        sid=r["construction"]["source_candidate_id"]; source_row=raw_by_id[sid]
        method=r["construction"]["method"]
        output.append({"id":r["id"],"label":r["label"],"speaker":r["speaker"],"method":method,
                       "source_candidate_id":sid,"source_speaker":source_row["speaker"],
                       "source":source_row["source"],"source_utterance_scenario":source_row["utterance_scenario"],
                       "source_case_scenario":source_row["case_scenario"],"target_scenario":r["target_scenario"],
                       "scenario_assignment":"locked_completed","split_group":r["split_group"],
                       "status":"completed_candidate"})
        occupied_ids.add(r["id"]); occupied_cells[(r["label"],r["speaker"]["gender"],r["speaker"]["age_group"])]+=1
        method_counts[(r["label"],method)]+=1

    pools=defaultdict(list)
    for r in raw:
        if r["disposition"]=="adaptation_source" and r["id"] not in used_sources: pools[r["label"]].append(r)
    slots=[]
    for li,label in enumerate(gold_plan.LABELS):
        unused_ids=[f"egv1-{gold_plan.LABEL_SLUGS[label]}-{i:03d}" for i in range(1,101)
                    if f"egv1-{gold_plan.LABEL_SLUGS[label]}-{i:03d}" not in occupied_ids]
        cursor=0
        for gi,(group,total) in enumerate(gold_plan.AGE_QUOTA):
            female_n=gold_plan.female_count(li,gi,total)
            for gender,n in (("female",female_n),("male",total-female_n)):
                missing=n-occupied_cells[(label,gender,group)]
                if missing<0: raise ValueError(f"locked records exceed quota: {label}/{gender}/{group}")
                ages=gold_plan.slot_ages(group,missing)
                for age in ages:
                    slots.append({"id":unused_ids[cursor],"label":label,
                                  "speaker":{"gender":gender,"age":age,"age_group":group}}); cursor+=1
        if cursor!=len(unused_ids): raise ValueError(f"id/slot mismatch for {label}")

    scene_counts=defaultdict(Counter)
    for r in output: scene_counts[r["label"]][r["target_scenario"]]+=1
    for slot in slots:
        label=slot["label"]
        need_adapt=desired_methods[(label,"adapted")]-method_counts[(label,"adapted")]
        source_row=None
        if need_adapt>0 and pools[label]:
            source_row=min(pools[label],key=lambda r:(scene_counts[label][r["utterance_scenario"]["scenario"]],r["id"]))
            pools[label].remove(source_row); method="adapted"; method_counts[(label,method)]+=1
            scene=source_row["utterance_scenario"]["scenario"]; used_sources.add(source_row["id"])
        else:
            method="synthetic"; method_counts[(label,method)]+=1
            scene=min(SCENARIOS,key=lambda x:(scene_counts[label][x],SCENARIOS.index(x)))
        scene_counts[label][scene]+=1
        output.append({**slot,"method":method,"source_candidate_id":source_row["id"] if source_row else None,
                       "source_speaker":source_row["speaker"] if source_row else None,
                       "source":source_row["source"] if source_row else None,
                       "source_utterance_scenario":source_row["utterance_scenario"] if source_row else None,
                       "source_case_scenario":source_row["case_scenario"] if source_row else None,
                       "target_scenario":scene,"scenario_assignment":"inherited" if source_row else "planned",
                       "split_group":source_row["split_group"] if source_row else f"synthetic:{label}:{slot['id']}",
                       "status":"planned"})
    output.sort(key=lambda r:(gold_plan.LABELS.index(r["label"]),r["id"]))
    errors=gold_plan.validate({"rows":output})
    if errors: raise ValueError("\n".join(errors))
    if len({r["id"] for r in output})!=1500: raise ValueError("duplicate ids")
    if len([r for r in output if r["status"]=="completed_candidate"])!=127: raise ValueError("locked count")
    payload={"version":"emotion-gold-v1-gap-plan-u18-locked-2","total":1500,"locked_completed":127,
             "retired_or_rework":5,"lexically_explicit_batch_rework":50,
             "methods":dict(Counter(r["method"] for r in output)),"rows":output}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:payload[k] for k in ("total","locked_completed","retired_or_rework",
                                             "lexically_explicit_batch_rework","methods")},ensure_ascii=False))

if __name__=="__main__": main()
