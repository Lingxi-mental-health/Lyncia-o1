#!/usr/bin/env python3
"""Locally prescreen and stratify expanded raw candidates before model labeling."""

from __future__ import annotations

import argparse, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]; BASE=REPO/"artifacts/emotion_gold_set_v1"
DEFAULT_INPUTS=(BASE/"raw_candidates_expansion_4500.plan.json",
                BASE/"raw_candidates_u18_open.plan.json",
                BASE/"raw_candidates_old_train_reclaim.plan.json",
                BASE/"raw_candidates_u18_old_train_open.plan.json")
PII=(re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),re.compile(r"(?<!\d)\d{17}[0-9Xx](?!\d)"),
     re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
     re.compile(r"https?://\S+|www\.\S+"),
     re.compile(r"(?:微信|QQ|qq|手机号|电话)(?:号|号码)?[：:]?\s*[A-Za-z0-9_-]{5,}"))
SCENARIO_PATTERNS=(
    ("学业校园",re.compile(r"学校|大学|高中|初中|老师|同学|考试|成绩|作业|导师|上课|毕业|校园")),
    ("职场就业",re.compile(r"工作|公司|领导|同事|上班|加班|辞职|求职|面试|职业")),
    ("亲密关系",re.compile(r"男朋友|女朋友|恋爱|对象|表白|分手|伴侣|前任|约会")),
    ("婚姻家庭",re.compile(r"丈夫|妻子|老公|老婆|结婚|婚姻|离婚|婆婆|岳父|岳母")),
    ("亲子育儿",re.compile(r"孩子|儿子|女儿|育儿|当爸爸|当妈妈|家长")),
    ("原生家庭",re.compile(r"父母|爸爸|妈妈|父亲|母亲|哥哥|姐姐|弟弟|妹妹|家里")),
    ("社交人际",re.compile(r"朋友|人际|社交|室友|被排挤|相处|关系")),
    ("健康疾病",re.compile(r"医院|医生|疾病|生病|症状|睡眠|失眠|身体|吃药|治疗")),
    ("丧失哀伤",re.compile(r"去世|离世|死亡|葬礼|失去亲人|过世")),
    ("经济生活",re.compile(r"钱|收入|房租|欠债|经济|贷款|开销")),
    ("自我评价",re.compile(r"没用|不配|自卑|自信|评价自己|讨厌自己|能力")),
)

def age(background):
    m=re.search(r"(?<!\d)(\d{1,3})\s*岁",background or "")
    return int(m.group(1)) if m else None

def features(row):
    background=row.get("background","") or ""; value=age(background)
    if value is None: age_group="missing"
    elif 13<=value<=17: age_group="13-17"
    elif value<=24: age_group="18-24"
    elif value<=39: age_group="25-39"
    elif value<=59: age_group="40-59"
    elif value<=100: age_group="60+"
    else: age_group="invalid"
    female=bool(re.search(r"(?:女性|女生|女士|岁女)",background)); male=bool(re.search(r"(?:男性|男生|男士|岁男)",background))
    gender="female" if female and not male else ("male" if male and not female else "missing")
    context="\n".join(x.get("text","") for x in row.get("context",[]))
    text="\n".join((str(row.get("topic") or ""),background,context,row.get("text", "")))
    scenario=next((name for name,pattern in SCENARIO_PATTERNS if pattern.search(text)),"其他")
    return {"age_group":age_group,"gender":gender,"scenario_recall":scenario}

def hard_flags(row):
    text=row.get("text","").strip(); flags=[]
    if len(text)<4: flags.append("too_short")
    if len(text)>500: flags.append("too_long")
    joined="\n".join([row.get("background","") or "",text]+[x.get("text","") for x in row.get("context",[])])
    if any(p.search(joined) for p in PII): flags.append("privacy_risk")
    if not re.search(r"[\u4e00-\u9fff]",text): flags.append("no_chinese")
    value=age(row.get("background"))
    if value is not None and not 13<=value<=100: flags.append("age_out_of_scope")
    return flags

def quality_key(row):
    text=row["text"]; context=row.get("context") or []
    source=row["source"]
    digest=hashlib.sha256(f"{source['corpus']}|{source['dialog_id']}|{source['turn_id']}".encode()).hexdigest()
    return (len(context)<5,not 8<=len(text)<=220,abs(len(text)-70),digest)

def select(rows,target_per_label=180):
    clean=[]; rejected=[]
    for row in rows:
        flags=hard_flags(row)
        if flags: rejected.append({"source":row["source"],"flags":flags})
        else: clean.append(row)
    minors=[r for r in clean if age(r.get("background")) is not None and 13<=age(r.get("background"))<=17]
    selected={ (r["source"]["corpus"],r["source"]["dialog_id"]):r for r in minors }
    for row in clean: row["prescreen_features"]=features(row)
    labels=[x for x in dict.fromkeys(r.get("recall_label") for r in clean) if x]
    for label in labels:
        already=sum(r.get("recall_label")==label for r in selected.values())
        pool=[]
        for row in clean:
            key=(row["source"]["corpus"],row["source"]["dialog_id"])
            if row.get("recall_label")==label and key not in selected: pool.append(row)
        need=max(0,target_per_label-already)
        counts={name:Counter() for name in ("age_group","gender","scenario_recall","corpus")}
        for row in selected.values():
            if row.get("recall_label")!=label: continue
            f=row["prescreen_features"]
            for name in ("age_group","gender","scenario_recall"): counts[name][f[name]]+=1
            counts["corpus"][row["source"]["corpus"]]+=1
        while need and pool:
            row=min(pool,key=lambda r:(counts["scenario_recall"][r["prescreen_features"]["scenario_recall"]],
                                       counts["age_group"][r["prescreen_features"]["age_group"]],
                                       counts["gender"][r["prescreen_features"]["gender"]],
                                       counts["corpus"][r["source"]["corpus"]],quality_key(r)))
            pool.remove(row); key=(row["source"]["corpus"],row["source"]["dialog_id"]); selected[key]=row; need-=1
            f=row["prescreen_features"]
            for name in ("age_group","gender","scenario_recall"): counts[name][f[name]]+=1
            counts["corpus"][row["source"]["corpus"]]+=1
    # Explicit male metadata is scarcer than explicit female metadata. Add clean,
    # unused male rows until the explicit-gender counts match, stratifying the
    # supplement by recall label, age and scenario.
    gender_counts=Counter(r["prescreen_features"]["gender"] for r in selected.values())
    supplement_counts={name:Counter() for name in ("label","age_group","scenario_recall")}
    for row in selected.values():
        supplement_counts["label"][row.get("recall_label") or "open"]+=1
        supplement_counts["age_group"][row["prescreen_features"]["age_group"]]+=1
        supplement_counts["scenario_recall"][row["prescreen_features"]["scenario_recall"]]+=1
    male_pool=[]
    for row in clean:
        key=(row["source"]["corpus"],row["source"]["dialog_id"])
        if key not in selected and row["prescreen_features"]["gender"]=="male": male_pool.append(row)
    need=max(0,gender_counts["female"]-gender_counts["male"])
    while need and male_pool:
        row=min(male_pool,key=lambda r:(supplement_counts["label"][r.get("recall_label") or "open"],
                                        supplement_counts["age_group"][r["prescreen_features"]["age_group"]],
                                        supplement_counts["scenario_recall"][r["prescreen_features"]["scenario_recall"]],
                                        quality_key(r)))
        male_pool.remove(row); key=(row["source"]["corpus"],row["source"]["dialog_id"]); selected[key]=row; need-=1
        supplement_counts["label"][row.get("recall_label") or "open"]+=1
        supplement_counts["age_group"][row["prescreen_features"]["age_group"]]+=1
        supplement_counts["scenario_recall"][row["prescreen_features"]["scenario_recall"]]+=1
    result=sorted(selected.values(),key=lambda r:(str(r.get("recall_label")),quality_key(r)))
    for i,row in enumerate(result,1):
        row["original_candidate_id"]=row["id"]; row["id"]=f"scan2-{i:05d}"; row["prescreen"]="local-v1"
    return result,rejected

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",type=Path,action="append",default=[])
    ap.add_argument("--per-label",type=int,default=180); ap.add_argument("--out",type=Path,default=BASE/"raw_candidates_prescreen.plan.json")
    ap.add_argument("--rejected-out",type=Path,default=BASE/"raw_candidates_prescreen.rejected.jsonl"); args=ap.parse_args()
    paths=args.input or list(DEFAULT_INPUTS); rows=[]
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            rows.append({**row,"recall_batch":path.stem})
    selected,rejected=select(rows,args.per_label)
    payload={"version":"emotion-gold-v1-expansion-prescreen-1","input_rows":len(rows),"total":len(selected),"rows":selected}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    args.rejected_out.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rejected),encoding="utf-8")
    print(json.dumps({"input":len(rows),"selected":len(selected),"rejected":len(rejected),
        "labels":dict(Counter(r.get("recall_label") or "open" for r in selected)),
        "corpora":dict(Counter(r["source"]["corpus"] for r in selected)),
        "age_groups":dict(Counter(r["prescreen_features"]["age_group"] for r in selected)),
        "genders":dict(Counter(r["prescreen_features"]["gender"] for r in selected)),
        "scenario_recall":dict(Counter(r["prescreen_features"]["scenario_recall"] for r in selected)),
        "minor":sum(age(r.get("background")) is not None and 13<=age(r.get("background"))<=17 for r in selected)},ensure_ascii=False))

if __name__=="__main__": main()
