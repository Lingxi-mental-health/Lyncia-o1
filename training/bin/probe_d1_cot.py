#!/usr/bin/env python3
"""探针：能不能用底座自己的思维链给 D1（语音情绪）补 CoT，且不编造。

背景：`relax_sft` 训练包里 36% 的样本是「带音频 + 无思维链」，其中 4,096 条是 D1。
评测发现音频 SFT 后模型在音频 prompt 上空思维链 100%、指令跟随塌缩
（docs/bench_exp/bench_mmar_mmau_结果报告.md §3）。D1 当初不写 CoT 是对的——从一个 `angry`
标签推不出声学证据，硬写就是编造。

本探针验证一条不编造的路子：**拒绝采样蒸馏**。
  1) 用原始底座对 D1 音频推理，prompt 与训练时**逐字节一致**（问题在 system、
     `<audio>` 在 user），所以产出可以直接替换现有 D1 行、只是 target 多了 think 块；
  2) 只保留**结论命中原生标签**的链，其余丢弃。标签始终是 ground truth，
     只有推理层是模型生成的，且被标签过滤过 —— 不违反「标签优先」原则。

留存率（retention）就是这条路可行性的判据。

用法：
  # 1) 建包（从 relax_sft 抽 D1 样本，每源均衡取）
  python bin/probe_d1_cot.py build --n-per-source 50 --out /path/d1cot

  # 2) 推理（复用 8 卡链路；prompt 与训练同构，--prefill-think 默认开）
  torchrun --nproc_per_node=8 bin/eval_checkpoints_offline.py \\
      --ckpt <底座> --val /path/d1cot.jsonl --processor <底座> \\
      --out /path/pred.jsonl --max-new-tokens 3072
  cat /path/pred.jsonl.part* > /path/pred.jsonl

  # 3) 打分：留存率 + 思维链质量
  python bin/probe_d1_cot.py score --meta /path/d1cot.meta.jsonl --pred /path/pred.jsonl \\
      --keep /path/d1cot_kept.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.bench.lexicon import concepts  # noqa: E402
from harness_rl.bench.sample import read_jsonl, write_jsonl  # noqa: E402
from harness_rl.bench.scoring import split_think  # noqa: E402

D1_SOURCES = ("cremad", "esd", "chsims", "meld")

#: 原生标签 → 情绪概念（与 harness_rl/bench/lexicon.py 的概念 id 对齐）
LABEL_TO_CONCEPT = {
    "ang": "anger", "angry": "anger", "anger": "anger",
    "dis": "disgust", "disgust": "disgust",
    "fea": "fear", "fear": "fear",
    "hap": "happy", "happy": "happy", "joy": "happy",
    "neu": "neutral", "neutral": "neutral",
    "sad": "sad", "sadness": "sad",
    "sur": "surprise", "surprise": "surprise",
}
#: 极性族 —— chsims 只给极性标注，只能按族判
NEG_FAMILY = {"anger", "disgust", "fear", "anxiety", "sad", "depression", "shame",
              "numb", "boredom", "negative", "sarcasm"}
POS_FAMILY = {"happy", "positive"}
NEU_FAMILY = {"neutral"}
POLARITY_ZH = {"负面": NEG_FAMILY, "正面": POS_FAMILY, "中性": NEU_FAMILY}

#: 变体提问。基线 `orig` 用训练时的原句；`acoustic` 强制先描述声学观察、
#: 并明令不许复述内容语义——直接冲着「ASR→语义分析」这个失败模式去。
#: 注意：生成用的 prompt 不必等于训练用的 prompt（拒绝采样蒸馏的常规做法），
#: 真进训练包时把 system 换回原句即可。
VARIANT_PROMPT = {
    "acoustic": {
        "zh": ("你在做语音情绪判断。请先只描述你从这段语音里**听到**的声音特征："
               "音高的高低与走向、语速快慢、音量强弱、停顿、气息与颤抖、重音落点；"
               "**不要复述或分析说话内容的字面意思**。再据此推断说话人的情绪，"
               "最后用一到两句话给出结论。"),
        "en": ("You are judging emotion from speech. First describe ONLY what you HEAR in "
               "this audio: pitch level and contour, speaking rate, loudness, pauses, "
               "breathiness or tremor, stress placement. **Do not restate or analyse the "
               "literal meaning of what is said.** Then infer the speaker's emotion, and "
               "finish with a one-or-two-sentence conclusion."),
    },
}

#: 思维链里提到声学线索才算「听着说话」而不是「读转写文本猜」
CUE_RE = re.compile(
    r"音高|音调|语速|音量|停顿|颤|哽咽|气息|呼吸|重音|尖锐|低沉|上扬|下沉|拖长|急促|"
    r"沉重|轻快|绷|哑|抖|叹|吸气|语调|声线|音色|响度|"
    r"pitch|tone|tempo|pace|speed|volume|loud|soft|tremor|breath|shak|"
    r"interton|intonation|stress|sharp|flat|rais|quiver|sigh|whisper|strain", re.I)
#: 模型说自己听不到 —— 这类必须丢，否则会教模型推诿
REFUSE_RE = re.compile(r"无法听|听不到|没有音频|cannot hear|can't hear|no audio|unable to hear", re.I)


def gold_of(labels: dict) -> tuple[str, set[str], str]:
    """返回 (标签原文, 可接受的概念集合, 判定模式)。"""
    emo = labels.get("emotion")
    if emo:
        cid = LABEL_TO_CONCEPT.get(str(emo).strip().lower())
        if cid:
            return str(emo), {cid}, "emotion"
    pol = labels.get("emotion_polarity_audio") or labels.get("emotion_polarity_text")
    if pol and str(pol).strip() in POLARITY_ZH:
        return str(pol), POLARITY_ZH[str(pol).strip()], "polarity"
    return str(emo or pol or ""), set(), "unknown"


# ------------------------------------------------------------------- build --

def cmd_build(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    data, meta = root / "train.jsonl", root / "train.meta.jsonl"
    picked: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    with data.open(encoding="utf-8") as fd, meta.open(encoding="utf-8") as fm:
        for dl, ml in zip(fd, fm):
            m = json.loads(ml)
            if m.get("subblock") in D1_SOURCES:
                picked[m["subblock"]].append((json.loads(dl), m))
    rng = random.Random(args.seed)
    rows, metas = [], []
    for src in D1_SOURCES:
        pool = picked.get(src, [])
        # 按原生标签分层，避免抽成清一色 neutral
        by_lab: dict[str, list] = defaultdict(list)
        for d, m in pool:
            by_lab[gold_of(m.get("labels") or {})[0]].append((d, m))
        labs = sorted(by_lab)
        for v in by_lab.values():
            rng.shuffle(v)
        take, i = [], 0
        while len(take) < args.n_per_source and any(by_lab[l] for l in labs):
            l = labs[i % len(labs)]
            i += 1
            if by_lab[l]:
                take.append(by_lab[l].pop())
        print(f"[{src}] 池 {len(pool)} 条，抽 {len(take)} 条，标签分布 "
              f"{dict(Counter(gold_of(m.get('labels') or {})[0] for _, m in take))}")
        for d, m in take:
            gold, cset, mode = gold_of(m.get("labels") or {})
            msgs = [dict(x) for x in d["messages"]]
            if args.variant != "orig":
                # 只换 system（提问），user 的 <audio> 与音频绑定关系不动
                lang = "zh" if str(m.get("lang", "zh")).startswith("zh") else "en"
                for x in msgs:
                    if x["role"] == "system":
                        x["content"] = VARIANT_PROMPT[args.variant][lang]
            # 基线（orig）prompt 与训练时逐字节一致（system=提问，user=<audio>），
            # 产出的 target 可直接替换现有 D1 行
            rows.append({
                "messages": msgs,
                "audios": d["audios"],
                "case_id": f"{args.prefix}/{m['case_id']}",
                "block": "D1COT", "subblock": src, "source": src,
            })
            metas.append({
                "sample_id": f"{args.prefix}/{m['case_id']}", "subblock": src,
                "lang": m.get("lang", "zh"), "labels": m.get("labels"),
                "gold": gold, "gold_concepts": sorted(cset), "mode": mode,
                "ref_answer": d["messages"][-1]["content"],
                "audios": d["audios"],
                # 真进训练包时 system 要换回原句，所以两份都留着
                "messages": d["messages"], "gen_messages": msgs,
                "variant": args.variant, "orig_case_id": m["case_id"],
            })
    n1 = write_jsonl(f"{args.out}.jsonl", rows)
    n2 = write_jsonl(f"{args.out}.meta.jsonl", metas)
    print(f"[write] {args.out}.jsonl ({n1}) + {args.out}.meta.jsonl ({n2})")


# ------------------------------------------------------------------- score --

def _verdicts(meta_path: str, pred_path: str) -> dict[str, bool]:
    """orig_case_id -> 结论是否命中标签（截断/推诿/缺失都算 False）。配对比较用。"""
    out: dict[str, bool] = {}
    preds = {}
    p = Path(pred_path)
    for f in ([p] if p.exists() else sorted(p.parent.glob(p.name + ".part*"))):
        for r in read_jsonl(f):
            preds[r.get("case_id")] = r
    for m in read_jsonl(meta_path):
        pr = preds.get(m["sample_id"])
        key = m.get("orig_case_id") or m["sample_id"].split("/", 1)[-1]
        if not pr:
            out[key] = False
            continue
        think, spoken, trunc = split_think(pr.get("completion", ""))
        ok = (not trunc) and bool(spoken) and not REFUSE_RE.search(spoken + think)
        out[key] = bool(ok and (set(m["gold_concepts"]) & concepts(spoken)))
    return out


def cmd_score(args: argparse.Namespace) -> None:
    metas = {m["sample_id"]: m for m in read_jsonl(args.meta)}
    preds = {}
    p = Path(args.pred)
    files = [p] if p.exists() else sorted(p.parent.glob(p.name + ".part*"))
    for f in files:
        for r in read_jsonl(f):
            preds[r.get("case_id")] = r
    print(f"[load] meta {len(metas)} 条，预测 {len(preds)} 条")

    stat: Counter = Counter()
    per_src: dict[str, Counter] = defaultdict(Counter)
    kept, lens = [], []
    for sid, m in metas.items():
        pr = preds.get(sid)
        src = m["subblock"]
        per_src[src]["n"] += 1
        stat["n"] += 1
        if pr is None:
            stat["missing"] += 1
            per_src[src]["missing"] += 1
            continue
        think, spoken, trunc = split_think(pr.get("completion", ""))
        if trunc or not spoken:
            stat["truncated"] += 1
            per_src[src]["truncated"] += 1
            continue
        if REFUSE_RE.search(spoken) or REFUSE_RE.search(think):
            stat["refuse"] += 1
            per_src[src]["refuse"] += 1
            continue
        cset = set(m["gold_concepts"])
        pred_c = concepts(spoken)
        hit = bool(cset & pred_c)
        cue = bool(CUE_RE.search(think))
        stat["cue"] += cue
        per_src[src]["cue"] += cue
        lens.append(len(think))
        if not hit:
            stat["wrong"] += 1
            per_src[src]["wrong"] += 1
            continue
        # 结论命中标签 → 保留。另记是否提到声学线索（质量分层用）
        stat["hit"] += 1
        per_src[src]["hit"] += 1
        stat["hit_with_cue"] += cue
        per_src[src]["hit_with_cue"] += cue
        kept.append({
            "case_id": sid, "subblock": src, "lang": m["lang"],
            "labels": m["labels"], "gold": m["gold"],
            "audios": m["audios"],
            # 可直接进训练包的行：messages 同构，assistant 换成 think + 结论
            "messages": [
                *m["messages"][:-1],
                {"role": "assistant", "content": f"<think>\n{think}\n</think>\n\n{spoken}"},
            ],
            "cue": cue, "think_len": len(think), "ref_answer": m["ref_answer"],
        })

    n = max(stat["n"], 1)
    print(f"\n{'='*62}\n总计 {stat['n']} 条")
    print(f"  留存(结论命中标签)  {stat['hit']:4}  = {stat['hit']/n*100:5.1f}%   ← 可行性判据")
    print(f"    其中提到声学线索  {stat['hit_with_cue']:4}  = "
          f"{stat['hit_with_cue']/n*100:5.1f}%  (占留存 "
          f"{stat['hit_with_cue']/max(stat['hit'],1)*100:.1f}%)")
    print(f"  结论与标签不符      {stat['wrong']:4}  = {stat['wrong']/n*100:5.1f}%")
    print(f"  截断/无口语段        {stat['truncated']:4}  = {stat['truncated']/n*100:5.1f}%")
    print(f"  推诿(说听不到)       {stat['refuse']:4}  = {stat['refuse']/n*100:5.1f}%")
    print(f"  预测缺失            {stat['missing']:4}")
    if lens:
        lens.sort()
        print(f"  思维链长度 中位 {lens[len(lens)//2]} 字符，"
              f"p10 {lens[len(lens)//10]}，p90 {lens[int(len(lens)*0.9)]}")
    print(f"\n{'源':10} {'n':>4} {'留存':>7} {'含线索':>7} {'不符':>6} {'截断':>6}")
    for src in D1_SOURCES:
        c = per_src.get(src)
        if not c:
            continue
        nn = max(c["n"], 1)
        print(f"{src:10} {c['n']:4} {c['hit']/nn*100:6.1f}% {c['cue']/nn*100:6.1f}% "
              f"{c['wrong']/nn*100:5.1f}% {c['truncated']/nn*100:5.1f}%")
    if args.keep:
        print(f"\n[write] {write_jsonl(args.keep, kept)} 条保留样本 → {args.keep}")

    if args.compare:
        base_meta, base_pred = args.compare.split(",", 1)
        a = _verdicts(base_meta, base_pred)          # 基线
        b = _verdicts(args.meta, args.pred)          # 本次
        keys = sorted(set(a) & set(b))
        by_src = {m.get("orig_case_id") or m["sample_id"].split("/", 1)[-1]: m["subblock"]
                  for m in metas.values()}
        print(f"\n{'='*62}\n配对比较（同一批 {len(keys)} 条音频，只换提问）")
        print(f"{'源':10} {'n':>4} {'基线':>7} {'本次':>7} {'错→对':>6} {'对→错':>6} {'净':>5}")
        agg = Counter()
        for src in D1_SOURCES + ("__all__",):
            ks = keys if src == "__all__" else [k for k in keys if by_src.get(k) == src]
            if not ks:
                continue
            up = sum(1 for k in ks if b[k] and not a[k])
            dn = sum(1 for k in ks if a[k] and not b[k])
            print(f"{src:10} {len(ks):4} {sum(a[k] for k in ks)/len(ks)*100:6.1f}% "
                  f"{sum(b[k] for k in ks)/len(ks)*100:6.1f}% {up:6} {dn:6} {up-dn:+5}")
            if src == "__all__":
                agg["up"], agg["dn"] = up, dn
        # 只看翻转对的符号检验（McNemar 的精确二项版），比两组比例差敏感得多
        n_flip = agg["up"] + agg["dn"]
        if n_flip:
            from math import comb
            k = min(agg["up"], agg["dn"])
            p = 2 * sum(comb(n_flip, i) for i in range(k + 1)) / 2 ** n_flip
            print(f"\n翻转 {n_flip} 对（{agg['up']} 升 / {agg['dn']} 降），"
                  f"符号检验 p={min(p,1.0):.3f}"
                  f"{'  ← 显著' if p < 0.05 else '  ← 不显著，差异可能是噪声'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="从 relax_sft 抽 D1 样本建推理包")
    b.add_argument("--data-root", default="/workspace/datasets/relax_sft")
    b.add_argument("--n-per-source", type=int, default=50)
    b.add_argument("--seed", type=int, default=7,
                   help="同一 seed 抽到同一批音频 → 变体之间可做配对比较")
    b.add_argument("--variant", default="orig", choices=["orig", *VARIANT_PROMPT],
                   help="orig=训练原句(基线)；acoustic=强制先描述声学观察")
    b.add_argument("--prefix", default="d1cot", help="case_id 前缀，不同变体用不同前缀")
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_build)
    s = sub.add_parser("score", help="打分：留存率 + 思维链质量")
    s.add_argument("--meta", required=True)
    s.add_argument("--pred", required=True)
    s.add_argument("--keep", default=None, help="保留样本落盘（可直接进训练包的行格式）")
    s.add_argument("--compare", default=None, metavar="BASE_META,BASE_PRED",
                   help="与基线做配对比较（同一批音频），出翻转矩阵 + 符号检验")
    s.set_defaults(func=cmd_score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
