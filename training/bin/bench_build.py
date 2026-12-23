#!/usr/bin/env python3
"""外部 benchmark → 推理输入包（val 格式 jsonl + 行序对齐的侧车 meta）。

产出的 `<out>.jsonl` 就是 `bin/eval_checkpoints_offline.py` 认的格式，可直接喂给
那条 torchrun 8 卡链路；`<out>.meta.jsonl` 带选项/金标/分组维度，只给打分用
（模型永远看不到）。

用法：
  python bin/bench_build.py --benchmark mmau --data-root /data/MMAU \\
      --route a_mcq --subset speech_emotion --out artifacts/bench/mmau_emo_a

  # 两条路各出一份（路 A 可比、路 B 贴训练分布，见 docs/bench_exp/情绪识别benchmark调研.md §3.4）
  for r in a_mcq b_free b_d1style; do
      python bin/bench_build.py --benchmark mmar --data-root /data/MMAR \\
          --route $r --subset speech_emotion --out artifacts/bench/mmar_emo_$r
  done
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.bench.adapters import get_adapter, list_adapters  # noqa: E402
from harness_rl.bench.routes import ROUTES, get_route, resolve_lang  # noqa: E402
from harness_rl.bench.sample import write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=list_adapters())
    ap.add_argument("--data-root", required=True, help="数据集根目录（含标注文件与音频）")
    ap.add_argument("--meta-file", default=None, help="标注文件路径（默认按 adapter 猜）")
    ap.add_argument("--route", default="a_mcq", choices=sorted(ROUTES))
    ap.add_argument("--subset", default="speech_emotion",
                    help="all / emotion / speech / speech_emotion / 逗号分隔的 sub-category 名")
    ap.add_argument("--out", required=True, help="输出前缀（会写 <out>.jsonl 与 <out>.meta.jsonl）")
    ap.add_argument("--instr-lang", default="auto", choices=["auto", "zh", "en"],
                    help="指令语言。auto=跟音频语种走（MMAR 有中文音频）")
    ap.add_argument("--limit", type=int, default=0, help=">0 时随机抽样这么多条（冒烟用）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--require-audio", action=argparse.BooleanOptionalAction, default=True,
                    help="音频文件不存在就丢弃该条（默认开；--no-require-audio 只告警）")
    args = ap.parse_args()

    adapter = get_adapter(args.benchmark)
    route = get_route(args.route)
    samples = adapter.load(args.data_root, args.meta_file)
    print(f"[load] {args.benchmark}: {len(samples)} 条", flush=True)

    picked = adapter.select(samples, args.subset)
    print(f"[subset={args.subset}] 保留 {len(picked)} 条", flush=True)

    missing = [s for s in picked if not all(Path(p).exists() for p in s.audio_paths)]
    if missing:
        msg = f"[audio] {len(missing)}/{len(picked)} 条音频缺失，例：{missing[0].audio_paths[0]}"
        if args.require_audio:
            bad = {id(s) for s in missing}
            picked = [s for s in picked if id(s) not in bad]
            print(msg + " → 已丢弃（--no-require-audio 可保留）", flush=True)
        else:
            print(msg + " → 保留（推理时会逐条失败）", flush=True)

    if args.limit and len(picked) > args.limit:
        random.Random(args.seed).shuffle(picked)
        picked = picked[:args.limit]
        print(f"[limit] 抽样到 {len(picked)} 条", flush=True)

    if not picked:
        raise SystemExit("没有可用样本，检查 --data-root / --subset")

    rows, metas = [], []
    for s in picked:
        lang = resolve_lang(s, args.instr_lang)
        # `<audio>` 占位符只在 user 消息、按出现顺序与顶层 audios 一一对应（训练包行格式契约）
        content = "".join("<audio>" for _ in s.audio_paths) + "\n" + route.build_question(s, lang)
        rows.append({
            "messages": [
                {"role": "user", "content": content},
                {"role": "assistant", "content": route.build_reference(s)},
            ],
            "audios": list(s.audio_paths),
            # eval_checkpoints_offline.py 会把这四个字段原样带进预测文件，打分靠 case_id 回连。
            # 带上 @route 后缀，好把多条 route（甚至多个 benchmark）的包 cat 成一个文件、
            # 一次加载模型跑完——30B 模型 8 卡各读 60GB，能少加载一次是一次。
            "case_id": f"{s.sample_id}@{args.route}",
            "block": s.benchmark,
            "subblock": s.subset,
            "source": s.group.get("dataset") or s.group.get("source") or "",
        })
        metas.append(s.to_meta(args.route))

    # 用字符串拼接而不是 with_suffix：前缀里带点（如 pack.v2）时不会被替换掉
    data_path, meta_path = Path(f"{args.out}.jsonl"), Path(f"{args.out}.meta.jsonl")
    n1 = write_jsonl(data_path, rows)
    n2 = write_jsonl(meta_path, metas)
    print(f"[write] {data_path} ({n1}) + {meta_path} ({n2})")

    by_subset: dict[str, int] = {}
    overlap: dict[str, int] = {}
    for s in picked:
        by_subset[s.subset] = by_subset.get(s.subset, 0) + 1
        if s.train_overlap:
            overlap[s.train_overlap] = overlap.get(s.train_overlap, 0) + 1
    print("[subset 分布] " + json.dumps(by_subset, ensure_ascii=False))
    if overlap:
        print("[⚠ 训练重叠] " + json.dumps(overlap, ensure_ascii=False)
              + " —— 报告里这部分会单独拆出来，别混进「泛化」结论")


if __name__ == "__main__":
    main()
