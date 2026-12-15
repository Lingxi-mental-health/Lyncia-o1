#!/usr/bin/env python3
"""benchmark 预测打分 → markdown + json 报告。

输入是 `bin/eval_checkpoints_offline.py` 产出的 predictions jsonl（含 case_id/completion），
与 `bin/bench_build.py` 产出的 `<out>.meta.jsonl`。传多份预测就出横向对比表
（SFT ckpt vs 原始底座、路 A vs 路 B）。

用法：
  # 单份
  python bin/bench_score.py --meta artifacts/bench/mmau_emo_a.meta.jsonl \\
      --pred sft=exp/bench/mmau_emo_a.jsonl --out exp/bench/report_mmau_a.md

  # 多份对比（predictions 还没 cat 合并也行，会自动收 .part*）
  python bin/bench_score.py --meta artifacts/bench/mmau_emo_a.meta.jsonl \\
      --pred sft=.../pred_sft.jsonl --pred base=.../pred_base.jsonl \\
      --out exp/bench/report_mmau_a.md --json exp/bench/report_mmau_a.json

打分口径见 harness_rl/bench/scoring.py：路 A 抽选项字母，路 B 三级映射回选项；
映射不上一律**按错算**（对外可比），同时单独报「可判率」定位是能力问题还是格式问题。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.bench.report import aggregate, render_comparison, render_markdown  # noqa: E402
from harness_rl.bench.routes import get_route  # noqa: E402
from harness_rl.bench.sample import read_jsonl  # noqa: E402
from harness_rl.bench.scoring import judge  # noqa: E402


def load_predictions(path: str) -> list[dict]:
    """读预测；主文件不存在时自动收 `<path>.part*`（torchrun 各 rank 的分片）。"""
    p = Path(path)
    files = [p] if p.exists() else sorted(p.parent.glob(p.name + ".part*"))
    if not files:
        raise FileNotFoundError(f"找不到预测文件：{path}（也没有 {p.name}.part*）")
    rows: list[dict] = []
    for f in files:
        rows.extend(read_jsonl(f))
    return rows


def score_one(meta_rows: list[dict], preds: list[dict], scorer: str,
              fallback_think: bool) -> tuple[dict, list[dict]]:
    by_id = {r.get("case_id"): r for r in preds if r.get("case_id")}
    if not by_id:  # 老版预测没有 case_id，退回行序对齐（与 meta 行序一致）
        by_id = {m["sample_id"]: preds[i] for i, m in enumerate(meta_rows) if i < len(preds)}

    records, details, missing = [], [], 0
    for m in meta_rows:
        # 多 route 合并推理时 case_id 带 @route 后缀；单 route 老包没有后缀，两种都认
        pr = by_id.get(f"{m['sample_id']}@{m.get('route', '')}") or by_id.get(m["sample_id"])
        if pr is None:
            missing += 1
            continue
        j = judge(pr.get("completion", ""), m, scorer, fallback_think)
        records.append({
            "sample_id": m["sample_id"], "subset": m.get("subset", ""),
            "group": m.get("group", {}), "is_emotion": m.get("is_emotion", False),
            "train_overlap": m.get("train_overlap"), "judgement": j,
        })
        details.append({"sample_id": m["sample_id"], "answer": m["answer"],
                        "completion": pr.get("completion", ""), **asdict(j)})
    if missing:
        print(f"[warn] {missing} 条 meta 在预测里找不到（推理失败或没跑全）", flush=True)
    return aggregate(records), details


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="bench_build 产出的 .meta.jsonl")
    ap.add_argument("--pred", action="append", required=True, metavar="NAME=PATH",
                    help="预测文件，可重复；NAME 用于对比表列名")
    ap.add_argument("--route", default=None,
                    help="覆盖 meta 里记录的 route（一般不用；决定用哪个打分器）")
    ap.add_argument("--out", default=None, help="markdown 报告路径")
    ap.add_argument("--json", dest="json_out", default=None, help="结构化报告路径")
    ap.add_argument("--details", default=None, help="逐条判定明细 jsonl（查错用）")
    ap.add_argument("--dims", default="subset",
                    help="逗号分隔的对比维度（默认 subset；可填 dataset/modality/task/…）")
    ap.add_argument("--fallback-think", action=argparse.BooleanOptionalAction, default=False,
                    help="口语段为空时退回 think 尾部判分（默认关；关=截断样本计错）")
    args = ap.parse_args()

    meta_rows = list(read_jsonl(args.meta))
    if not meta_rows:
        raise SystemExit(f"{args.meta} 是空的")
    route_name = args.route or meta_rows[0].get("route") or "a_mcq"
    scorer = get_route(route_name).scorer
    print(f"[route] {route_name} → scorer={scorer}，meta {len(meta_rows)} 条", flush=True)

    reports, all_details = {}, {}
    for spec in args.pred:
        name, _, path = spec.partition("=")
        if not path:
            name, path = Path(spec).stem, spec
        rep, det = score_one(meta_rows, load_predictions(path), scorer, args.fallback_think)
        reports[name] = rep
        all_details[name] = det
        o = rep["overall"]
        print(f"[{name}] n={o['n']} acc={o['acc']:.3f} 可判率={o['mapped_rate']:.3f} "
              f"截断率={o['truncated_rate']:.3f}", flush=True)

    dims = [d.strip() for d in args.dims.split(",") if d.strip()]
    md = [f"# benchmark 报告 · {Path(args.meta).stem} · route={route_name}", ""]
    if len(reports) > 1:
        md += [render_comparison(reports, dims[0]), ""]
    for name, rep in reports.items():
        md += [render_markdown(rep, name, dims), ""]
    text = "\n".join(md)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[write] {args.out}")
    else:
        print(text)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps({"route": route_name, "meta": args.meta, "reports": reports},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[write] {args.json_out}")
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.details).open("w", encoding="utf-8") as f:
            for name, det in all_details.items():
                for d in det:
                    f.write(json.dumps({"pred": name, **d}, ensure_ascii=False) + "\n")
        print(f"[write] {args.details}")


if __name__ == "__main__":
    main()
