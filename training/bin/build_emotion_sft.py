#!/usr/bin/env python3
"""情绪识别 SFT 数据集构建：归并好的老师标签 -> chat `messages` JSONL。

输入
----
* `artifacts/psyinsight_emotion/labels_final.jsonl` —— 标注侧已完成三票归并的单一标签，
  格式见 `annotation/psyinsight_emotion/CONTRACT_sft_input.md`（训练侧不做仲裁）
* `artifacts/psyinsight_emotion/plan_train_6200.json` —— 训练范围（**唯一**范围定义）。
  带 `gold: true` 的 200 轮一律剔除：那是评测集，进训练就是泄漏。

输出
----
* `artifacts/emotion_sft/emotion_sft.train.jsonl` —— 一行一轮：
  `{"messages": [system, user, assistant], "meta": {...}}`
  Relax SFT（`--input-key messages`）与 LLaMA-Factory（sharegpt/messages）都直接吃。
* 同名 `.stats.json` —— 分布体检 + prompt sha + 长度分位数（readme 的验收读数）。

三条设计约束
------------
1. **user message 与标注期逐字一致**：复用 `annotation/psyinsight_emotion/render.py` 的
   `render_turn()`，含开头的「会谈信息」块（字段缺失时渲染成「未知」/「（无）」，训练集里
   本来就有大量这种行，所以推理期拿不到元信息也能工作）。
2. **assistant 目标是完整标注 JSON**（reason 在最前 = 先推理后结论），字段顺序由
   `sft_prompt.render_target()` 钉死。
3. **system prompt 是精简版**（`sft_prompt.SYSTEM`，约 700 tok），不是标注期那份 3,605 tok
   的判据长文——判据靠 6.2k 条示范蒸馏进权重。

用法
----
    python bin/build_emotion_sft.py                       # 默认路径，全量进训练
    python bin/build_emotion_sft.py --dry-run             # 只体检，不写文件
    python bin/build_emotion_sft.py --corpus psycheval    # 限定语料（消融用）
    python bin/build_emotion_sft.py --no-header           # 去掉「会谈信息」块（消融用）
    python bin/build_emotion_sft.py --keep-violations     # 保留校验违规样本（诊断用）
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ANNO = REPO / "annotation" / "psyinsight_emotion"
sys.path.insert(0, str(ANNO))

import sft_prompt  # noqa: E402
import taxonomy as T  # noqa: E402
from adapters import load_corpus  # noqa: E402
from render import CORPUS_ROOT, render_turn, session_header, split_context  # noqa: E402

DEFAULT_LABELS = REPO / "artifacts" / "psyinsight_emotion" / "labels_final.jsonl"
DEFAULT_PLAN = REPO / "artifacts" / "psyinsight_emotion" / "plan_train_6200.json"
DEFAULT_OUT = REPO / "artifacts" / "emotion_sft" / "emotion_sft.train.jsonl"

# `label.py` 在 --plan / --diff-of 分支下把 corpus 写成这两个字面量，不是真语料名
PSEUDO_CORPUS = {"plan", "vote3"}


def load_labels(path: Path) -> dict[tuple[str, str], dict]:
    """-> {(dialog_id, turn_id): 整条记录}。同键重复出现时后者覆盖前者（续跑追加语义）。"""
    if not path.is_file():
        sys.exit(f"标签文件不存在: {path}\n"
                 f"（契约见 annotation/psyinsight_emotion/CONTRACT_sft_input.md；"
                 f"标注还没跑完就是这个状态）")
    out: dict[tuple[str, str], dict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.exit(f"{path.name}:{n} 不是合法 JSON: {exc}")
        for k in ("dialog_id", "turn_id", "label"):
            if k not in rec:
                sys.exit(f"{path.name}:{n} 缺必填字段 {k!r}（见 CONTRACT_sft_input.md）")
        lab = rec["label"]
        if not isinstance(lab, dict):
            sys.exit(f"{path.name}:{n} label 不是对象")
        # 旧产物的 `中性` -> `无情绪表达`
        for e in lab.get("emotions") or []:
            if isinstance(e, dict) and isinstance(e.get("label"), str):
                e["label"] = T.migrate_label(e["label"])
        if isinstance(lab.get("narrated_emotion"), str) and lab["narrated_emotion"]:
            lab["narrated_emotion"] = T.migrate_label(lab["narrated_emotion"])
        out[(rec["dialog_id"], rec["turn_id"])] = rec
    return out


def index_sessions(corpora: list[str], want_dialogs: set[str],
                   roots: dict[str, Path] | None = None) -> dict[str, dict]:
    """-> {dialog_id: session}，只加载 plan 里出现过的段，省掉无用遍历。"""
    roots = {**CORPUS_ROOT, **(roots or {})}
    idx: dict[str, dict] = {}
    for c in corpora:
        root = roots.get(c)
        if root is None:
            sys.exit(f"未知语料 {c!r}（已知: {sorted(CORPUS_ROOT)}）")
        if not Path(root).exists():
            print(f"[warn] 语料 {c} 的数据根不存在，跳过: {root}")
            continue
        for sess in load_corpus(c, root):
            if sess["dialog_id"] in want_dialogs:
                idx[sess["dialog_id"]] = sess
    return idx


def pct(xs: list[int], q: float) -> int:
    if not xs:
        return 0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--corpus", default=None,
                    help="逗号分隔，限定只导出这些语料（默认 plan 里出现的全部）")
    ap.add_argument("--data-root", action="append", default=[], metavar="CORPUS=PATH",
                    help="覆盖某个语料的数据根（可重复）。默认取 render.CORPUS_ROOT——"
                         "集群上路径不同、或做单元测试时用")
    ap.add_argument("--no-header", action="store_true",
                    help="去掉 user message 开头的「会谈信息」块（消融用）")
    ap.add_argument("--include-gold", action="store_true",
                    help="⚠ 把 gold:true 的评测轮也导进训练集——测试集泄漏，只用于调试")
    ap.add_argument("--keep-violations", action="store_true",
                    help="保留 validate_turn 判违规的样本（会污染训练目标）")
    ap.add_argument("--dry-run", action="store_true", help="只体检，不写文件")
    args = ap.parse_args()

    spec = json.loads(args.plan.read_text(encoding="utf-8"))
    rows = spec["turns"]
    labels = load_labels(args.labels)

    if args.corpus:
        keep_c = {x.strip() for x in args.corpus.split(",") if x.strip()}
        rows = [r for r in rows if r["corpus"] in keep_c]
    n_gold = sum(1 for r in rows if r.get("gold"))
    if not args.include_gold:
        rows = [r for r in rows if not r.get("gold")]
        print(f"plan {args.plan.name}: {len(rows)} 轮可用（已剔除 gold {n_gold} 轮）")
    else:
        print(f"⚠ --include-gold: gold {n_gold} 轮也进训练集（测试集泄漏）")

    roots: dict[str, Path] = {}
    for spec_str in args.data_root:
        if "=" not in spec_str:
            sys.exit(f"--data-root 要写成 CORPUS=PATH，收到 {spec_str!r}")
        c, p = spec_str.split("=", 1)
        roots[c.strip()] = Path(p.strip())

    corpora = sorted({r["corpus"] for r in rows})
    sessions = index_sessions(corpora, {r["dialog_id"] for r in rows}, roots)
    print(f"语料 {corpora} · 加载 {len(sessions)} 段对话")

    # session 内 turn_id -> index，避免每轮线性扫
    turn_pos = {d: {t["id"]: i for i, t in enumerate(s["dialog"])}
                for d, s in sessions.items()}

    out_rows: list[dict] = []
    n_missing = n_nosess = n_noturn = 0
    violations: Counter[str] = Counter()
    n_violating = 0
    corpus_mismatch = 0
    lab_count: Counter[str] = Counter()
    primary: Counter[str] = Counter()
    inten: Counter[int] = Counter()
    conf: Counter[str] = Counter()
    n_multi = n_narr = n_note = 0
    user_chars: list[int] = []
    asst_chars: list[int] = []

    for r in rows:
        key = (r["dialog_id"], r["turn_id"])
        rec = labels.get(key)
        if rec is None:
            n_missing += 1
            continue
        sess = sessions.get(r["dialog_id"])
        if sess is None:
            n_nosess += 1
            continue
        idx = turn_pos[r["dialog_id"]].get(r["turn_id"])
        if idx is None:
            n_noturn += 1
            continue

        lab = rec["label"]
        turn = sess["dialog"][idx]
        user = render_turn(sess, idx)
        errs = T.validate_turn(lab, turn["content"], split_context(user))
        if errs:
            n_violating += 1
            for e in errs:
                violations[e.split(":")[0][:28]] += 1
            if not args.keep_violations:
                continue

        if args.no_header:
            # 精确剥掉 header 前缀（render_turn 是 join([header, "", "## 上文…"])，
            # header 自带尾部换行，所以前缀正好是 header + "\n\n"）；剩下的部分逐字不变
            prefix = session_header(sess) + "\n\n"
            if not user.startswith(prefix):
                sys.exit("--no-header: header 前缀对不上，render_turn 的拼装变了")
            user = user[len(prefix):]

        try:
            target = sft_prompt.render_target(lab)
        except (KeyError, TypeError, ValueError) as exc:
            n_violating += 1
            violations[f"render_target 失败: {type(exc).__name__}"] += 1
            continue

        rc = rec.get("corpus")
        if rc and rc not in PSEUDO_CORPUS and rc != r["corpus"]:
            corpus_mismatch += 1

        out_rows.append({
            "messages": [
                {"role": "system", "content": sft_prompt.SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": target},
            ],
            "meta": {
                "corpus": r["corpus"],
                "dialog_id": r["dialog_id"],
                "turn_id": r["turn_id"],
                "turn_index": idx,
                "layer": r.get("layer"),
                "band": r.get("band"),
                "participant": turn.get("participant"),
                "taxonomy_version": T.TAXONOMY_VERSION,
                "prompt_version": sft_prompt.PROMPT_VERSION,
                **({"votes": rec["votes"]} if "votes" in rec else {}),
            },
        })

        ems = lab["emotions"]
        primary[ems[0]["label"]] += 1
        inten[int(ems[0]["intensity"])] += 1
        for e in ems:
            lab_count[e["label"]] += 1
        conf[lab.get("confidence") or "?"] += 1
        n_multi += len(ems) > 1
        n_narr += bool(lab.get("narrated_emotion"))
        n_note += bool(lab.get("other_note"))
        user_chars.append(len(user))
        asst_chars.append(len(target))

    n = len(out_rows)
    print(f"\n导出 {n} 条 · 缺标签 {n_missing} · 段缺失 {n_nosess} · 轮缺失 {n_noturn} "
          f"· 校验违规 {n_violating}"
          f"{'（已保留）' if args.keep_violations else '（已丢弃）'}")
    if corpus_mismatch:
        print(f"[warn] {corpus_mismatch} 条记录自带的 corpus 与 plan 不一致（已按 plan 取）")
    if violations:
        print("  违规分类:", dict(violations.most_common(8)))
    if not n:
        print("没有可导出的样本——标注还没跑完就是这个结果。")
        return 1

    top_share = primary.most_common(1)[0][1] / n
    mean_i = sum(k * v for k, v in inten.items()) / n
    sd_i = (sum(v * (k - mean_i) ** 2 for k, v in inten.items()) / n) ** 0.5
    top_i = max(inten.values()) / n

    print(f"\n首要标签分布（最大类 {primary.most_common(1)[0][0]} {top_share:.1%}"
          f"{'  ⚠ 塌缩(>60%)' if top_share > 0.6 else '  ✓'}）:")
    for k, v in primary.most_common():
        print(f"    {k:<8} {v:>5}  {v/n:>6.1%}")
    print(f"\n首要强度: 均值 {mean_i:.2f} · sd {sd_i:.2f}"
          f"{' ✓' if sd_i >= 0.8 else ' ⚠ <0.8'}"
          f" · 单档最大 {top_i:.1%}{' ✓' if top_i < 0.6 else ' ⚠ ≥60%'}"
          f" · 分布 {dict(sorted(inten.items()))}")
    print(f"多标签率 {n_multi/n:.1%} · narrated_emotion {n_narr/n:.1%} "
          f"· other_note {n_note/n:.1%}{' ⚠ >8% 考虑扩类' if n_note/n > 0.08 else ''}")
    print(f"confidence {dict(conf)}")
    print(f"\n长度（字符）user p50 {pct(user_chars,.5)} / p90 {pct(user_chars,.9)} "
          f"/ p99 {pct(user_chars,.99)} / max {max(user_chars)}"
          f"  ·  assistant p50 {pct(asst_chars,.5)} / max {max(asst_chars)}")
    print(f"system prompt {len(sft_prompt.SYSTEM)} 字 · sha {sft_prompt.prompt_sha()}")

    stats = {
        "n": n, "n_missing": n_missing, "n_violating": n_violating,
        "kept_violations": args.keep_violations,
        "gold_excluded": 0 if args.include_gold else n_gold,
        "plan": str(args.plan), "labels": str(args.labels),
        "corpora": corpora,
        "taxonomy_version": T.TAXONOMY_VERSION,
        "prompt_version": sft_prompt.PROMPT_VERSION,
        "prompt_sha": sft_prompt.prompt_sha(),
        "prompt_chars": len(sft_prompt.SYSTEM),
        "header": not args.no_header,
        "primary": dict(primary.most_common()),
        "labels_all": dict(lab_count.most_common()),
        "primary_top_share": top_share,
        "intensity": dict(sorted(inten.items())),
        "intensity_mean": mean_i, "intensity_sd": sd_i,
        "multi_label_rate": n_multi / n,
        "narrated_rate": n_narr / n, "other_note_rate": n_note / n,
        "confidence": dict(conf),
        "violations": dict(violations.most_common()),
        "user_chars": {"p50": pct(user_chars, .5), "p90": pct(user_chars, .9),
                       "p99": pct(user_chars, .99), "max": max(user_chars)},
        "assistant_chars": {"p50": pct(asst_chars, .5), "max": max(asst_chars)},
    }

    if args.dry_run:
        print("\n--dry-run: 未写文件")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats_path = args.out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {args.out}  ({n} 行)\n-> {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
