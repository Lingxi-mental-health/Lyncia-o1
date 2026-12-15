"""指标聚合与报告渲染。

一条记录 = 一道题的判定结果。聚合维度是**声明式**的：subset + BenchSample.group 里
出现过的所有键 + 训练重叠标记，加数据集不用改这里。
"""

from __future__ import annotations

from typing import Any, Iterable

from harness_rl.bench.scoring import Judgement

#: 训练重叠分桶的键名（拆开报，见 sample.TRAINED_CORPORA 的说明）
OVERLAP_KEY = "train_overlap"


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    js: list[Judgement] = [r["judgement"] for r in rows]
    mapped = [j for j in js if j.mapped]
    return {
        "n": n,
        "acc": sum(j.correct for j in js) / n,  # 映射不上按错算（对外可比口径）
        "mapped_rate": len(mapped) / n,  # 路 B 的可判率
        "acc_mapped": (sum(j.correct for j in mapped) / len(mapped)) if mapped else None,
        "truncated_rate": sum(j.truncated for j in js) / n,  # 思维链没写完就到 token 上限
        "empty_rate": sum(j.method == "empty" for j in js) / n,
        "methods": _counts(j.method for j in js),
    }


def _counts(xs: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """records: [{sample_id, subset, group{}, is_emotion, train_overlap, judgement}]"""
    report: dict[str, Any] = {"overall": _stats(records), "by": {}}

    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {"subset": {}}
    for r in records:
        buckets["subset"].setdefault(r.get("subset") or "(none)", []).append(r)
        for k, v in (r.get("group") or {}).items():
            if v:
                buckets.setdefault(k, {}).setdefault(v, []).append(r)
        tag = r.get(OVERLAP_KEY) or "无重叠"
        buckets.setdefault(OVERLAP_KEY, {}).setdefault(tag, []).append(r)

    for dim, groups in buckets.items():
        report["by"][dim] = {k: _stats(v) for k, v in sorted(groups.items())}

    emo = [r for r in records if r.get("is_emotion")]
    if emo:
        report["emotion_only"] = _stats(emo)
    return report


# ------------------------------------------------------------------ 渲染 --


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _row(name: str, s: dict[str, Any]) -> str:
    if not s.get("n"):
        return f"| {name} | 0 | — | — | — | — |"
    return (
        f"| {name} | {s['n']} | {_pct(s['acc'])} | {_pct(s['mapped_rate'])} | "
        f"{_pct(s['acc_mapped'])} | {_pct(s['truncated_rate'])} |"
    )


_HEAD = "| 分组 | n | acc | 可判率 | acc(可判) | 截断率 |\n|---|---|---|---|---|---|"


def render_markdown(report: dict[str, Any], title: str, dims: list[str] | None = None) -> str:
    lines = [f"## {title}", "", _HEAD, _row("**总体**", report["overall"])]
    if "emotion_only" in report:
        lines.append(_row("**仅情绪题**", report["emotion_only"]))
    lines.append("")
    for dim in dims or list(report["by"]):
        if dim not in report["by"]:
            continue
        lines += [f"### 按 {dim}", "", _HEAD]
        lines += [_row(k, s) for k, s in report["by"][dim].items()]
        lines.append("")
    m = report["overall"].get("methods") or {}
    if m:
        lines += ["映射方式分布：" + "、".join(f"`{k}`×{v}" for k, v in m.items()), ""]
    return "\n".join(lines)


def render_comparison(reports: dict[str, dict[str, Any]], dim: str = "subset") -> str:
    """多份预测（不同 ckpt / 不同 route）横向对比：总体 + 指定维度的 acc。"""
    names = list(reports)
    lines = [
        "## 横向对比（acc）",
        "",
        "| 分组 | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
        "| **总体** | " + " | ".join(_pct(reports[n]["overall"].get("acc")) for n in names) + " |",
    ]
    if all("emotion_only" in reports[n] for n in names):
        lines.append(
            "| **仅情绪题** | "
            + " | ".join(_pct(reports[n]["emotion_only"].get("acc")) for n in names)
            + " |"
        )
    keys: list[str] = []
    for n in names:
        for k in reports[n]["by"].get(dim, {}):
            if k not in keys:
                keys.append(k)
    for k in sorted(keys):
        cells = []
        for n in names:
            s = reports[n]["by"].get(dim, {}).get(k)
            cells.append(_pct(s["acc"]) if s and s.get("n") else "—")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
