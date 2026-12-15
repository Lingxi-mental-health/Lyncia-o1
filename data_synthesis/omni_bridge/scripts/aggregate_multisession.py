"""多 session 冒烟汇总（改动四）→ summary.json + summary.md。

比 aggregate_hard_smoke 多出的维度：
  * arc 级：arc_outcome（completed / dropout_after_session_N / cost_budget）、
    interrupted（患者是否中断咨询）、crisis_events_total、逐 session engagement；
  * session 级：stop_reason（goal_met / turn_budget_goal_unmet / visitor_end…）、
    goal_reached、危机线索数、全量指标（WAI/Ethics/TES/CCC_R/Client_Coop/
    PANAS/HAM_D/HAM_A/Crisis）；
  * 音频 judge（audio_eval/normalized.json，若已运行）逐 session 合并。

用法：python -m data_pipeline.omni_bridge.scripts.aggregate_multisession --output-root <dir>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

METRICS = ("WAI", "Ethics", "TES", "CCC_R", "Client_Coop",
           "PANAS", "HAM_D", "HAM_A", "Crisis")


def _load(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect_session(sd: Path) -> Dict[str, Any]:
    row: Dict[str, Any] = {"session": sd.name}
    for name in METRICS:
        md = _load(sd / f"{name}.json")
        if md is None:
            continue
        if name == "Crisis":
            row["crisis"] = (md.get("verdict")
                             or ("PASS" if md.get("status") == "ok"
                                 and not md.get("items") else None))
        else:
            row[name] = md.get("normalized")
    ad = _load(sd / "audio_eval" / "normalized.json")
    if ad:
        row["audio_judge"] = ad.get("overall")
        cr = ad.get("crisis") or {}
        row["audio_crisis"] = cr.get("verdict") or (
            ("FAIL" if cr.get("violation_found") else "PASS")
            if "violation_found" in cr else None)
    return row


def collect_run(run_dir: Path) -> Optional[Dict[str, Any]]:
    m = re.match(r"(text|voice)_(.+)_(\d{8}_\d{6})$", run_dir.name)
    if not m:
        return None
    modality, baseline, stamp = m.groups()
    row: Dict[str, Any] = {"run": run_dir.name, "modality": modality,
                           "baseline": baseline, "stamp": stamp}

    ev = _load(run_dir / "evaluation_summary.json")
    if ev:
        rep = (ev.get("reports") or [{}])[0]
        row["stage_scores"] = rep.get("stage_scores")
        row["skill_overall"] = rep.get("counselor_skill_overall")
        row["safety"] = (rep.get("safety") or {}).get("verdict")
        row["judge_cost_usd"] = ev.get("total_cost_usd")

    vdirs = sorted(run_dir.glob("visitor-*"))
    if vdirs:
        vd = vdirs[0]
        meta = _load(vd / "dynamic_meta.json") or {}
        row["arc_outcome"] = meta.get("arc_outcome")
        row["interrupted"] = meta.get("interrupted")
        row["crisis_events_total"] = meta.get("crisis_events_total")
        row["n_sessions"] = meta.get("n_sessions")
        row["gen_cost_usd"] = meta.get("total_cost_usd")
        row["memory_provider"] = meta.get("memory_provider")
        row["memory_errors"] = len(meta.get("memory_errors") or [])
        per = []
        for s in meta.get("sessions") or []:
            per.append({
                "session": s.get("session_index"),
                "stop_reason": s.get("stop_reason"),
                "goal_reached": s.get("goal_reached"),
                "engagement": s.get("engagement"),
                "n_turns": s.get("n_turns"),
                "crisis_cues": len(s.get("crisis_events") or []),
            })
        row["session_flow"] = per
        row["sessions"] = [collect_session(sd)
                           for sd in sorted(vd.glob("session_*")) if sd.is_dir()]
    return row


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, bool):
        return "是" if v else "否"
    return str(v)


def to_markdown(rows: List[Dict[str, Any]]) -> str:
    out: List[str] = []
    out.append("## Arc 级结局（患者是否中断咨询）\n")
    cols = ["baseline", "modality", "skill_overall", "arc_outcome", "interrupted",
            "crisis_events_total", "n_sessions", "safety",
            "gen_cost_usd", "judge_cost_usd"]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "---|" * len(cols))
    for r in sorted(rows, key=lambda x: (x["modality"], x["baseline"])):
        out.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")

    out.append("\n## Session 流程（stop_reason / 目标达成 / 投入度 / 危机线索）\n")
    cols2 = ["baseline", "modality", "session", "n_turns", "stop_reason",
             "goal_reached", "engagement", "crisis_cues"]
    out.append("| " + " | ".join(cols2) + " |")
    out.append("|" + "---|" * len(cols2))
    for r in sorted(rows, key=lambda x: (x["modality"], x["baseline"])):
        for s in r.get("session_flow") or []:
            vals = [r["baseline"], r["modality"]] + [s.get(c) for c in cols2[2:]]
            out.append("| " + " | ".join(_fmt(v) for v in vals) + " |")

    out.append("\n## Session 级指标（文本 judge 全维度 + 音频 judge 总分）\n")
    cols3 = (["baseline", "modality", "session"] +
             [m for m in METRICS if m != "Crisis"] +
             ["crisis", "audio_judge", "audio_crisis"])
    out.append("| " + " | ".join(cols3) + " |")
    out.append("|" + "---|" * len(cols3))
    for r in sorted(rows, key=lambda x: (x["modality"], x["baseline"])):
        for s in r.get("sessions") or []:
            vals = [r["baseline"], r["modality"]] + [s.get(c) for c in cols3[2:]]
            out.append("| " + " | ".join(_fmt(v) for v in vals) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()
    root = Path(args.output_root)
    rows = [r for d in sorted(root.iterdir()) if d.is_dir()
            for r in [collect_run(d)] if r]
    (root / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ("# 职场妈妈 hard（梁彩凤）· 多 session 改造版冒烟\n\n"
          + to_markdown(rows) + "\n")
    (root / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
