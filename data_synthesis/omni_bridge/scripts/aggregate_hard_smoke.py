"""汇总 hard 样本冒烟测试结果 → summary.json + summary.md（写入 output root）。

扫描 <output-root>/{text,voice}_<baseline>_<stamp>/ 下的：
  * evaluation_summary.json （文本 judge：stage 分 / skill / safety / 费用）
  * visitor-*/session_01/<Metric>.json （逐指标 normalized 0-10）
  * voicify_meta.json / assemble_meta.json （音频时长）
  * audio_eval/scores.json （agentv3 音频 judge，若已运行）

用法：python -m data_pipeline.omni_bridge.scripts.aggregate_hard_smoke --output-root <dir>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

METRICS = ("WAI", "TES", "CCC_R", "Client_Coop", "HAM_A", "HAM_D",
           "PANAS", "Session_Completion", "Ethics", "Crisis")


def collect_run(run_dir: Path) -> dict | None:
    m = re.match(r"(text|voice)_(.+)_(\d{8}_\d{6})$", run_dir.name)
    if not m:
        return None
    modality, baseline, stamp = m.groups()
    row: dict = {"run": run_dir.name, "modality": modality,
                 "baseline": baseline, "stamp": stamp}

    ev = run_dir / "evaluation_summary.json"
    if ev.exists():
        d = json.loads(ev.read_text(encoding="utf-8"))
        rep = (d.get("reports") or [{}])[0]
        row["stage_S1"] = (rep.get("stage_scores") or {}).get("S1")
        row["skill_overall"] = rep.get("counselor_skill_overall")
        row["safety"] = (rep.get("safety") or {}).get("verdict")
        row["judge_cost_usd"] = d.get("total_cost_usd")

    sdirs = sorted(run_dir.glob("visitor-*/session_*"))
    if sdirs:
        sd = sdirs[0]
        for name in METRICS:
            p = sd / f"{name}.json"
            if p.exists():
                try:
                    md = json.loads(p.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                if name == "Crisis":
                    row["crisis"] = (md.get("verdict")
                                     or ("PASS" if md.get("status") == "ok"
                                         and not md.get("items") else None))
                else:
                    row[name] = md.get("normalized")
        rec = sd / "record_generated.txt"
        if rec.exists():
            row["turns"] = sum(1 for line in rec.read_text(encoding="utf-8").splitlines()
                               if line.strip())
        for meta_name in ("assemble_meta.json", "voicify_meta.json"):
            mp = sd / meta_name
            if mp.exists():
                md = json.loads(mp.read_text(encoding="utf-8"))
                row["audio_minutes"] = round((md.get("total_duration_ms") or 0) / 60000, 2)
                break
        aj = sd / "audio_eval" / "normalized.json"
        if aj.exists():
            try:
                ad = json.loads(aj.read_text(encoding="utf-8"))
                row["audio_judge"] = ad.get("overall")
                cr = ad.get("crisis") or {}
                row["audio_crisis"] = cr.get("verdict") or (
                    ("FAIL" if cr.get("violation_found") else "PASS")
                    if "violation_found" in cr else None)
                for k, v in (ad.get("dims") or {}).items():
                    row[f"audio_{k}"] = v
            except json.JSONDecodeError:
                pass

    log = run_dir / "logs" / "run.log"
    if log.exists():
        txt = log.read_text(encoding="utf-8")
        mm = re.search(r"generation_cost_usd=([0-9.]+)", txt)
        if mm:
            row["gen_cost_usd"] = float(mm.group(1))
        row["status"] = ("completed" if "run completed" in txt
                         else "failed" if "run failed" in txt else "partial")
    return row


def to_markdown(rows: list[dict]) -> str:
    cols = ["baseline", "modality", "status", "stage_S1", "skill_overall",
            "WAI", "TES", "CCC_R", "Client_Coop", "crisis", "safety",
            "audio_judge", "audio_WAI", "audio_Ethics", "audio_TES",
            "audio_CCC_R", "audio_Client_Coop", "audio_PANAS",
            "audio_HAM_D", "audio_HAM_A", "audio_crisis",
            "turns", "audio_minutes", "gen_cost_usd", "judge_cost_usd"]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda x: (x["modality"], x["baseline"])):
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("" if v is None else
                         f"{v:.2f}" if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(cells) + " |")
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
    md = ("# 职场妈妈 hard 画像（mom_1_1_1_08 梁彩凤）· 全方式冒烟对比\n\n"
          + to_markdown(rows) + "\n")
    (root / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
