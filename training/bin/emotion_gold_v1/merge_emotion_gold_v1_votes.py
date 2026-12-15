#!/usr/bin/env python3
"""Merge v1 relabel votes into accepted candidates and a human-review queue."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
SEVERE_FLAGS = {"mixed_emotions", "unnatural", "privacy_risk", "label_unclear"}


def read(path: Path) -> dict[str, dict]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("status") == "ok":
                result[row["id"]] = row
    return result


def classify(a: dict, b: dict, arb: dict | None) -> tuple[str, str, list[str]]:
    va, vb = a["vote"], b["vote"]
    flags = sorted(set(va["quality_flags"]) | set(vb["quality_flags"]))
    if not va["is_single_emotion"] or not vb["is_single_emotion"] or SEVERE_FLAGS & set(flags):
        return "rejected", (arb or a)["vote"]["label"], ["mixed_or_quality_risk"]
    if va["label"] != vb["label"]:
        if arb is None:
            return "blocked", "", ["missing_arbitration"]
        return "needs_human_review", arb["vote"]["label"], ["dual_vote_disagreement"]
    reasons = []
    if va["confidence"] != "high" or vb["confidence"] != "high":
        reasons.append("not_both_high_confidence")
    if va["label"] in {"麻木", "厌恶"}:
        reasons.append("mandatory_label_review")
    return ("accepted_candidate" if not reasons else "needs_human_review",
            va["label"], reasons)


def compact_vote(row: dict) -> dict:
    """Keep vote provenance without duplicating the large source payload."""
    return {key: row[key] for key in ("vote", "provider", "model", "prompt_version",
                                      "usage", "attempts", "status") if key in row}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terra", type=Path, default=BASE / "relabel_terra_or.jsonl")
    ap.add_argument("--gemini", type=Path, default=BASE / "relabel_gemini37.jsonl")
    ap.add_argument("--sol", type=Path, default=BASE / "relabel_sol_arbitration.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "source_candidates.merged.jsonl")
    ap.add_argument("--stats", type=Path, default=BASE / "source_candidates.stats.json")
    args = ap.parse_args()
    terra, gemini, sol = read(args.terra), read(args.gemini), read(args.sol)
    shared = sorted(set(terra) & set(gemini))
    rows = []
    for key in shared:
        status, label, reasons = classify(terra[key], gemini[key], sol.get(key))
        rows.append({"id": key, "status": status, "resolved_label": label,
                     "review_reasons": reasons, "source": terra[key]["source"],
                     "votes": {"terra": compact_vote(terra[key]),
                               "gemini37": compact_vote(gemini[key]),
                               **({"sol": compact_vote(sol[key])} if key in sol else {})}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {
        "n": len(rows), "status": dict(Counter(r["status"] for r in rows)),
        "resolved_labels": dict(Counter(r["resolved_label"] for r in rows)),
        "dual_agreement": sum(r["votes"]["terra"]["vote"]["label"] ==
                              r["votes"]["gemini37"]["vote"]["label"] for r in rows),
        "arbitrated": sum("sol" in r["votes"] for r in rows),
    }
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
