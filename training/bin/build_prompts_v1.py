"""Emit the v1 (session-slice) RL prompt pool from precomputed course states.

One row per episode task, Relax --prompt-data JSONL shape (the v0 pool from
bin/build_prompts.py is frozen and untouched). Each row references a course
state by `state_ref`; all 8 GSPO group members of a row share it byte-exactly.

Category weights over session slices (plan §Phase 2):
    k1        0.25   session 1 (empty profile — persona discovery)
    s1_later  0.15   问题概念化与目标设定, k>1
    s2        0.35   核心认知与行为干预
    s3        0.25   巩固与复发预防 (closing-heavy — trains </end> timing)

Sampling is seeded + deterministic; categories short on unique slices are
padded by repetition (each repeat is a fresh episode rollout anyway).

Usage:
  python bin/build_prompts_v1.py [--total 2000] [--seed 7]
      [--states artifacts/course_states/annotations]
      [--out artifacts/prompts_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl import config
from harness_rl.orchestra.schemas import STAGE_TO_MACRO

WEIGHTS = {"k1": 0.25, "s1_later": 0.15, "s2": 0.35, "s3": 0.25}


def categorize(state: dict) -> str:
    if state["session_index"] == 1:
        return "k1"
    macro = STAGE_TO_MACRO.get(state.get("stage", ""), "intervention")
    return {"conceptualization": "s1_later", "intervention": "s2",
            "consolidation": "s3"}[macro]



def _balanced_draw(pool: list[dict], want: int, rng: random.Random) -> list[dict]:
    """Split `want` evenly over the therapies present in `pool`.

    A therapy with fewer slices than its share is cycled with replacement (the
    slices repeat, which is what the unbalanced path already does globally) so
    the quota is still met; leftovers from rounding go to the largest pools.
    """
    by_t: dict[str, list[dict]] = {}
    for m in pool:
        by_t.setdefault(m["therapy"], []).append(m)
    if not by_t:
        return []
    names = sorted(by_t)
    base, extra = divmod(want, len(names))
    # rounding remainder to the biggest pools first — never starves a small one
    order = sorted(names, key=lambda t: -len(by_t[t]))
    quota = {t: base + (1 if i < extra else 0) for i, t in enumerate(order)}
    out: list[dict] = []
    for t in names:
        sub, k = by_t[t], quota[t]
        if k <= 0:
            continue
        out.extend((sub * (k // len(sub) + 1))[:k] if k > len(sub)
                   else rng.sample(sub, k))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path,
                    default=config.REPO_ROOT / "artifacts" / "course_states"
                    / "annotations")
    ap.add_argument("--out", type=Path,
                    default=config.REPO_ROOT / "artifacts" / "prompts_v1.jsonl")
    ap.add_argument("--total", type=int, default=0,
                    help="rows to emit (0 = one per available slice, "
                         "reweighted by category)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--therapy-balance", action="store_true",
                    help="draw each stage category equally across the five "
                         "therapy pools (r11). The source annotations are "
                         "cbt-heavy (cbt 44%% / bt 11%%) while PsychEval scores "
                         "the five schools equally, so without this the "
                         "over-represented school gets ~3.4x the RL exposure "
                         "— r10's cbt was both the most-trained school and the "
                         "only one close to the paper (CTRS 8.92 vs 9.41).")
    ap.add_argument("--val-frac", type=float, default=0.05,
                    help="fraction of CASES held out into <out>_val.jsonl "
                         "(same-distribution training-time eval set)")
    args = ap.parse_args()

    import hashlib

    def is_val(case_id: str) -> bool:
        h = int(hashlib.md5(f"v1split/{case_id}".encode()).hexdigest()[:8], 16)
        return (h % 10_000) < args.val_frac * 10_000

    artifacts = config.REPO_ROOT / "artifacts"
    buckets: dict[str, list[dict]] = {k: [] for k in WEIGHTS}
    val_rows: list[dict] = []
    for fp in sorted(args.states.glob("*/s*.json")):
        state = json.loads(fp.read_text(encoding="utf-8"))
        ref = str(fp.relative_to(artifacts))
        meta = {
            "case_id": state["case_id"],
            "session_index": state["session_index"],
            "therapy": state["modality"],
            "state_ref": ref,
            "provenance": state.get("provenance", "annotation"),
        }
        if is_val(state["case_id"]):
            val_rows.append(meta)
        else:
            buckets[categorize(state)].append(meta)

    total = args.total or sum(len(b) for b in buckets.values())
    rng = random.Random(args.seed)
    rows: list[dict] = []
    for cat, weight in WEIGHTS.items():
        pool = buckets[cat]
        if not pool:
            print(f"WARNING: no slices in category {cat}")
            continue
        want = round(total * weight)
        if args.therapy_balance:
            picks = _balanced_draw(pool, want, rng)
        else:
            picks = (pool * (want // len(pool) + 1))[:want] if want > len(pool) \
                else rng.sample(pool, want)
        rows.extend(picks)
    rng.shuffle(rows)

    def _write(path: Path, metas: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for meta in metas:
                row = {
                    "messages": [{
                        "role": "user",
                        "content": (f"[counseling-episode-v1] case={meta['case_id']}"
                                    f" k={meta['session_index']}")
                    }],
                    "metadata": {**meta, "split": "rft", "prompt_version": "v1"},
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write(args.out, rows)
    val_path = args.out.with_name(args.out.stem + "_val.jsonl")
    _write(val_path, val_rows)
    print(f"val: {len(val_rows)} rows ({len({m['case_id'] for m in val_rows})} "
          f"held-out cases) -> {val_path}")

    from collections import Counter
    cats = Counter(categorize(json.loads(
        (artifacts / m["state_ref"]).read_text(encoding="utf-8")))
        for m in rows)
    print(f"wrote {len(rows)} rows -> {args.out}")
    print("category mix:", dict(cats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
