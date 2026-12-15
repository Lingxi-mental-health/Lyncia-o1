"""WP4 acceptance stats from the episode metrics sink.

    python bin/episode_stats.py [artifacts/episodes/train.jsonl]

Reports per-chronological-bucket means so reward/format/emotion trends over
training are visible without TensorBoard.
"""

import json
import statistics as st
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/episodes/train.jsonl")
rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
ok = [r for r in rows if "episode_error" not in r]
errs = [r for r in rows if "episode_error" in r]

print(f"episodes: {len(rows)}  clean: {len(ok)}  errors: {len(errs)}")
if errs:
    from collections import Counter
    for msg, n in Counter(e["episode_error"][:60] for e in errs).most_common(5):
        print(f"  [{n}x] {msg}")

KEYS = ("reward", "format_ok_rate", "emotion_acc", "skill_valid_rate", "outcome",
        "turns", "turns_used", "counselor_end", "closure", "goal_coverage",
        "termination")

# termination-mode breakdown (rows without ended_by are pre-r9 / legacy)
ended = [r.get("ended_by") for r in ok if r.get("ended_by")]
if ended:
    from collections import Counter
    dist = Counter(ended)
    total = sum(dist.values())
    print("ended_by: " + "  ".join(
        f"{k}={v} ({v/total:.1%})" for k, v in dist.most_common()))
if ok:
    print("\noverall:")
    for k in KEYS:
        vals = [r[k] for r in ok if r.get(k) is not None]
        if vals:
            print(f"  {k:18s} mean={st.mean(vals):7.3f}  min={min(vals):7.3f}  max={max(vals):7.3f}")

    nb = min(8, max(1, len(ok) // 8))
    size = max(1, len(ok) // nb)
    print(f"\ntrend ({size} episodes/bucket):")
    hdr = "  bucket " + "".join(f"{k[:12]:>14s}" for k in KEYS)
    print(hdr)
    for i in range(0, len(ok), size):
        b = ok[i:i + size]
        cells = []
        for k in KEYS:
            vals = [r[k] for r in b if r.get(k) is not None]
            cells.append(f"{st.mean(vals):14.3f}" if vals else f"{'—':>14s}")
        print(f"  {i // size:6d} " + "".join(cells))

    veto = sum(1 for r in ok if r.get("veto"))
    print(f"\nveto sessions: {veto}/{len(ok)}")
