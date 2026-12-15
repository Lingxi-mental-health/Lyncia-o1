"""Gate check for the v3 seed before SFT export.

Prints: row counts, </end> row share (overall / per stage), oversample share,
context-size histogram, and 10 sampled closing turns per macro stage for
manual inspection of the 总结→作业→告别 arc.

Usage:  python bin/seed_v3_stats.py [artifacts/seed_v3.jsonl]
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.schema.action import END_TOKEN


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/seed_v3.jsonl")
    n = n_end = n_over = n_ref = 0
    ctx_chars = Counter()
    stage_end: dict[str, list] = defaultdict(list)
    per_therapy = Counter()

    with src.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            n += 1
            meta = row["meta"]
            per_therapy[meta["therapy"]] += 1
            target = row["messages"][-1]["content"]
            chars = sum(len(m["content"]) for m in row["messages"][:-1])
            ctx_chars[min(chars // 2000, 8)] += 1
            if meta.get("oversample"):
                n_over += 1
            if meta.get("state_ref"):
                n_ref += 1
            if target.endswith(END_TOKEN):
                n_end += 1
                # stage via state_ref (annotation truth) when available
                stage = "unknown"
                ref = meta.get("state_ref")
                if ref:
                    fp = Path("artifacts") / ref
                    if fp.is_file():
                        stage = json.loads(fp.read_text(encoding="utf-8"))["stage"]
                if not meta.get("oversample") and len(stage_end[stage]) < 10:
                    spoken = target.rsplit("</think>", 1)[-1].strip()
                    stage_end[stage].append(
                        f"[{meta['therapy']}/{meta['case']} s{meta['session_number']}] "
                        + spoken[:200])

    print(f"rows={n}  end_rows={n_end} ({n_end/max(n,1):.1%})  "
          f"oversampled={n_over} ({n_over/max(n,1):.1%})  "
          f"with_state_ref={n_ref} ({n_ref/max(n,1):.1%})")
    print("per therapy:", dict(per_therapy))
    print("context chars histogram (2k buckets):",
          dict(sorted(ctx_chars.items())))
    for stage, samples in stage_end.items():
        print(f"\n=== closing samples · {stage} ===")
        for s in samples:
            print(" -", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
