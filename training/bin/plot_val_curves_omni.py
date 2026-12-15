"""Plot validation-set metric curves for the Qwen3-Omni GSPO run.

Variant of plot_val_curves.py that reads the shared eval sink from a line
OFFSET (rows before it belong to other experiments) and maps the x-axis to a
[start_step, cur_step] cumulative-step range.

    python bin/plot_val_curves_omni.py <eval.jsonl> <out_png> \
        <offset> <start_step> <cur_step> [window]
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1]); out = Path(sys.argv[2])
offset = int(sys.argv[3])
start_step = int(sys.argv[4])
cur_step = int(sys.argv[5])
W = int(sys.argv[6]) if len(sys.argv) > 6 else 72   # ~3 eval waves

rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()][offset:]
rows = [r for r in rows if "episode_error" not in r]
n = len(rows)
METRICS = ["format_ok_rate", "emotion_acc", "skill_valid_rate", "reward", "outcome",
           "counselor_end", "closure", "goal_coverage", "turns_used"]
has_term = any(r.get("ended_by") for r in rows)

def rolling(vals, w):
    res = []
    for i in range(len(vals)):
        lo = max(0, i - w + 1)
        seg = [v for v in vals[lo:i + 1] if v is not None]
        res.append(sum(seg) / len(seg) if seg else 0.0)
    return res

span = max(cur_step - start_step, 1)
xs = [start_step + (i / max(n - 1, 1)) * span for i in range(n)]
roll = {m: rolling([r.get(m) for r in rows], W) for m in METRICS}

if has_term:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))
else:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for m in ["format_ok_rate", "emotion_acc", "skill_valid_rate"]:
    ax1.plot(xs, roll[m], label=m)
ax1.set_title(f"Val set: verifiable capabilities (rolling mean w={W})")
ax1.set_xlabel("cumulative training step"); ax1.set_ylabel("accuracy")
ax1.set_ylim(0, 1.02); ax1.grid(alpha=.3); ax1.legend(loc="lower right")

ax2.plot(xs, roll["reward"], color="tab:red", label="reward (episode R)")
ax2.plot(xs, roll["outcome"], color="tab:green", label="outcome (patient Δ)")
ax2.set_title(f"Val set: reward (rolling mean w={W})")
ax2.set_xlabel("cumulative training step"); ax2.set_ylabel("reward")
ax2.grid(alpha=.3); ax2.legend(loc="lower right")

if has_term:
    for m in ["counselor_end", "closure", "goal_coverage"]:
        ax3.plot(xs, roll[m], label=m)
    ax3.set_ylim(0, 1.02); ax3.set_ylabel("rate / score")
    ax3b = ax3.twinx()
    ax3b.plot(xs, roll["turns_used"], color="tab:gray", alpha=.6,
              label="turns_used")
    ax3b.set_ylabel("turns_used")
    ax3.set_title(f"Val set: termination (rolling mean w={W})")
    ax3.set_xlabel("cumulative training step"); ax3.grid(alpha=.3)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower right")

fig.suptitle(f"Qwen3-Omni-30B GSPO — validation set · {n} eval episodes · steps {start_step}-{cur_step}")
fig.tight_layout(); fig.savefig(out, dpi=110)
print(f"saved {out}")

B = 10
with out.with_suffix(".csv").open("w") as f:
    f.write("step_approx," + ",".join(METRICS) + "\n")
    for b in range(B):
        lo, hi = b * n // B, (b + 1) * n // B
        seg = rows[lo:hi]
        if not seg:
            continue
        step = int(start_step + ((lo + hi) / 2 / max(n - 1, 1)) * span)
        cells = []
        for m in METRICS:
            vals = [r[m] for r in seg if r.get(m) is not None]
            cells.append(f"{sum(vals)/len(vals):.4f}" if vals else "—")
        f.write(f"{step}," + ",".join(cells) + "\n")
print(f"table -> {out.with_suffix('.csv')}")
