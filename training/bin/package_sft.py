"""WP5 prep: package the PsychEval seed into SFT-ready datasets.

Input : artifacts/seed_cbt.jsonl   (70k rows, four-tag turns w/ <emotion>)
Output: artifacts/sft/
  - sft_train.sharegpt.json  (LLaMA-Factory sharegpt format)
  - sft_val.sharegpt.json    (held-out CASES, not random rows — no leakage)
  - MANIFEST.json            (counts, split case lists, closed-set versions)

System prompt matches the RL outer harness (OuterHarness.system_messages) so
SFT teaches the exact format the RL policy will be asked for.

    python bin/package_sft.py [val_cases_per_therapy=3]
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.env.outer_harness import COUNSELOR_SYSTEM
from harness_rl.schema.closed_sets import EMOTIONS, SKILLS, EMOTION_SET_VERSION


def main():
    val_per_therapy = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    root = Path(__file__).resolve().parents[1] / "artifacts"
    out_dir = root / "sft"
    out_dir.mkdir(exist_ok=True)

    sys_prompt = COUNSELOR_SYSTEM.format(
        emotions="、".join(EMOTIONS), skills=", ".join(SKILLS))

    by_case = defaultdict(list)
    for line in (root / "seed_cbt.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        by_case[(r["meta"]["therapy"], r["meta"]["case"])].append(r)

    rng = random.Random(42)
    cases_by_th = defaultdict(list)
    for th, case in by_case:
        cases_by_th[th].append(case)
    val_cases = set()
    for th, cases in cases_by_th.items():
        rng.shuffle(cases)
        val_cases.update((th, c) for c in cases[:val_per_therapy])

    def to_sharegpt(rows):
        out = []
        for r in rows:
            conv = [{"from": "system", "value": sys_prompt}]
            for m in r["messages"]:
                conv.append({
                    "from": "human" if m["role"] == "user" else "gpt",
                    "value": m["content"],
                })
            # ensure alternation: merge leading history into first human turn
            # is left to the trainer's template; here we keep raw turns.
            out.append({"conversations": conv})
        return out

    train_rows, val_rows = [], []
    for key, rows in by_case.items():
        (val_rows if key in val_cases else train_rows).extend(rows)

    (out_dir / "sft_train.sharegpt.json").write_text(
        json.dumps(to_sharegpt(train_rows), ensure_ascii=False),
        encoding="utf-8")
    (out_dir / "sft_val.sharegpt.json").write_text(
        json.dumps(to_sharegpt(val_rows), ensure_ascii=False),
        encoding="utf-8")
    manifest = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "val_cases": sorted(f"{t}/{c}" for t, c in val_cases),
        "emotion_set_version": EMOTION_SET_VERSION,
        "n_emotions": len(EMOTIONS),
        "n_skills_closed": len(SKILLS),
        "system_prompt_sha": hash(sys_prompt) & 0xFFFFFFFF,
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
