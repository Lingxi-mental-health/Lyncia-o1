"""WP5: export the PsychEval seed into a trainable SFT dataset.

Input : artifacts/seed_cbt.jsonl (70k rows: {messages(history+target), labels, meta})
Output: artifacts/sft_qwen35_counselor.jsonl — standard chat `messages` JSONL
        (system + history + assistant target with four-tag <think>), accepted by
        LLaMA-Factory (sharegpt/messages) and Relax SFT alike.

System prompt mirrors the RL harness (OuterHarness.COUNSELOR_SYSTEM) so SFT and
RL see the same contract; the per-session harness block is approximated with a
generic assessment-stage context (PsychEval cases lack our planner's fields).

    python bin/build_sft_dataset.py [--eval-frac 0.02]

--v3 (sft-r3): input artifacts/seed_v3.jsonl; the per-row system prompt is the
SHARED train/eval template (prompts/counsel/<modality>/system_ours.jinja2)
rendered from the row's course state (meta.state_ref) — replacing the v1
"自行判断阶段" erasure with the real 阶段/档案/聚焦/历史/作业 sections. Rows
without a state file (cases excluded from course states) are skipped.

    python bin/build_sft_dataset.py --v3 [--eval-frac 0.02]
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.env.outer_harness import COUNSELOR_SYSTEM
from harness_rl.schema.closed_sets import EMOTIONS, SKILLS

SEED = Path("artifacts/seed_cbt.jsonl")
OUT_TRAIN = Path("artifacts/sft_qwen35_counselor.train.jsonl")
OUT_EVAL = Path("artifacts/sft_qwen35_counselor.eval.jsonl")

SYSTEM = COUNSELOR_SYSTEM.format(
    emotions="、".join(EMOTIONS), skills=", ".join(SKILLS)
) + "\n\n[本次会谈上下文——由外部系统提供,不要向来访者复述]\n按对话进展自行判断当前咨询阶段与目标。"

SEED_V3 = Path("artifacts/seed_v3.jsonl")
OUT_TRAIN_V3 = Path("artifacts/sft_r3_counselor.train.jsonl")
OUT_EVAL_V3 = Path("artifacts/sft_r3_counselor.eval.jsonl")


def _v3_system(state_ref: str, cache: dict) -> str | None:
    """Shared-template system prompt, cached per state file."""
    if state_ref in cache:
        return cache[state_ref]
    from harness_rl.data.course_states import load_state
    from harness_rl.orchestra.renderer import render_counselor_system
    try:
        txt = render_counselor_system(load_state(state_ref))
    except FileNotFoundError:
        txt = None
    cache[state_ref] = txt
    return txt


def main():
    eval_frac = 0.02
    if "--eval-frac" in sys.argv:
        eval_frac = float(sys.argv[sys.argv.index("--eval-frac") + 1])
    v3 = "--v3" in sys.argv

    seed = SEED_V3 if v3 else SEED
    out_train = OUT_TRAIN_V3 if v3 else OUT_TRAIN
    out_eval = OUT_EVAL_V3 if v3 else OUT_EVAL
    sys_cache: dict = {}

    rng = random.Random(0)
    n_train = n_eval = n_skip = 0
    with seed.open(encoding="utf-8") as f, \
         out_train.open("w", encoding="utf-8") as ftr, \
         out_eval.open("w", encoding="utf-8") as fev:
        for line in f:
            row = json.loads(line)
            body = list(row["messages"])
            if v3:
                ref = row["meta"].get("state_ref")
                system = _v3_system(ref, sys_cache) if ref else None
                if system is None:
                    n_skip += 1
                    continue
            else:
                system = SYSTEM
                # Qwen chat template requires a user turn before the assistant:
                # counselor-opens rows get the session-start placeholder
                if body and body[0]["role"] == "assistant":
                    body.insert(0, {"role": "user",
                                    "content": "(咨询开始,请你先开口。)"})
            msgs = [{"role": "system", "content": system}] + body
            rec = {"messages": msgs, "meta": row["meta"]}
            out = json.dumps(rec, ensure_ascii=False) + "\n"
            # eval split by CASE (avoid leakage of same-case turns).
            # v3 uses a stable hash (builtin hash() is per-process randomized
            # and made the v1 split non-reproducible — kept there as-is).
            case_key = f"{row['meta']['therapy']}/{row['meta']['case']}"
            if v3:
                import hashlib
                h = int(hashlib.md5(case_key.encode()).hexdigest()[:8], 16)
            else:
                h = hash(case_key)
            if rng.Random if False else (h % 10_000) < eval_frac * 10_000:
                fev.write(out); n_eval += 1
            else:
                ftr.write(out); n_train += 1
    extra = f"  skipped_no_state={n_skip}" if v3 else ""
    print(f"train={n_train}  eval={n_eval}{extra}  -> {out_train}, {out_eval}")


if __name__ == "__main__":
    main()
