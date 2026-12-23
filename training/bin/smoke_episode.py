"""End-to-end smoke: qianfan plays BOTH policy and patient (no GPU needed).

Validates: persona pool -> outer harness injection -> patient env JSON protocol
-> four-tag parsing -> verifiable rewards -> episode return.

    python bin/smoke_episode.py [n_episodes] [max_turns]
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl import config
from harness_rl.agent.episode import run_episode, save_episode
from harness_rl.data.persona_pool import load_pool


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    max_turns = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    client = config.qianfan_client()

    def policy(messages):
        raw = config.qianfan_chat(messages, temperature=0.7, max_tokens=512,
                                  client=client)
        # qianfan mangles the literal <think> token (collides with deepseek's
        # own reasoning tag): rewrites it to <thinking> or strips it entirely.
        # Normalize ONLY here — the format gate stays strict for the real
        # (local) policy.
        txt = (raw.replace("<thinking>", "<think>", 1)
                  .replace("</thinking>", "</think>", 1).strip())
        for junk in ("thinking", "response"):  # bare-word variants
            if txt.startswith(junk):
                txt = txt[len(junk):].lstrip(" :\n")
        if not txt.startswith("<think>") and txt.startswith("<assessment>"):
            end = txt.rfind("</strategy>")
            if end != -1:
                end += len("</strategy>")
                txt = f"<think>{txt[:end]}</think>\n{txt[end:].strip()}"
        return txt

    pool = load_pool("rft", therapies=("cbt",))
    print(f"pool: {len(pool)} cbt/rft personas")
    out_dir = config.REPO_ROOT / "artifacts" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, persona in enumerate(pool[:n]):
        print(f"\n=== episode {i}: persona {persona.persona_id} ===")
        res = run_episode(policy, persona, max_turns=max_turns,
                          group_id=f"smoke{i}", patient_client=client,
                          reward_mode=os.environ.get("HARNESS_REWARD_MODE",
                                                     "legacy"))
        for t in res.turns:
            print(f"  [患者/{t.truth_emotion}] {t.patient_utterance[:60]}")
            print(f"  [咨询师 pred={t.pred_emotion} r={t.reward.value():.2f} "
                  f"viol={t.reward.violations}] {t.counselor_spoken[:60]}")
        print("  metrics:", res.metrics())
        save_episode(res, out_dir / f"episode_{i}.json")

    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
