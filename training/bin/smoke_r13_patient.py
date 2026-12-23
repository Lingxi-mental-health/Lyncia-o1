"""r13 acceptance smoke #1: one full episode on the new patient path.

Exercises, against the real qianfan API and a real annotated PsychEval case:
  decision 1  patient driven by deepseek-v4-flash
  decision 2  full ground-truth profile in the patient prompt
  decision 3  session_index + prior-session recaps + last homework
  decision 4  hidden state produced by the third-party extractor, reward-side
  r12 carry   nothing resembling a hidden field reaches policy-visible text

The counselor is a scripted stub — this smoke is about the patient/extraction
half, so it needs no GPU and no served checkpoint.

  python bin/smoke_r13_patient.py [case_id] [session_index] [max_turns]
  e.g.  python bin/smoke_r13_patient.py cbt_1 3 6
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("HARNESS_PATIENT_BACKEND", "qianfan")
os.environ.setdefault("HARNESS_PATIENT_PROMPT", "psychagent")
os.environ.setdefault("HARNESS_EXTRACTOR_BACKEND", "qianfan")
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(_k, None)
os.environ["no_proxy"] = os.environ["NO_PROXY"] = "*"

from harness_rl.agent.episode import run_episode          # noqa: E402
from harness_rl.data.course_states import (load_annotated_case, load_state,  # noqa: E402
                                           persona_for_case)
from harness_rl.env.patient_env import _PsychAgentPrompt  # noqa: E402
from harness_rl.schema.closed_sets import EMOTIONS        # noqa: E402

LEAK_MARKERS = ("alliance_delta", "resistance_delta", '"emotion"',
                '"intensity"', '"crisis"', '"reply"')

SCRIPT = [
    "你好,欢迎回来。上次我们聊到你在会议上发言时的紧张,这一周过得怎么样?",
    "听起来那种紧张又冒出来了。能说说当时脑子里闪过的第一个念头吗?",
    "“他们会觉得我不专业”——这个念头出现的时候,你身体上有什么感觉?",
    "我们上次约定的记录练习,这周有试过吗?哪怕只记了一两次也算。",
    "你愿意在下周的例会上,只做一次简短发言来试试看吗?",
    "今天我们把这个练习定下来,先到这里。",
]


def main() -> int:
    case_id = sys.argv[1] if len(sys.argv) > 1 else "cbt_1"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    max_turns = int(sys.argv[3]) if len(sys.argv) > 3 else len(SCRIPT)

    state = load_state(f"course_states/annotations/{case_id}/s{k}.json")
    therapy, stem = case_id.split("_", 1)
    persona = persona_for_case(load_annotated_case(therapy, stem), therapy,
                               case_id)

    print(f"=== case {case_id} 第 {state.session_index} 次会话 "
          f"({state.modality}) ===")
    prompt = _PsychAgentPrompt(persona, state).render("上一周过得怎么样?")
    print(f"--- 患者 prompt ({len(prompt)} 字符) ---")
    print(prompt[:1400])
    print("  …[截断]…\n")

    turn = {"i": 0}

    def policy(messages: list[dict]):
        i = turn["i"]
        turn["i"] += 1
        spoken = SCRIPT[min(i, len(SCRIPT) - 1)]
        end = "</end>" if i >= len(SCRIPT) - 1 else ""
        raw = ("<think><assessment>推进本次目标。</assessment>"
               "<client_state>来访者情绪<emotion>焦虑</emotion>,强度中等。</client_state>"
               "<skill>empathic_validation</skill>"
               "<strategy>先共情再具体化。</strategy></think>\n" + spoken + end)
        return raw

    res = run_episode(policy, persona, max_turns=max_turns,
                      group_id="smoke_0", reward_mode="legacy",
                      termination=True, course_state=state)

    print("--- 对话 ---")
    for i, t in enumerate(res.turns):
        print(f"[{i}] 咨询师: {t.counselor_spoken[:60]}")
        print(f"    来访者: {t.patient_utterance[:90]}")
        print(f"    truth={t.truth_emotion or '-'} pred={t.pred_emotion} "
              f"emotion_r={t.reward.emotion}")

    leaks = [(i, m) for i, t in enumerate(res.turns) for m in LEAK_MARKERS
             if m in t.patient_utterance]
    off_set = [t.truth_emotion for t in res.turns
               if t.truth_emotion and t.truth_emotion not in EMOTIONS]

    print("\n--- 结论 ---")
    print("metrics:", json.dumps(res.metrics(), ensure_ascii=False))
    print("judge_errors:", res.judge_errors or "无")
    print(f"泄漏检出: {leaks or '0(通过)'}")
    print(f"闭集外情绪: {off_set or '0(通过)'}")
    ok = not leaks and not off_set and len(res.turns) > 1
    print("SMOKE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
