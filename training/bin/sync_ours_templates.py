"""Build + sync the shared counselor system templates (train/eval parity).

For each modality, system_ours.jinja2 =
    HEAD  — everything before 【输出格式】 in the official PsychAgent
            prompts/psychagent/<modality>/counsel/system.jinja2 (role, stage,
            modality-specific profile sections, focus, history, homework,
            style — kept verbatim so eval-side semantics are unchanged), plus
    TAIL  — our four-tag output contract (<think> four tags + <emotion>
            closed set + plain tag-free spoken + </end> closing rule), with
            the closed-set lists baked in from harness_rl.schema.closed_sets.

Directions:
  1. generate  eval head + our tail -> harness prompts/counsel/<m>/system_ours.jinja2
  2. push      harness system_ours.jinja2 -> eval prompts/psychagent/<m>/counsel/
  3. pull-aux  eval summary/profile templates -> harness prompts/{summary,profile}/<m>/
               (verbatim: training-side state generation must match eval's
               summary/profile distribution exactly)
  4. summary_ours  official summary system + course-Termination rule ->
               harness prompts/summary/<m>/system_ours.jinja2 -> eval repo.
               Makes the eval course loop's `_is_termination` branch reachable
               (官方枚举无 Termination 选项 → course 恒跑满 max_sessions);
               gated by runtime `psychagent_summary_system_filename`, official
               baselines untouched.

The harness copies are the source of truth once generated; rerun with
--regenerate only when the upstream eval templates change. Files are plain
copies (not symlinks) so the eval repo stays self-contained.

Usage:  python bin/sync_ours_templates.py [--regenerate] [--check]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl.schema import closed_sets as cs
from harness_rl.schema.closed_sets import EMOTIONS

HARNESS_ROOT = Path(__file__).resolve().parents[1]
from harness_rl.data.external_reference import psychagent_path
EVAL_PROMPTS = psychagent_path("prompts", "psychagent")
OURS_NAME = "system_ours.jinja2"
MODALITIES = ("bt", "cbt", "het", "pdt", "pmt")
SPLIT_MARK = "【输出格式】"

# ---------------------------------------------------------------------------
# TAIL: emotion format plus session-scoped original ID:name skills.
# Keep candidate descriptions in state for the judge, not in the policy list.
# ---------------------------------------------------------------------------
TAIL_TEMPLATE = """【输出格式】
每一轮 assistant 回复必须严格遵循固定格式,且顺序固定:

1. 先输出以字符串 "<think>" 开头、"</think>" 结尾的思考块,用于内部推理,不直接面向来访者。
2. 紧接其后换行输出对来访者说的话(纯口语,可直接朗读,不含任何标签)。

输出示例(严格模仿其标签结构):
<think><assessment>来访者担心明天汇报失败,并自责准备不足。</assessment><client_state>对表现评价敏感,愿意继续梳理;最新一句表达的情绪<emotion>{emo_example}</emotion>{inten_example}。</client_state><skill>候选中的ID:对应的技能名称</skill><strategy>先承接担忧与自责,再区分事实和灾难化预测。</strategy></think>
听起来你一边担心明天表现不好,一边也在责怪自己准备得不够。我们可以先看看,你最担心发生的具体情况是什么。

约束:
- 回复第一个字符必须是 "<think>" 的 "<",不要写 "thinking" 等任何变体
- <emotion> 取值只能是:{emotions}{emo_rules}
- <skill> 只能选择下方原始候选技能，输出“skill_id:skill_name”；多个技能用分号分隔。ID 与名称必须对应同一候选条目，不得编造或改写。
- think 内四个标签各恰好一次、按示例顺序;think 中 assessment、client_state、strategy 要精简；skill 名称按候选原文填写
- </think> 之后是纯口语,可直接朗读,不含任何标签
- 危机情况(自伤/伤人等)立即优先安全,不做技术操作

---

【<think> 内部各子模块说明】
- <assessment>:基于来访者最近回应与【本次会话聚焦目标】,评估当前会话进展。
  - 若聚焦目标尚未充分探索,指出需要深化的方向或下一步。
  - 若已基本探索完成,指出应进入总结/结束流程。

- <client_state>:简要分析来访者当前的情绪状态与主要认知特点;{cstate_rule}

- <skill>:根据本场流派和当前对话，从下方候选中选择本轮实际使用的 1–2 个 atomic skills。连续多轮确实使用同一技能时应保持一致，不为变化而更换标签。

- <strategy>:结合以上三个部分,说明本轮回复的微观目标,以及如何具体运用所选技能(只写思路,不写完整台词)。

【口语部分要求】
- 使用中文第一人称"我"与来访者对话;
- 不出现 "<think> / assessment / skill / strategy" 等内部术语;
- 内容与语气与 <strategy> 保持一致。

---

【参考技能列表】
以下为本场全部原始候选技能（ID｜流派｜名称）。数字 ID 仅在所属流派与本场候选内解释。
{{% for skill in suggested_skills %}}- {{{{ skill.skill_id }}}}｜{{{{ skill.sect }}}}｜{{{{ skill.skill_name }}}}
{{% endfor %}}---

【会话结束规则】
- 当 <assessment> 判断「本次会话聚焦目标已充分探索」时,应在后续轮次中进入结束流程(总结本次收获、巩固要点、布置或衔接作业、预告下次会谈)。
- 结束那一轮,口语部分的最后必须以 `</end>` 收尾,且最后一句不能是问句。
- `</end>` 只在明确做结束动作的那一轮出现;未到结束时机时,绝不要输出 `</end>`。"""


def build_tail() -> str:
    v2 = cs.EMOTION_SET_VERSION == "v2"
    # r14: the 14-class set splits 羞耻/内疚 and 抑郁/无望 on DEFINITIONS, so a
    # bare label list is not enough for the policy to pick correctly — ship each
    # label with its discriminating aliases.
    emotions = ("\n" + "\n".join(f"  · {lab}({', '.join(al[:4])})"
                                  for lab, al in EMOTIONS.items())
                if v2 else "、".join(EMOTIONS))
    emo_rules = ("""
- <emotion> 可以给 1-%d 个标签,用分号分隔,**按强度从高到低**排列,第一个是主导情绪
  · 标注对象是最新一轮来访者发言者在**说话这一刻表达出来**的情绪,不是前面
    <client_state> prose 的结构化摘要,也不是咨询师对其潜在整体状态的推断
  · 上文只用于短应答/省略/指代消歧,以及判断回忆是否在此刻重新激活;不能用会谈底色
    覆盖最新一句的实际文本证据。复述往事而此刻已平复时,不把往事情绪当成当前 emotion
  · 没有前置来访者发言的咨询师开场轮固定输出「无情绪表达」强度 1;该值只用于格式占位
  · 「无情绪表达」与「麻木」不得与其他标签共现:前者是本轮没有表达任何情绪,
    后者是明确说了"感觉不到/空了"
- <intensity> 与 <emotion> **一一对应、个数相同**,取值 %d-%d 的整数,同样降序;
  「无情绪表达」的强度固定为 %d""" % (cs.MAX_EMOTION_LABELS, cs.INTENSITY_MIN,
                                      cs.INTENSITY_MAX, cs.INTENSITY_MIN)) if v2 else ""
    cstate_rule = ("prose 可综合判断来访者整体状态与认知特点;其中必须恰好包含一个 "
                   "<emotion> 标签和一个 <intensity> 标签,但二者只标最新来访者发言者"
                   "在说话此刻表达的情绪,不要求概括前面的 prose;取值与个数规则见上方"
                   "【输出格式】的约束。" if v2 else
                   "其中必须恰好包含一个 <emotion> 标签,取值来自上方情绪闭集。")
    return TAIL_TEMPLATE.format(
        emotions=emotions,
        emo_example=("焦虑;内疚" if v2 else "焦虑"),
        inten_example=("<intensity>4;2</intensity>" if v2 else "、强度中等"),
        emo_rules=emo_rules,
        cstate_rule=cstate_rule,
    )


# ---------------------------------------------------------------------------
# summary variant: the ONLY change vs the official summary system prompt is
# the next_session_stage enum line — adding the Termination option so a
# finished course can actually stop (runner._is_termination is a dead branch
# under the official 3-name enum). Identical line across the 5 modalities
# (verified 2026-07-29).
# ---------------------------------------------------------------------------
SUMMARY_ENUM_LINE = ('  - next_session_stage：下次所处治疗阶段（"问题概念化与目标设定", '
                     '"核心认知与行为干预" 或 "巩固与复发预防"）。  ')
SUMMARY_ENUM_OURS = ('  - next_session_stage：下次所处治疗阶段（"问题概念化与目标设定", '
                     '"核心认知与行为干预" 或 "巩固与复发预防"）；'
                     '仅当同时满足①当前已处于"巩固与复发预防"阶段、'
                     '②goal_assessment 显示治疗目标已基本达成、'
                     '③来访者状态稳定且无未处理的风险时，填 "Termination"，'
                     '表示疗程可以结束、不再安排下次会话（此时 next_session_focus 填空列表 []）。'
                     '不满足上述条件时绝不要填 "Termination"。  ')


def generate_summary(modality: str) -> str:
    src = EVAL_PROMPTS / modality / "summary" / "system.jinja2"
    text = src.read_text(encoding="utf-8")
    if text.count(SUMMARY_ENUM_LINE) != 1:
        raise RuntimeError(f"{src}: expected exactly one enum line to replace, "
                           f"found {text.count(SUMMARY_ENUM_LINE)}")
    return text.replace(SUMMARY_ENUM_LINE, SUMMARY_ENUM_OURS)


def generate(modality: str) -> str:
    src = EVAL_PROMPTS / modality / "counsel" / "system.jinja2"
    text = src.read_text(encoding="utf-8")
    if text.count(SPLIT_MARK) != 1:
        raise RuntimeError(f"{src}: expected exactly one {SPLIT_MARK!r}, "
                           f"found {text.count(SPLIT_MARK)}")
    head = text.split(SPLIT_MARK, 1)[0]
    # Keep the runtime budget when rebuilding from the original eval templates.
    head = head.replace('最多 40 轮交互',
                        '最多 {{ max_turns | default(40) }} 轮交互')
    return head + build_tail()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true",
                    help="rebuild system_ours.jinja2 from the eval sources "
                         "(otherwise existing harness copies are kept)")
    ap.add_argument("--check", action="store_true",
                    help="verify harness and eval copies are in sync; no writes")
    ap.add_argument("--harness-only", action="store_true",
                    help="regenerate/check only this repository; do not touch eval copies")
    args = ap.parse_args()

    ok = True
    for m in MODALITIES:
        # (counselor variant, generator) + (summary variant, generator)
        for sub, gen in (("counsel", generate), ("summary", generate_summary)):
            ours = HARNESS_ROOT / "prompts" / sub / m / OURS_NAME
            dst = EVAL_PROMPTS / m / sub / OURS_NAME

            if args.harness_only and sub == "summary":
                continue

            if args.regenerate or not ours.is_file():
                ours.parent.mkdir(parents=True, exist_ok=True)
                if not args.check:
                    if args.harness_only and ours.is_file():
                        text = ours.read_text(encoding="utf-8")
                        if SPLIT_MARK not in text:
                            raise RuntimeError(
                                f"{ours}: missing {SPLIT_MARK!r}")
                        rebuilt = text.split(SPLIT_MARK, 1)[0] + build_tail()
                    else:
                        rebuilt = gen(m)
                    ours.write_text(rebuilt, encoding="utf-8")
                    print(f"generated {ours.relative_to(HARNESS_ROOT)}")

            if args.harness_only:
                continue
            # push ours template harness -> eval
            if args.check:
                same = dst.is_file() and ours.is_file() and \
                    dst.read_bytes() == ours.read_bytes()
                print(f"{'OK ' if same else 'DIFF'} {m}/{sub}/{OURS_NAME}")
                ok &= same
            else:
                shutil.copyfile(ours, dst)
                print(f"pushed    -> {dst}")

        if args.harness_only:
            continue
        # pull summary/profile templates eval -> harness (verbatim)
        for role in ("summary", "profile"):
            for fname in ("system.jinja2", "user.jinja2"):
                src = EVAL_PROMPTS / m / role / fname
                tgt = HARNESS_ROOT / "prompts" / role / m / fname
                if args.check:
                    same = tgt.is_file() and tgt.read_bytes() == src.read_bytes()
                    print(f"{'OK ' if same else 'DIFF'} {role}/{m}/{fname}")
                    ok &= same
                else:
                    tgt.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, tgt)
    if not args.check:
        print("sync complete")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
