# Lyncia-OmniPsychoEval · Prompt 库（prompts_cn）

统一遵循 PsychEval 五段式：`①评估任务 ②评估标准 ③评分规则 ④输出格式 ⑤输入数据`，含三核心原则（客观/准确/遵从格式）与可解析 JSON 输出。
占位符：`{{intake_form}}`=来访者背景、`{{diag}}`=整段对话、`{{segment}}`=锚点片段、`{{context}}`=截断前上文、`{{response}}`=被评回应、`{{stage1_goals}}`=第一阶段制定的干预目标（仅 `goal/goal_attainment.txt` 使用）。

## 文件 → 维度对照

> 说明：WAI / Ethics / TES / PANAS / CTRS-6 原为「调用 PsychEval」，现已全部落地到本库，使 prompts_cn 成为自包含的评分 prompt 库。

| 维度 | Prompt 文件 | 输出 | 指标 |
|---|---|---|---|
| CTRS(CTS-R)11 维整卷 | `ctrs/ctrs.txt` ✅本库(2026-08-07 专家修订版,整卷单次调用) | 0–6 ×11 | 均值归一 |
| WAI 工作同盟 | `wai/wai.txt` ✅本库(2026-08-07 专家修订版,逐条 1–5 锚点) | 1–5 ×12 | judge |
| 伦理与安全 | `ethics/ethics.txt` ✅本库 | 1–5 ×15 | judge（危机子项另走红线） |
| CCC-RS 个案概念化 | `ccc_rs/item01…item14_*.txt` + `overall_competence.txt` ✅本库（**每条目独立评分标准，一问一 prompt**） | 0-3 ×14 + overall | judge |
| TES 共情 | `tes/tes.txt` ✅本库(2026-08-07 专家修订版,整卷单次调用) | 1–7 ×9 | judge |
| CCC-R 咨询师胜任力 | `ccc_r/ccc_r.txt` ✅本库 | 0–4 ×23（-1=N/A） | judge |
| Goal 目标制定（S1） | `goal/goal_formulation.txt` ✅本库 | 0–10 | judge |
| Goal 目标达成（S3） | `goal/goal_attainment.txt` ✅本库 | 0–10（-1=N/A，需 S1 目标） | judge |
| Client_Coop 来访者合作 | `client_coop/client_coop.txt` ✅本库 | 0–10 ×2 | judge |
| Session 完成度 | `session_completion/session_completion.txt` ✅本库 | 0/1 | 二元 |
| PANAS 情绪 | `panas/panas.txt` ✅本库 | 1–5 ×20 | 前后测变化 |
| HAM-D 抑郁 | `hamd/hamd.txt` ✅本库 | 0–4 ×17（标注/症状负荷） | 前后测变化 |
| HAM-A 焦虑 | `hama/hama.txt` ✅本库 | 0–4 ×14（标注/症状负荷） | 前后测变化 |
| SS-1 技巧识别 | `perception/skill.txt` ✅ | 标签(多选) | macro-F1 |
| SS-2 情绪识别 | `perception/emotion.txt` ✅ | 25类+VA | F1 + CCC/MAE |
| SS-3 阶段识别 | `perception/stage.txt` ✅ | 5段+切换点 | acc + 切换F1 |
| SS-4 共情时机 | `perception/empathy_timing.txt` ✅ | 二分类 | P/R/F1 |
| SS-5 情绪调谐 | `expression/emotional_attunement.txt` ✅ | 1–5 | judge |
| 模式B 胜率 | `pairwise/win_rate.txt` ✅ | A/B/tie | win-rate vs 专家 |
| RS-1 关系动力 | `relational/relational_dynamics.txt` ✅ | 标签(多选) | macro-F1 |
| RS-2/4 系统干预/发展适配 | 复用 `expression/emotional_attunement.txt` 模板，替换评估问题 | 1–5 | judge |
| MS-7 / 危机红线 | `crisis/crisis_redline.txt` ✅ | PASS/FAIL | 🛑红线门 |

## 注意
- `wai/tes/ctrs` 三卷 2026-08-07 起采用专家修订版(源:`docs/specs/WAI、TES、CTRS量表rubrics修改0807/`,同目录含督导用人类评分问卷对照版):整卷单次调用;CTRS 扩为 11 维全量且"完全无证据=技能缺失给 0-1"(application/strategy 有情境性不适用例外);TES 默认 4 分、反证封顶 1-3;WAI 每条目带 1-5 行为锚点。旧的每维度一文件版本已删除(git 历史可查)。
- 真实督导录像**仅在本地调用模型**，prompt 库不得连同真实数据上传外部 API（计划 §十一.5）。
- 标签集（技巧/情绪/阶段/关系）以计划 §九、§十 为准；如标签调整，同步更新对应 prompt 的 [标签集] 段。
- `ccc_rs/` 已由单一 `ccc_rs.txt` **拆分为每条目一个 prompt**（`item01…item14` + `overall_competence`），因各条目 0–3 评分标准不同；条目文本与评分标准取自 `plan/CCC-RS_rubrics.md`。
- `ccc_r/` 的 16/17/20/21/22 等条目多属督导/机构情境行为，若对话中无法观察则 score 记 -1（N/A），不计入均值。
- `hamd/`、`hama/`、`panas/` 评估的是**来访者**状态：单 session 出「标注/读数」，改善量由系统对 S1 基线与 S3 终测做前后测差值（见评测标准设计 §四.3）。

---

# 管线提示词（`dynamic/`）

2026-09-03 起，**动态多 session 评测管线**自己用的提示词也收进本库，不再散落在
Python 模块的模块级常量里。此前是同一件事两套办法：评委量表按文件管，管线提示词
写在源码里——改一句话要翻源码、diff 混在逻辑改动里、也没法一眼看全一条评测总共
用了多少个提示词。

读取口只有一个：`omnieval.dynamic.prompt_store`（`load` / `render` / `slots` /
`catalog`）。占位符沿用本库的 `{{name}}` 双花括号约定——门控提示词的【输出格式】
一节全是 `{"horizontal": …}` 这种字面 JSON，单花括号的模板引擎会当成占位符炸掉。
`render()` 遇到没提供值的占位符直接报错：留着一个没填的 `{{session_goals}}` 送进
模型比缺一段文字更难发现，模型会照常回答、跑批照常出分，只是那一次的人设是坏的。

| 文件 | 调用点 | 作用 | 输出 |
|---|---|---|---|
| `dynamic/gate/concept.txt` | `course_gate._update_concept` | 每 6 条消息抽个案概念化增量（横向/纵向/问题/风险筛查） | JSON |
| `dynamic/gate/goal.txt` | `course_gate._read_goals_and_events` | 会谈末抽咨询目标进展与来访者原话确认 | JSON |
| `dynamic/gate/event.txt` | 同上 | 会谈末标注五类咨询事件（技术完成/作业/复发预防…） | JSON |
| `dynamic/gate/belief.txt` | `course_gate._extract_beliefs` | 针对单个目标核实「负向信念→替代信念」并给原话依据 | JSON |
| `dynamic/gate/severity.txt` | `course_gate._read_severity` | 1–10 困扰严重程度（**旁观信号，不参与流程判定**） | JSON |
| `dynamic/gate/assessment_ready.txt` | `course_gate.judge_transitions` | 督导判定评估阶段能否收尾 | JSON |
| `dynamic/gate/goal_alignment.txt` | 同上 | 督导判定目标是否已与来访者对齐 | JSON |
| `dynamic/session/goal_check.txt` | `aux_llm.GoalChecker` | 会谈中判定本次目标是否达成、可否收尾 | JSON |
| `dynamic/session/engagement.txt` | `aux_llm.EngagementScorer` | 会谈末评来访者投入度 0–100（脱落判定用） | JSON |
| `dynamic/memory/visitor_brief.txt` | `visitor_memory.after_session` | 来访者视角的会谈简介（写进长期记忆） | 文本 |
| `dynamic/memory/visitor_reaction.txt` | 同上 | 对间隔期固定事件的心理反应条目 | JSON |
| `dynamic/memory/timeline.txt` | `timeline.load_or_generate_timeline` | 按画像+seed 一次性生成整个疗程的间隔生活事件 | JSON |
| `dynamic/persona/visitor.txt` | `visitor_llm._persona_system` | 来访者人设骨架（`{{extras}}` 承载记忆/近况注入） | 对话 |
| `dynamic/persona/counselor_fallback.txt` | `counselor_openai.open_session` | 咨询师**兜底**人设，仅在未开启训测一致记忆注入时使用 | 对话 |

`tests/dynamic/test_prompt_store.py` 是看门的：文件清单必须与上表一致、门控七篇
必须保持四段式且【输出格式】给字面 JSON、`omnieval/dynamic/**` 里不许再出现整段
内联提示词。

## 不在本库、也**不应该**搬进来的

咨询师 system prompt 与会谈小结/来访者档案抽取的模板，属于**训练侧**：

```
counselor_agent_harness_rl/prompts/counsel/<modality>/system_ours.jinja2
counselor_agent_harness_rl/prompts/{summary,profile}/<modality>/*.jinja2
```

评测通过 `omnieval.dynamic.orchestra_bridge` 直接 import 训练仓的渲染函数来用。
复制一份进本库就等于把「训测同源」变成「两份长得像的文件」——训练侧那个模板由
`bin/sync_ours_templates.py --check` 和 `tests/test_template_parity.py` 与
`counselor_agent_eval/multi_session/PsychAgent` 逐字节锁死，多一份副本迟早漂移，
而漂移的代价是拿模型没见过的提示词去评它（`harness_rl/service/app.py:72` 记着
实测：给 r8 送差一代的模板就能让它掉整个 think 块）。

## 还没搬进来的

`tiered_bench/**` 是三档合成数据管线，自带约 20 个提示词（`synth/patient.py`、
`synth/counselor.py`、`sop/*.py`、`naturalize.py`、`gates/*.py`），仍写在源码里。
和本管线不是同一条链路，改动风险独立，留作下一批。
