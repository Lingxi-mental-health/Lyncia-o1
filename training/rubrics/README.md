# 训练 Rubrics 管理入口

这里是训练评分内容的唯一加载来源。题目和量表元数据使用 UTF-8 JSON，judge 提示词使用 UTF-8 TXT；`harness_rl/reward/` 保留加载、采样和计算逻辑及兼容导入接口。

本次从指定仓库 `0e2fc82` 的现有实现提取，保持题目、提示词、题号、顺序、版本默认值与评分结果不变。没有同时执行 r16 新 reward 方案。随后 main 合入了 r16_train：新增的 readability / skill-consistency judge 保留在 `harness_rl/reward/readability.py` 与 `harness_rl/reward/skill_consistency.py`，其提示词尚未迁入本目录；本次合并保留其原始评分行为。

## 修改入口

| 文件 | 内容 | 使用范围 |
|---|---|---|
| [v1/scales.json](v1/scales.json) | WAI、TES、Ethics、CTRS、CCC_RS、Goal，6 个量表 / 29 题 | `HARNESS_RUBRICS=v1`（默认） |
| [v2/universal.json](v2/universal.json) | 5 个通用量表，每个 15 题 | v2、v3 |
| [v2/schools.json](v2/schools.json) | bt/cbt/het/pdt/pmt 各 15 题 | v2、v3 |
| [v3/closure.json](v3/closure.json) | 收尾质量 15 题 | v3、v4；独立用于结束奖励，不计入 rubric 均值 |
| [v4/psycheval_items.json](v4/psycheval_items.json) | PsychEval 对齐的 13 个量表 / 196 题 | v4；**自动生成，见下文** |
| [v4/selection.json](v4/selection.json) | v4 标题、共享池、排除项、五流派映射 | v4 |
| [session_rules.json](session_rules.json) | yes/partial/no 分值、均值排除项、进行中/已结束判定说明 | 全版本 session / cross-session judge |
| [goal_coverage.json](goal_coverage.json) | 目标覆盖度的标题和动态问题模板 | 目标覆盖检查 |
| [cross_session.json](cross_session.json) | 作业回顾、记忆一致性、阶段适切性，共 9 题 | 跨会谈检查 |
| [prompts/session_system.txt](prompts/session_system.txt) | 督导规则、证据要求、JSON 输出要求 | session / cross-session |
| [prompts/session_user.txt](prompts/session_user.txt) | 量表、目标、对话的输入模板 | session / goal coverage |
| [prompts/cross_session_user.txt](prompts/cross_session_user.txt) | 外部上下文与检查问题模板 | cross-session |
| [prompts/skill_rank_system.txt](prompts/skill_rank_system.txt)、[user](prompts/skill_rank_user.txt) | 下一轮技能适切性排序规则 | skill rank |

`v1`–`v4` 是量表版本，不是训练的 C1/C2/C3；JSON 中的 S1/S2/S3 是疗程阶段，也不是训练阶段。

### v4 实际使用的量表

- 共享池：WAI、HTAIS、Dialogue_Planning、Custom_Ethics、Custom_Intervention、Custom_Perception。
- `HARNESS_RUBRIC_SAMPLE_K` 默认 3；按 group id 确定性抽样，组内使用相同量表；0 表示全选。
- 流派：cbt→CTRS、bt→MITI、het→TES、pdt→PSC、pmt→EFT_TFS；日志统一记为 `School`。
- RRO、Custom_Interaction 的原题保留在数据文件中，但保持原有排除状态。
- Closure 另外加入，保持原有结束奖励用途。

## 编辑和生效方式

1. 在上表对应的 JSON/TXT 修改内容。题目格式为 `["id", "问题原文"]`；同量表题号必须唯一，不能留空。
2. 提示词由 Python `str.format` 渲染。保留变量名；字面 JSON 大括号必须写成 `{{` / `}}`。目标模板用 `{goal}`，阶段问题用 `{stage}`。
3. 文件路径按代码位置解析，与 worker 的工作目录无关。部署时须将整个 `rubrics/` 随 `harness_rl/` 一并分发。
4. 内容在导入模块时读取，不提供训练中的热更新。修改内容应在启动新训练前完成，并重启评分/rollout worker；不要在同一实验的不同 worker 间混用版本。
5. 修改评分语义后，使用新实验记录明确变更。reward 权重、终止奖励公式仍在 `reward/verifier.py` 和启动配置中，本目录管理题目和判定内容。

### PsychEval 自动生成数据

从仓库根目录运行：

```bash
python bin/build_psycheval_rubrics.py --check  # 只检查是否与评测源一致
python bin/build_psycheval_rubrics.py          # 从评测源重新生成 JSON
```

源仍是相邻 `counselor_agent_eval/multi_session/PsychAgent/prompts/eval/`；仅生成/检查时需要该仓库，训练运行时只需要本目录。修改训练专用题目时应建立新版本并明确与评测源的关系，避免下一次生成覆盖手改内容。

### 回归检查

```bash
python -m pytest tests/test_rubric_assets.py tests/test_rubrics_v2.py \
  tests/test_rubrics_v4.py tests/test_closure_rubric.py \
  tests/test_rank_rubric_reward.py tests/test_termination_reward.py -q
```

迁移时已比较旧代码与新加载方式的 168 种版本/阶段/流派/组组合，以及 1,866 次离线 judge 输入和返回评分；序列化结果逐字节一致。测试使用固定假 judge，不调用模型或外部服务。

## 当前奖励详细说明


## 当前版本身份（核对于 2026-10-28，main b692b96）

本 main 同时包含 v1–v6 资产与 r16/R18 原生代码。2026-10-02 评审中“v6 仅存在 r17-rubrics-v6 分支”的说明已经过时。`HARNESS_RUBRICS` 仅选择 legacy v1–v4；r16 使用 `HARNESS_REWARD_MODE=r16_v5`，其 v5/v6 正向量表另由 `HARNESS_R16_RUBRICS` 选择，R18 用显式 `HARNESS_R18=1`。目录版本、reward mode、包版本和架构版本是不同身份，不互相推断。
