# SFT 静态盘点与离线输入适配

完整评分支持通过 input_file 自动识别完整 R18 session、原始 teacher_calls session 或逐轮 SFT JSONL；旧 rows_file 配置继续有效。输入先校验或还原，再交给同一原生评分器。

当前完整会谈入口及输入、C5 输出、恢复与预算边界见 [评分说明](../docs/sft-scoring.md)。下文静态盘点和部分条目 smoke 的限制仅适用于相应入口。

`sft_postprocess` 组件（synthesis / replay）只产出受限审计记录，不评分、不筛选训练集。新增的在线 smoke 使用独立 CLI，见文末。R18 原生算法位于 `trainer/rl-relax`，数据规整位于本包，`.adaptor/sft_postprocess/entry.py` 只做协议分发。

```bash
python -m data_pipeline.sft_postprocess --config config.json --output exp/runs/<run-id>/inventory
```

配置示例（路径由使用者明确提供，不自动搜索其他用户目录）：

```json
{
  "dataset_id": "new_sft",
  "input": "/absolute/source/sft_candidates_100_full_history.jsonl",
  "source_root": "/absolute/source",
  "native_root": "/absolute/workspace/trainer/rl-relax",
  "native_python": "/absolute/native-env/bin/python",
  "timeout_s": 240
}
```

输出目录必须新建且位于源数据树之外。没有 native_root/native_python 时只做结构盘点，可评分项保持未验证。原生探针用独立 `python -I` 进程，只加入所选原生仓与本包适配路径，并通过 audit hook 拒绝 socket 和子进程；不会构造服务客户端或调用 score 函数。运行 manifest 记录源数据及引用文件 SHA256、原生源码/量表 SHA256 和 Git revision，探针期间变更拒绝交付。

## 输入与产物

- 一行 SFT 对应一个 `learn=true` 的末轮 assistant；历史 assistant 必须 `learn=false`。历史 think 从公开上下文隔离，当前 think 只保留在 restricted 审计记录。
- `restricted/targets.jsonl`：公开历史、目标发言、原始目标标签、pre-session state、原生格式/技能检查、逐维度可评分状态。
- `restricted/sessions.jsonl`：按会谈去重，从 raw.visible_history 重建完整实际轨迹，保留截断/空事件/来源结束状态；不把 raw.summary、review、patient_after_session 当作输入。
- `manifest.json`、`summary.json`：盘点与身份；`native-request.json`、`native-response.json`、异常详情均在 restricted。所有数据产物放在 Git 忽略的 exp/runs 下。
- 缺失状态、raw 或标签不会虚构成 0 分。缺失完整技能候选状态时仍可准备发言/风险输入，但不能冒充技巧选择/执行的同口径评分。

## 本阶段复用与新增

复用原生 `schema.action.parse`、`SessionSkillValidator`、`readability.prepare_request`、`skill_consistency.prepare_request`、`r18.selected`、`r16_v6.numeric_request`。评分公式、量表、标签闭集没有在数据模块重写。

新增检查：严格 JSON、重复 sample_id、mask/角色顺序/会谈序号、路径越界、state 身份/历史长度、teacher 请求前缀与输出对齐、发言哈希、提示词与状态技能集合一致性、空终止事件、结束字段矛盾、完整会谈与目标轮去重、来源变更检测。

尚需适配：来源结束事件到 R18 的映射；独立情绪/风险参考；旧 S4 raw 和缺失状态；C6 历史来源/覆盖审核；全轮标签/TurnLog 重建；实际 tokenizer、wire schema、批次预算与计费 usage。历史长度检查只是结构证据，不证明历史语义没有未来信息。

在线评分使用独立入口、失败状态、配额和可核对请求清单。replay 没有评分执行开关；在线 smoke 禁止自动恢复或重发未知结果的请求。

## 费用与抽样

`baseline.prepare_baseline` 流式盘点旧 train 并固定 CBT 分层抽样；`estimate.estimate` 根据已准备输出生成确定性 pilot 清单和假设单价表。目标轮按 case×早中晚选样；会谈按 case 选一场。选择先于质量筛选，缺失项留在分母。token 是字符/UTF-8 长度启发式，输出使用预算假设，并非 API usage 或保证上界。

本轮证据见 [实验记录](../exp/2026-10-23_sft-quality-audit/readme.md)。

## 配置 reward / rubrics 版本

完整模板见 [config.example.json](config.example.json)。在原有 JSON 配置中加入以下字段；省略 `scoring` 会选择当前固定默认 profile，不再读取调用进程的 HARNESS 环境来猜测版本：

```json
{
  "training_version": "r18-c5-sft-candidate-v02",
  "scoring": {
    "profile": "r18-v3-rubrics-v6.1.2",
    "stages": ["C4", "C5"],
    "expected_reward_version": "r18-v3-length-review",
    "expected_rubric_version": "rubrics-v6.1.2"
  }
}
```

这是需要合并进原有配置的片段；`input`、`source_root`、`native_root`、`native_python` 仍需提供。

- `profile` 选择已注册且验证兼容的原生组合。目前只正式注册上述 R18 组合。
- `stages` 可选 `C4`、`C5` 或两者；本阶段不支持仅靠配置开启 C6 完整评估。
- 两个 `expected_*` 是版本断言，不是把旧实现重新命名。未知 profile、未知阶段、版本不一致或任意环境/import-path 覆盖都会拒绝。
- `training_version` 是数据对应的模型/训练版本标签，只用于溯源；同一评分口径可以比较不同训练版本，改该标签不会改变 reward。未填写时记录 null，不推断数据来自哪个模型。
- manifest 保存 `scoring_request`、解析后的 `scoring_identity`（reward/rubrics 版本、阶段、输入输出契约、环境、能力及配置哈希）和原生源码/量表内容哈希。费用对照拒绝混合不同评分配置或不同原生源码。

主仓可用 `python -m data_pipeline.sft_postprocess.scoring.offline_profiles` 查看注册表。扩展说明见 [评分 profile 接口](../docs/sft-scoring-profiles.md)。配置 profile 不会隐式切换训练 recipe 或启用在线 judge。

## 显式在线 smoke

```bash
python -m data_pipeline.sft_postprocess.online prepare --config online.json --output exp/runs/<run-id>/smoke
python -m data_pipeline.sft_postprocess.online execute --plan exp/runs/<run-id>/smoke --env-file /absolute/shared.env
```

完整配置模板见 [online.example.json](online.example.json)。先用当前原生源码重新生成 inventory，再选择准确的 sample/session ID。`prepare` 在禁止网络的独立进程中复用 inventory 的 profile，构建全部原生请求、核对预算并冻结计划；`execute` 才读取凭据、打开千帆客户端。依赖见本包 `requirements-scoring.txt`。

- 当前支持目标轮 readability、skill_consistency 和 C4/C5 的显式 1–6 条 session rubrics；条件风险条目、会谈完成条目拒绝执行。无完整 episode reward、无筛选阈值。
- 使用 R18 的 `v6_cloud.client/settings` 与显式接入点 ID，串行、温度 0、关闭 thinking、SDK/语义/传输重试均为 0。兼容层发送 `json_object`，将原生 schema 附入 system prompt，并保留本地 JSON Schema 和原生证据/ID/分值校验。原训练 transport 不变。
- 硬限制：最多 16 请求、总保守预留最多 500,000 token、每请求超时最多 120 秒、独立 run quota 12 RPM / 500,000 TPM。此次实际配置更小：8 请求、200,000 token、60 秒。独立配额不代表已协调账号其他训练任务的额度。
- 完整计划、源 inventory 文件、profile、原生源码/量表哈希必须一致。执行前写独占 request，发送前 fsync intent；收到后先保存 receipt/usage，再做评分校验。中途失败、校验不通过或 usage 缺失即停止，其余标为 `not_sent`。错误不转换为 0。
- 同一计划目录不能重复执行；超时/进程退出后先核对 intent 和 receipt。新建目录不是自动重试机制，重发必须人工核对未知计费状态。
- `restricted/execution/` 保存原始请求响应、逐项结果和 usage；目录权限 0700。`results.json` 的 `billing_cost` 保持 null，API token 统计不能冒充账号账单；缓存命中可能有独立单价。

实际 8 请求验证与费用敏感性见 [在线 smoke 报告](../exp/2026-10-23_sft-online-smoke/readme.md)。本入口仅用于小规模验收，扩大实验需另行审核。

## 完整 C4/C5 单会谈评分

新建 partial/full 评分计划从 R18 profile 冻结 `quota: {rpm: 4341, tpm: 32391000}`，对应 R18 恢复脚本的较大作业限流配置。它是本评分进程的本地限流，不代表账号剩余额度；不会自动增加并发、样本数、最大请求数或总 token 预算。历史计划及历史回执不改写；无 quota 的旧计划仍按 12 RPM / 500,000 TPM 解释。此次调整未重新运行评分。

`python -m data_pipeline.sft_postprocess.full prepare --config full-config.json --output <new-run-dir>`
先禁网拼接并检查；随后显式执行
`python -m data_pipeline.sft_postprocess.full execute --plan <run-dir> --env-file <credential-file>`。
完整评分与既有 partial smoke 分开，仍由同一 native profile 注册实现；不支持 L/C6。

配置字段为 `native_root`、`native_python`、`scoring`、`rows_file`、`session_key`、
`state_file`、`max_turns`、`limits`、`expected_model`。
`rows_file` 是受限 JSON 对象，键为明确选择的会谈、值为该会谈全部原始 SFT 行数组；
`session_key` 选择其中一个键。`state_file` 是对应 pre-session state。
`max_turns` 是显式评测预算，不能冒充未知源运行预算；
`limits` 必须显式含 `max_requests`（至多 64）、`max_reserved_tokens`（至多 3,000,000）、
`timeout_s`（至多 120）。这些是绝对上限，不是默认执行数量。

源拼接器要求咨询师开场、完整逐轮目标、精确历史后缀、候选匹配和末轮结束证据。
缺原始标签拒绝评分，已知不合格输出交给原生门控。运行目录一次性，失败后不自动重发。
报告和受限原文分离；实际费用只按回执 usage 与账号单价计算。
详见 [完整评分验收报告](../exp/2026-10-23_sft-full-r18/readme.md)。

### 全轮次导出与真实结束事件

完整配置可增加 `raw_file`（对应会谈原始记录）和 `source_turn_budget`（manifest 确认的生成上限）。从已有 all-turns JSONL 按 case/session 提取全部原始行到 `rows_file`；100 条抽选导出不能替代完整目标。

state 支持原始 case ID 或 therapy 前缀，modality/session 必须一致。逐轮核对 teacher 请求、正文和完整 visible_history；依据一致的 ended_by/stop_reason 映射 counselor_end、visitor_end→patient_farewell、turn_budget→turn_cap、context_budget。达到上限必须核对源生成预算，末轮之后的患者回复完整保留。is_final_turn 表示发出了结束标记，不再等同于最后观察轮。source_events 只属于内部评分适配包，不新增源数据字段。

默认 execute 仍不自动重试。对所有请求均有完整回执和 usage 的停止运行，可以在原配置增加 `recovery_run` 指向原目录，prepare 到新目录。禁止更换输入、模型、reward/rubric、总预算或原生 judge；只复用通过原生重放的答案。每请求最多两次校验反馈纠错，原始调用和纠错均计入同一请求/token预算。超时、未知结果、缺 usage 或截断响应仍停止。

仅在明确获准后，`reviewed_extra_correction: true` 可为已耗尽两次纠错的那个请求额外增加一次；保留累计计数，其他请求上限不变，不能继续链式追加。反馈在原生包装器截断错误之前提取字段级 JSON Schema 错误，所有响应仍须通过原生语义校验。运行及失败回执不可覆盖。

预算耗尽且最后请求未发送时，只有明确批准后才能使用 `reviewed_budget_extension: true` 继续同一会谈；扩展硬上限为80请求/5,000,000预留token，超时不变。该入口重新核对全部已知回执、原生评分实现和答案有效性，继承累计调用、usage及纠错次数，不增加纠错机会，不允许再次扩展预算。默认上限仍为64/3,000,000。

## PMT/PDT 单轮偏好试跑

独立 CLI `python -m data_pipeline.sft_postprocess.preference` 提供 prepare / plan / replay / execute，默认离线；不会改变现有静态盘点 adapter 的语义。完整配置、复用范围、历史 think 策略及验收边界见 [试跑说明](../exp/2026-10-26_pmt-pdt-dpo-pilot/readme.md)。

### 固定候选重评（v0.2）

`preference_rejudge` 是后续评分入口，复用 v0.1 的原生客户端、量表条目、分制和候选解析；不会调用生成器、连接 s299 或启动服务。v0.1 生成试跑保留作历史来源，其“均值稍高即选中”结果不应直接当作 v0.2 训练批准。

```bash
python -m data_pipeline.sft_postprocess.preference_rejudge prepare \
  --source-run exp/runs/<completed-smoke> --output exp/runs/<rejudge>/plan

# OPENROUTER_API_KEY 由调用环境提供，不写入配置或命令行。
python -m data_pipeline.sft_postprocess.preference_rejudge execute \
  --plan exp/runs/<rejudge>/plan --output exp/runs/<rejudge>/execution \
  --native-python /absolute/native-env/bin/python --allow-model-calls
```

- prepare 禁止网络，核验已收候选回执、冻结输入与原始结果哈希、验证集隔离；不补全缺失候选。当前入口读取本项目 smoke 归档结构，不是任意 JSONL 导入器。
- 明确 PMT 为后现代主义疗法、PDT 为心理动力学疗法。以原文抽取任务、历史会谈摘要、上轮作业，排除来访者背景画像、状态分析、think 和技能列表。原 system 和生成请求保持不变。摘要是二级记录，任务不等于来访者已同意。
- 适用性只返回布尔值和可核验原文引用，没有自由编写的回应理由；后续评分只接收适用项掩码。仍须警惕“引用真实，但适用性判断不正确”，引用校验不是语义正确性证明。
- 每个有效上下文最多 5 次 Gemini 请求：适用性、两条独立评分、两次匿名换序比较。比较不含模型身份、旧分数或本次逐项分数。
- 最终选择要求逐项均值更高、两种顺序均认定同一个胜者且优势明确、无严重违规、证据校验通过。弱优势、顺序分歧或评分与比较分歧标为 uncertain；均分相同为 tie；协议/引用/证据错误单列 invalid，不能混作“真实平局”。
- 已知回执可精确回放；未知发送状态拒绝自动重发。独立评分/比较的语义校验失败不阻止同一预算内其他独立检查，但整体结果仍 invalid，不放宽门槛。传输失败或超时停止执行。

本次真实重评及仍未通过的证据边界见 [v0.2 重评报告](../exp/2026-10-26_pmt-pdt-dpo-rejudge/readme.md)。

### 冻结稿 v0.3 与只读回执诊断

当前新计划使用冻结稿 v0.3；上节 v0.2 为历史运行说明。提示正文、schema、量表与请求结构受 `pmt_pdt_judge_v03.lock.json` 约束，无自动重锁命令，不因回放通过率或胜负改稿。v0.3 增加当前轮条件项锚点、显式适用性冲突和当前需要的比较依据；引用定位成功不等于语义认可。

已有 v0.2 回执用独立离线入口诊断：

```bash
python -m data_pipeline.sft_postprocess.preference_replay --source-run exp/runs/pmt-pdt-dpo-rejudge-20261026 --output exp/runs/<new-offline-diagnostics>
```

入口禁止网络和子进程，输出不得覆盖原运行或已有目录。格式可恢复、引用错误、语义复核分别输出；不重算评分或 chosen/rejected。旧回执诊断不构成新稿的在线效果验证。详见 [冻结与离线验收报告](../exp/2026-10-26_pmt-pdt-offline-review-v03/readme.md)。

### 五流派离线配置与 A/B 准入

`python -m data_pipeline.sft_postprocess.preference_suite` 仅提供 `prepare` 和 `replay`。五派各10条配置位于 `data_pipeline/recipes/five_school_dpo_smoke10.json`，评分配置位于 `five_school_scoring_v1.json`。PMT/PDT 的 v0.3 prompt/schema 不变，BT/CBT/HET 使用独立冻结 v1。A/B 分档及最小引用调整单独版本化，原 strict-v03 仍可精确回放。旧在线入口拒绝五流派计划，避免误用旧评分协议。

本轮没有模型调用。50条输入及旧回执 A2/B0 结果见 [五流派离线验收](../exp/2026-10-26_five-school-dpo-offline/readme.md)。

### 五流派真实试跑与精确回放

`preference_suite_live` 复用生成请求、PsychAgent 独立客户端和冻结 `review_entry`，仅接受每派 10 条、完整 34-case 隔离的计划。执行前必须在当前实现下准备新计划，并核对与已验收种子和 token 输入一致；不改历史计划或 prompt 锁。每上下文最多 7 请求，最大并发 4；收到的响应按请求哈希复用，未知尝试阻止重发。输出按 A/B 分开，均未批准训练。

```bash
python -m data_pipeline.sft_postprocess.preference_suite_live \
  --pilot /absolute/path/pilot50 --output /absolute/path/execution \
  --runtime /absolute/path/runtime.local.json --allow-model-calls

# 不提供 runtime 和显式开关时仅允许从同一输出目录精确回放，缺回执立即失败。
python -m data_pipeline.sft_postprocess.preference_suite_live \
  --pilot /absolute/path/pilot50 --output /absolute/path/execution
```

外部 key 只通过运行进程环境提供；配置中只存环境变量名。传输失败或未知回执需要先核对，不自动补发。运行费用先汇总 `usage.cost`，再与 OpenRouter generation 账单核对；不把本地 GPU 成本计为零。

### 按流派固定模型偏好的 DPO 数据

`preference_fixed` 复用现有抽样、模板/token 校验、双模型生成和回执模块。
PMT/HET/CBT 指定 GPT5.5 chosen，BT/PDT 指定 s299 chosen，另一模型为 rejected；
标签记录为 `user-school-model-preference/v1`，不冒充 judge 评分。
每个候选格式无效允许原提示重生成一次，两次回执独立保留；再次无效则从预先冻结的
备用上下文补足每派 200 对。网络超时或未知发送状态仍阻止重发。保留完整当前
think/action 和回答，移除历史 think；不启动训练。CLI 在线执行要求显式
`--runtime` 和 `--allow-model-calls`，不提供时只做精确回放。
