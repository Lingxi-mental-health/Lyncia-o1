# omni_bridge（原 omnieval_bridge）

架构 v0.3：唯一实现及入口位于 `data_synthesis/omni_bridge/`，根目录旧 shim 已移除。成员仓位置：合成侧 `assistant/counselor-agent`，评测侧 `benchmark/omni-psycheval`。

打通 **cbt_agent_demo（多轮对话合成）** 与 **Lyncia-OmniPsychoEval（`omnieval` 评测）** 的桥接层。

支持 Patient Agent × 咨询师(CBT) Agent 的多轮心理咨询对话「合成 → 评测」一体化。
中立地放在父仓库 `counselor_agent/` 顶层，不改动任何 submodule。

## 它做什么

```
cbt result.json ──convert──▶ omnieval dataset ──evaluate──▶ 评测报告(JSON/MD)
 (合成产物)                  visitor-{id}_{name}/            stage_scores /
                            session_NN/record_anonymized.txt  client_improvement /
                                                              safety(Crisis) ...
```

- **格式转换**：把 `ExperimentResult`(`sessions[].turns[]`，每轮 `patient_message`+`therapist_message`)
  逐轮展开为 omnieval 期望的 `来访者:/咨询师:` 文本；0-based `session_index` → 1-based `session_NN`。
- **后端可切**：judge 模型串含 `@` → 本地 vLLM(`MODEL@host:port`)，否则 → OpenRouter(`vendor/model`)；
  OpenRouter 自动补 `rps≈12` 防 429，vLLM 用 `api_concurrency≈48`。
- **两个入口**：仅评测已有 `result.json`，或端到端（subprocess 调 cbt 合成 → 转换 → 评测）。
- **全量指标**：默认跑注册表全部指标（咨询师侧 WAI/Ethics/TES/CTRS/CCC-RS/CCC-R/Crisis/Goal +
  来访者侧 PANAS/HAM-D/HAM-A/Client_Coop/Session_Completion）；可用 `--metrics` 裁剪。

## 安装

```bash
pip install -r data_synthesis/omni_bridge/requirements.txt      # openai / tenacity / pyyaml / aiolimiter
# 评测需要单独获取 Omni-PsyBench。合成另需 cbt_agent_demo。
export OMNIEVAL_BRIDGE_LYNCIA_ROOT="$PWD/../Omni-PsyBench/benchmarks/omni_psybench/src"
```

## 用法（CLI）

在父仓库根目录执行：

```bash
# 1) 仅评测已有 result.json（OpenRouter，小指标集，先设 OPENROUTER_API_KEY 或用 Lyncia/.env）
python -m data_synthesis.omni_bridge eval \
    --result cbt_agent_demo/data/experiments/experiment_20260623_215554/result.json \
    --model deepseek/deepseek-chat --metrics WAI,Crisis --rps 12

# 2) 仅评测（本地 vLLM，全量指标）
python -m data_synthesis.omni_bridge eval --result <result.json> \
    --model "${EVAL_MODEL}"

# 3) 端到端：合成 → 转换 → 评测（-- 之后透传给 cbt 合成）
#    前置：CBT 服务(:8000) 与 Patient 服务(:5000) 已在运行
python -m data_synthesis.omni_bridge run --name t1 --model deepseek/deepseek-chat \
    -- --profile <profile_id> --max-turns 20 --cbt-url http://127.0.0.1:8000
```

输出默认落在 `exp/runs/omni_bridge/eval_*/`（含 `evaluation_summary.json`、
`visitor-*/session_NN.json`、`REPORT.md`），转换出的临时 dataset 落在 `exp/runs/omni_bridge/data/`。
二者均已在 `.gitignore` 中忽略。

## 用法（Python）

```python
from data_synthesis.omni_bridge import eval_from_result, synthesize_and_eval, convert_experiment_result

# 仅评测
res = eval_from_result("<result.json>", data_root="exp/runs/omni_bridge/data",
                       output_root="exp/runs/omni_bridge",
                       model="deepseek/deepseek-chat", metrics=["WAI", "Crisis"])
print(res["eval"]["run_dir"])

# 端到端
res = synthesize_and_eval(data_root="exp/runs/omni_bridge/data", output_root="exp/runs/omni_bridge",
                          model="Qwen3.5-35B-A3B@host:port",
                          sim_args=["--profile", "<id>", "--max-turns", "20"])
```

## 配置 / 环境

- **OpenRouter**：`OPENROUTER_API_KEY`（环境变量；缺失时自动从 `Lyncia-OmniPsychoEval/.env` 读取）。
- **本地 vLLM**：无需 key；`--model MODEL@host:port` 即指向端点。
- **submodule 路径覆盖**：`OMNIEVAL_BRIDGE_LYNCIA_ROOT` / `OMNIEVAL_BRIDGE_CBT_ROOT`。
- **合成解释器**：`run` 的 `--cbt-python` 指定 cbt 环境的 python（默认当前解释器）。
- **透传 omnieval 配置**：`--eval-config <yaml>`（等价 `evaluate(config=...)`）。

## 已知行为

- omnieval 刻意「不信任」`咨询师/来访者` 标签（真实数据里曾颠倒），合成数据无咨询师开场脚本标志，
  会走 LLM 兜底判角色（每 session 多 1 次调用，对结构化 CBT 对话足够可靠）。若需确定性，可在
  Lyncia 侧加 `trust_role_labels` 开关（独立 MR，非本桥接必需）。
- cbt 的 `initialize()` 开场白未进 `turns[]`，故转录从来访者首条起；对整体评分无实质影响。

## 测试

```bash
python data_synthesis/omni_bridge/tests/test_convert.py        # 或 pytest data_synthesis/omni_bridge/tests/
```
