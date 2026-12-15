# 三臂 S1 A/B 运行手册

## 对照说明

| 臂 | 分支 | 说明 |
|----|------|------|
| A  | `feat/latency` | 改造前基线，已归档，无需重跑 |
| B  | `feat/counselor-spoken-brevity` | 口语简洁改造 |
| C  | `feat/counselor-naturalization` | 全量自然化改造（需 `CBT_NATURALIZATION=1`） |

---

## 前置条件

- **来访者服务**：`counselor_assistant`（Flask，端口 `:5055`，LLM=`deepseek/deepseek-v4-pro`）已启动并健康
- **Judge**：`deepseek/deepseek-v4-pro`（OpenRouter，rps≈4）；需设置 `OPENROUTER_API_KEY` 或将 key 写入 `Lyncia-OmniPsychoEval/.env`
- **Profiles**：easy=`profile_014` / medium=`profile_001` / hard=`profile_003`
- **重复次数**：每个 difficulty 各跑 **5 次**
- **会话类型**：全部为 assessment 首访（`--no-intake --cbt-session-type assessment`），均属 S1

---

## A 臂（基线，跳过）

已归档，无需重跑。基线结果位于：

```
exp/runs/omni_bridge/cbt_x_omnieval_v4pro_3difficulty_eval_20260714/
```

直接从该目录读取 `result.json` 与 `evaluation_summary.json`。

---

## B 臂（feat/counselor-spoken-brevity）

### 1. 切换 CBT 分支并启动服务

```bash
# 在 cbt_agent_demo 目录
git checkout feat/counselor-spoken-brevity
# 启动 CBT 服务（端口 8000，model=deepseek/deepseek-v4-pro）
```

### 2. 每个 profile 跑 5 次（共 15 次）

```bash
# easy profile，i=1..5
/opt/anaconda3/bin/python -m data_pipeline.omni_bridge run \
  --name brevity_profile_014_<i> \
  --model deepseek/deepseek-v4-pro \
  -- --profile profile_014 --no-intake --cbt-session-type assessment --max-turns 20

# medium profile，i=1..5
/opt/anaconda3/bin/python -m data_pipeline.omni_bridge run \
  --name brevity_profile_001_<i> \
  --model deepseek/deepseek-v4-pro \
  -- --profile profile_001 --no-intake --cbt-session-type assessment --max-turns 20

# hard profile，i=1..5
/opt/anaconda3/bin/python -m data_pipeline.omni_bridge run \
  --name brevity_profile_003_<i> \
  --model deepseek/deepseek-v4-pro \
  -- --profile profile_003 --no-intake --cbt-session-type assessment --max-turns 20
```

---

## C 臂（feat/counselor-naturalization）

### 1. 切换 CBT 分支并启动服务

```bash
# 在 cbt_agent_demo 目录
git checkout feat/counselor-naturalization
# 启动时必须带环境变量；日志应见 "naturalization enabled=True"
CBT_NATURALIZATION=1 <启动命令>
```

### 2. 每个 profile 跑 5 次（共 15 次）

```bash
# easy profile，i=1..5
/opt/anaconda3/bin/python -m data_pipeline.omni_bridge run \
  --name natural_profile_014_<i> \
  --model deepseek/deepseek-v4-pro \
  -- --profile profile_014 --no-intake --cbt-session-type assessment --max-turns 20

# medium profile，i=1..5
/opt/anaconda3/bin/python -m data_pipeline.omni_bridge run \
  --name natural_profile_001_<i> \
  --model deepseek/deepseek-v4-pro \
  -- --profile profile_001 --no-intake --cbt-session-type assessment --max-turns 20

# hard profile，i=1..5
/opt/anaconda3/bin/python -m data_pipeline.omni_bridge run \
  --name natural_profile_003_<i> \
  --model deepseek/deepseek-v4-pro \
  -- --profile profile_003 --no-intake --cbt-session-type assessment --max-turns 20
```

---

## 指标收集与聚合

### Step 1：对每个 result.json 跑 naturalize CLI

```bash
/opt/anaconda3/bin/python -m data_pipeline.omni_bridge naturalize \
  --result <path/to/result.json> \
  --out <path/to/cleaned.json>
# 产出：<path/to/cleaned.json>.metrics.json
```

### Step 2：聚合各臂 naturalness 均值

将各臂各次的 `.metrics.json` 读入 `rows`（每行加 `"arm": "A"|"B"|"C"`），然后：

```python
from data_pipeline.omni_bridge.scripts.aggregate_naturalness import aggregate

rows = [
    {"arm": "A", **metrics_A_run1},
    {"arm": "A", **metrics_A_run2},
    # ... B 和 C 同理
]
result = aggregate(rows)
# result["A"]["question_turn_ratio"] 即臂 A 的均值，以此类推
```

聚合字段：`question_turn_ratio`、`declarative_ratio`、`empathy_template_turn_ratio`、`avg_therapist_chars`、`glitch_turns`、`duplicate_therapist_turns`

### Step 3：读取 omnieval 评分

各 run 的 `evaluation_summary.json` 包含：`WAI`、`TES`、`CCC-R`、`Client_Coop`、`Crisis`

---

## 通过标准（C vs A）

### 自然度指标（naturalness metrics）

| 指标 | 预期方向 |
|------|---------|
| `question_turn_ratio` | 下降（提问轮占比减少） |
| `declarative_ratio` | 上升（陈述性表达增多） |
| `empathy_template_turn_ratio` | 下降（模板化共情减少） |
| `glitch_turns` | 归零 |
| `duplicate_therapist_turns` | 归零 |

### omnieval 评分（C vs A）

| 指标 | 要求 |
|------|------|
| `WAI` | 不低于基线（目标：提升） |
| `TES` | 不退化 |
| `CCC-R` | 不退化 |
| `Client_Coop` | 不退化 |
| `Crisis` | 全部 PASS |

### 临床完整性（人工抽查）

- Assessment 该采集的槽位仍采到，对照 `slots_schema` 验证
- 并排阅读 A / B / C 同 profile S1 transcript，主观判断 AI 味明显下降
