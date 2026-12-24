<div align="center">

<h1>
  🧠 Lyncia-o1
</h1>

<p><strong>Learning Multi-Session Counseling through Interactive Reinforcement Learning</strong></p>

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-0084FF?style=flat-square&logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img alt="OpenAI-Compatible" src="https://img.shields.io/badge/OpenAI-Compatible-412991?style=flat-square&logo=openai&logoColor=white" />
  <a href="https://huggingface.co/Lyncia/lyncia-o1"><img alt="Hugging Face model" src="https://img.shields.io/badge/Hugging%20Face-Lyncia--o1-FFD21E?style=flat-square&amp;logo=huggingface" /></a>
  <a href="https://arxiv.org/abs/2612.27068"><img alt="arXiv 2612.27068" src="https://img.shields.io/badge/arXiv-2612.27068-B31B1B?style=flat-square&amp;logo=arxiv" /></a>
</p>

<p>
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

</div>

---

> 本仓库自有代码采用 [CC BY-NC 4.0](LICENSE)，仅限非商业用途。模型仅供研究，非医疗器械，不能替代诊断、治疗或危机干预。如有紧迫危险，请立即联系当地紧急救援服务。详见[模型卡](https://huggingface.co/Lyncia/lyncia-o1#intended-use-and-safety)。

## 📖 简介

**Lyncia-o1** 是一个中文多轮次心理咨询模型：先做监督微调，再用 GSPO 强化学习在交互中优化，
本仓库包含数据合成与训练代码。

我们把心理咨询建模为一个序列决策任务：来访者会在多次会谈中持续回来，咨询师看到的是之前
会谈的摘要而不是完整转录，质量评估也落在整个疗程上，而不是单句回复。

| 模块 | 说明 |
|------|------|
| **数据合成** | 画像 → 模拟来访者 → 咨询师疗程 → SFT/DPO 记录，含打分与审计 |
| **模型训练** | 产出发布 checkpoint（R19 C6-S199）的训练代码：课程、奖励、DR Tulu、模拟来访者，基于 Relax 引擎的 GSPO 启动 |

不包含：论文源码、内部文档、实验日志、原始数据集和模型权重。权重单独发布在 Hugging Face。

### 核心特点

- **交互式强化学习，而非静态偏好数据。** 策略在十次会谈的完整疗程中与模拟来访者交互，并经过
  六阶段难度课程。

---

## 📂 目录结构

```text
Lyncia-o1/
├── data_synthesis/                  # 对话合成与监督数据构造
│   ├── omni_bridge/                 #   合成 → 转换 → 评测 的桥接层
│   ├── sft_postprocess/             #   SFT/DPO 组装、原生评分、审计
│   └── recipes/                     #   声明式合成与偏好数据配方
├── training/                        # R19 训练代码（发布 checkpoint：C6-S199）
│   ├── harness_rl/                  #   课程、奖励、DR Tulu、rollout、启动入口
│   ├── patient/                     #   模拟来访者（patient_agent_v2_pro）
│   ├── prompts/ recipes/            #   模板和正式配方 r19.json
│   ├── patches/relax/               #   Relax 引擎补丁与 R19 钩子
│   ├── third_party/Relax/           #   submodule：github.com/redai-studio/Relax
│   ├── scripts/                     #   setup_relax.sh、preflight、启动脚本
│   └── PROVENANCE.md                #   源码来源与发布时的改动说明
├── requirements.txt
├── LICENSE
└── .env.example
```

---

## 🚀 快速开始

### 环境要求

- **Python**：3.11+
- **系统**：Linux / macOS
- **GPU**：只有训练需要
- **服务**：OpenAI 兼容的模拟来访者端点、被测模型、判官模型

### 1. 克隆仓库

```bash
# 将 REPOSITORY_URL 设为本仓库的克隆地址。
git clone --recurse-submodules "$REPOSITORY_URL" Lyncia-o1
cd Lyncia-o1
```

训练引擎 Relax 以 git submodule 引入，`--recurse-submodules` 会一并拉取；只有训练需要它。

### 2. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

训练有独立的锁定环境，见 [`training/README.md`](training/README.md)。

### 3. 配置环境变量

```bash
cp .env.example .env
# 填入模型路径、服务端点与各家 key
```

仓库里所有主机、路径和密钥都是占位符，不会从已提交的配置里读取真实值。

| 变量 | 用途 | 含义 |
|------|------|------|
| `SFT_CHECKPOINT` | 合成 | 生成偏好数据用的 SFT checkpoint |
| `TOKENIZER_ROOT` / `CHAT_TEMPLATE` | 合成 | 分词器资产与 chat template |
| `TRAIN_JSONL` / `EVAL_JSONL` | 合成 | 准备好的 SFT/DPO 记录 |
| `OUTPUT_ROOT` | 合成与训练 | 输出目录 |

合成结果的可选评分需要外部评测包，见[桥接层说明](data_synthesis/omni_bridge/README.md)。

---

## 🔬 复现论文结果

### 数据合成

```bash
python -m data_synthesis.omni_bridge eval \
  --result <result.json> --model "$EVAL_MODEL" --metrics WAI,Crisis

python -m data_synthesis.sft_postprocess --config <config.json> --output runs/<run-id>/inventory
```

### 模型训练

发布的 checkpoint 是 **R19 的 C6 阶段第 199 步（S199）**。

**训练前置条件**  本次发布不包含 v1–v7 评分题库、共享评分提示词和校准文件。运行 R19 预检或训练前，请按[训练说明](training/README.md#offline-setup)将配套资源放入 `training/rubrics/`。

```bash
cd training
uv sync --locked --extra providers                       # 训练 harness 环境
uv run --no-sync bash scripts/setup_relax.sh            # 固定 Relax 版本并打上 Lyncia-o1 引擎补丁
uv run --no-sync python -m harness_rl.r19_train --dry-run
```

dry-run 会校验配方和奖励实现指纹，并打印 C1 阶段的完整环境，不需要 GPU。真实训练还需要
训练数据、S6 SFT checkpoint、模拟来访者与判官服务，以及多机 GPU 集群，见
[`training/README.md`](training/README.md) 与 [`training/PROVENANCE.md`](training/PROVENANCE.md)。

| 阶段 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| 更新步数（共 850） | 50 | 100 | 100 | 200 | 200 | 200 |
| 单场轮数上限 | 12 | 12 | 24 | 24 → 36 | 36 → 45 | 45 |

DR Tulu rubric 演化只用于 C6 的第 101–200 步。

| 项 | 取值 |
|----|------|
| 初始化 | Qwen3-Omni-30B-A3B-Thinking |
| SFT | 2 epoch，336 次更新 |
| RL 算法 | GSPO，常数学习率 `1e-6`，KL 系数 `0.005` 指向 SFT 参考 |
| Batch | 每次更新 24 组 × 8 条轨迹（192 次会谈） |
| 模拟来访者 | Qwen3.5-9B，温度 0.8，开启思考 |
| 训练判官 | DeepSeek V4.1 Flash，温度 0，关闭思考 |
| 硬件 | 8 节点 × 8 张 A800（6 卡策略，2 卡来访者） |

## 📊 训练数据

| 数据划分 | 规模 | 构成 |
|----------|------|------|
| 画像库（合成种子） | 760 个画像 | 215 易 / 309 中 / 236 难，22 个主题 |
| PsychEval 案例语料（训练） | 341 例 | 43 bt / 148 cbt / 50 het / 50 pdt / 50 pmt |
| SFT 训练 / 验证 | 81,110 / 9,454 条 | 364 / 42 例 |
| RL 训练 / 验证（C1–C5） | 2,287 / 261 个切片 | 302 / 34 例 |

## 📚 引用

[Lyncia-o1: Learning Multi-Session Counseling through Interactive Reinforcement Learning](https://arxiv.org/abs/2612.27068)

```bibtex
@misc{xu2026lynciao1,
  title         = {{Lyncia-o1}: Learning Multi-Session Counseling through Interactive Reinforcement Learning},
  author        = {Shihao Xu and Weiling Chen and Zhenlin Zhang and Xinying Zhang and
                   Mingcong Zuo and He Hu and Yuqi Zhang and Yuting Yan and
                   Haiyang Geng and Dongjie Tao and Minghao Wang},
  year          = {2026},
  eprint        = {2612.27068},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.27068}
}
```
