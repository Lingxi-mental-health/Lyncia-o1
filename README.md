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

> Original code is available for non-commercial use under [CC BY-NC 4.0](LICENSE). The model is for research only. It is not a medical device and cannot replace professional diagnosis, treatment or crisis care. In immediate danger, contact local emergency services. See [safety and evaluation limits](https://huggingface.co/Lyncia/lyncia-o1#intended-use-and-safety).

## 📖 Overview

**Lyncia-o1** is a Chinese multi-session psychological counseling model trained with
supervised fine-tuning followed by GSPO reinforcement learning. This repository includes data synthesis and training code.

Counseling is treated as a sequential decision-making task: a client returns across
sessions, the counselor sees summaries of earlier sessions rather than full transcripts,
and quality is judged at the level of the whole course rather than a single reply.

| Component | Description |
|-----------|-------------|
| **Data synthesis** | Profile → simulated client → counselor course → SFT/DPO records, with scoring and auditing |
| **Training** | The R19 training harness that produced the released checkpoint (C6-S199): curriculum, rewards, DR Tulu, simulated client, GSPO launch on the Relax engine |

Not included here: paper sources, internal notes, experiment logs, raw datasets, and
model weights. Weights are published separately on Hugging Face.

### Key Features

- **Interactive RL, not static preference data.** The policy is optimized against a live
  simulated client across ten-session courses, with a six-stage difficulty curriculum.

---

## 📂 Repository Structure

```text
Lyncia-o1/
├── data_synthesis/                  # Dialogue synthesis and supervision-data construction
│   ├── omni_bridge/                 #   synthesis → conversion → evaluation bridge
│   ├── sft_postprocess/             #   SFT/DPO assembly, native scoring, auditing
│   └── recipes/                     #   declarative synthesis and preference recipes
├── training/                        # R19 training harness (released checkpoint: C6-S199)
│   ├── harness_rl/                  #   curriculum, rewards, DR Tulu, rollout, launch entry
│   ├── patient/                     #   simulated client (patient_agent_v2_pro)
│   ├── prompts/ recipes/            #   templates and formal recipe r19.json
│   ├── patches/relax/               #   engine patch + R19 hooks for Relax
│   ├── third_party/Relax/           #   submodule: github.com/redai-studio/Relax
│   ├── scripts/                     #   setup_relax.sh, preflight, launch scripts
│   └── PROVENANCE.md                #   release provenance and known limitations
├── requirements.txt
├── LICENSE
└── .env.example
```

---

## 🚀 Quick Start

### Prerequisites

- **Python**: 3.11+
- **OS**: Linux / macOS
- **GPU**: required for training only
- **Services**: an OpenAI-compatible simulated-client endpoint, the model under test, and a judge

### 1. Clone Repository

```bash
# Set REPOSITORY_URL to the clone URL of this repository.
git clone --recurse-submodules "$REPOSITORY_URL" Lyncia-o1
cd Lyncia-o1
```

The training engine (Relax) is a git submodule; `--recurse-submodules` fetches it. It is
only needed for training.

### 2. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Training has its own locked environment; see [`training/README.md`](training/README.md).

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env with your model paths, service endpoints, and provider keys
```

Every host, path, and key in this repository is a placeholder. Nothing is read from a
committed config. See the table below.

| Variable | Used by | Meaning |
|---|---|---|
| `SFT_CHECKPOINT` | synthesis | SFT checkpoint used to generate preference data |
| `TOKENIZER_ROOT` / `CHAT_TEMPLATE` | synthesis | Tokenizer assets and chat template |
| `TRAIN_JSONL` / `EVAL_JSONL` | synthesis | Prepared SFT/DPO records |
| `OUTPUT_ROOT` | synthesis and training | Run output directory |

Optional scoring requires an external evaluation package. See the [bridge setup](data_synthesis/omni_bridge/README.md).

---

## 🔬 Reproducing Paper Results

### Data Synthesis

```bash
# Score an existing synthesis result
python -m data_synthesis.omni_bridge eval \
  --result <result.json> --model "$EVAL_MODEL" --metrics WAI,Crisis

# SFT/DPO assembly and auditing
python -m data_synthesis.sft_postprocess --config <config.json> --output runs/<run-id>/inventory
```

### Training

The released checkpoint is **R19, stage C6, update 199 (S199)**.

**Required training assets.** This release excludes the v1–v7 rubrics, shared scoring prompts and calibration files. Before running the R19 dry-run or training, provide the matching bundle under `training/rubrics/` as described in the [training guide](training/README.md#offline-setup).

```bash
cd training
uv sync --locked --extra providers                       # harness environment
uv run --no-sync bash scripts/setup_relax.sh            # pin Relax and apply the Lyncia-o1 engine patches
uv run --no-sync python -m harness_rl.r19_train --dry-run
```

The dry-run checks the recipe and reward implementation fingerprints, then prints the
resolved C1 stage environment without a GPU. A real run needs the training data, the S6 SFT
checkpoint, simulated-client and judge services, and a multi-node GPU cluster; see
[`training/README.md`](training/README.md) and [`training/PROVENANCE.md`](training/PROVENANCE.md).

| Stage | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| Updates (850 total) | 50 | 100 | 100 | 200 | 200 | 200 |
| Max turns per session | 12 | 12 | 24 | 24 → 36 | 36 → 45 | 45 |

DR Tulu rubric evolution is used for C6 updates 101–200 only.

| Item | Value |
|---|---|
| Initialization | Qwen3-Omni-30B-A3B-Thinking |
| SFT | 2 epochs, 336 updates |
| RL algorithm | GSPO, constant LR `1e-6`, KL `0.005` toward the SFT reference |
| Batch | 24 groups × 8 trajectories (192 sessions) per update |
| Simulated client | Qwen3.5-9B, temperature 0.8, thinking enabled |
| Training judge | DeepSeek V4.1 Flash, temperature 0, thinking disabled |
| Hardware | 8 nodes × 8 A800 GPUs (6 policy, 2 client) |

## 📊 Training Data

| Split | Size | Composition |
|---|---|---|
| Profile library (synthesis seed) | 760 profiles | 215 easy / 309 medium / 236 hard, 22 topics |
| PsychEval case corpus (training) | 341 cases | 43 bt / 148 cbt / 50 het / 50 pdt / 50 pmt |
| SFT train / val | 81,110 / 9,454 samples | 364 / 42 cases |
| RL train / val (C1–C5) | 2,287 / 261 slices | 302 / 34 cases |

## 📚 Citation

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
