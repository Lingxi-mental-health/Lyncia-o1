#!/bin/bash
# =============================================================================
# r14_train — 百舸(AIHC)分布式训练平台的**唯一执行命令**,9 个 pod 跑同一条命令。
#
#   执行命令:  bash /workspace/Counsel-o1/\
#              counselor_agent_harness_rl/exp/2026-08-21_gspo-qwen3omni-30b-r14-emotion14-150step/\
#              scripts/launch_baige.sh
#
# 角色由平台注入的 rank 决定(launch_8node_gspo.sh 依次尝试
# PADDLE_TRAINER_ID / RANK / NODE_RANK / EDL_POD_RANK / VC_TASK_INDEX / …):
#     rank 0..5 -> Ray head(0)+ worker(1-5),训练 48 卡
#     rank 6,7  -> 患者 + judge + 提取器 SGLang 服务(qwen3.5-9b, :30001)
#     rank 8    -> emotion-SFT 专用 SGLang 服务(:30001)
#
# ⚠️ 第一次在平台上拉起,先用探针确认 rank/角色/IP 解析正确:
#     LAUNCH_PROBE=1 bash .../scripts/launch_baige.sh
#
# r14 = r13 配方 + 五处改动(详见 readme):
#   1. 患者 prompt 与评测 client 模板对齐(全量画像 + 跨场记忆 + 每轮无状态 +
#      纯口语输出),隐藏状态由第三方提取器在 reward 侧产出;
#   2. special token 不进 policy loss。
#   扮演/判分/提取全部用**本地** qwen3.5-9b —— 无 API 费用(判分上云要 12.9 万,
#   见 readme §4.1)。
#
# 平台侧必须确认的三件事:
#   1. dedicated 模式副本数 = 9;shared 模式副本数 = 8;
#   2. WANDB_API_KEY 配进平台环境变量;
#   3. 共享存储 /workspace 已挂载,网卡名与 NCCL_SOCKET_IFNAME=eth0 一致。
# =============================================================================
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HARNESS_DIR="${HARNESS_DIR:-/workspace/Counsel-o1/training}"

# ---- 集群规模:必须与平台申请的 pod 副本数一致 -------------------------------
export N_TRAIN="${N_TRAIN:-6}"
export N_PATIENT="${N_PATIENT:-2}"
export HARNESS_EMOTION_EXTRACTOR_MODE="${HARNESS_EMOTION_EXTRACTOR_MODE:-dedicated}"
case "${HARNESS_EMOTION_EXTRACTOR_MODE}" in
  dedicated) export N_EMOTION="${N_EMOTION:-1}" ;;
  shared)    export N_EMOTION="${N_EMOTION:-0}" ;;
  *) echo "invalid HARNESS_EMOTION_EXTRACTOR_MODE=${HARNESS_EMOTION_EXTRACTOR_MODE}; use dedicated or shared" >&2; exit 2 ;;
esac
export NUM_GPUS="${NUM_GPUS:-8}"

# 训练代码、输入数据和产物默认都使用当前 r14 worktree。仍保留独立开关，
# 需要时可用 HARNESS_DATA_DIR 显式选择另一份数据目录。
export HARNESS_DATA_DIR="${HARNESS_DATA_DIR:-${HARNESS_DIR}}"
export PROMPT_DATA="${PROMPT_DATA:-${HARNESS_DATA_DIR}/artifacts/prompts_v1_balanced.jsonl}"
export EVAL_PROMPT_DATA="${EVAL_PROMPT_DATA:-${HARNESS_DATA_DIR}/artifacts/prompts_v1_balanced_val.jsonl}"

# 平台注入 rank 时下面两行用不到;没有 rank 时脚本会拿本机 IP 比对这两个列表,
# 内置默认值必须与上面的 6+2 自洽,否则会把节点静默判成错角色。
export TRAIN_NODES="${TRAIN_NODES:?set TRAIN_NODES}"
export PATIENT_NODES="${PATIENT_NODES:?set PATIENT_NODES}"

# ---- 患者/提取器/限速:r13 的全部改动都在这一段(逐条说明见 launch_devcluster.sh)
export HARNESS_PATIENT_BACKEND="${HARNESS_PATIENT_BACKEND:-local}"
export HARNESS_PATIENT_PROMPT="${HARNESS_PATIENT_PROMPT:-psychagent}"
export HARNESS_PATIENT_TRANSCRIPT="${HARNESS_PATIENT_TRANSCRIPT:-eval}"
export HARNESS_PATIENT_MAX_TOKENS="${HARNESS_PATIENT_MAX_TOKENS:-512}"
export HARNESS_EXTRACTOR_BACKEND="${HARNESS_EXTRACTOR_BACKEND:-local}"
export HARNESS_EMOTION_EXTRACTOR_MODEL="${HARNESS_EMOTION_EXTRACTOR_MODEL:-qwen35-9b-emotion}"
export HARNESS_EMOTION_EXTRACTOR_MAX_TOKENS="${HARNESS_EMOTION_EXTRACTOR_MAX_TOKENS:-384}"
export HARNESS_EMOTION_EXTRACTOR_CONTEXT_LINES="${HARNESS_EMOTION_EXTRACTOR_CONTEXT_LINES:-0}"
# 全本地部署,无 API 流量 -> 限速器关掉(详见 launch_devcluster.sh 的说明)
export HARNESS_QIANFAN_RPM="${HARNESS_QIANFAN_RPM:-0}"

# ---- 课程:三段各 150 步 -----------------------------------------------------
export STAGE_STEPS="${STAGE_STEPS:-150}"
export STAGES="${STAGES:-C1 C2 C3}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-25}"
# r14 C1 与 r9-r13 保持一致：从 policy SFT-r3 全新启动，不跨版本续 RL。
export SFT_CKPT="${SFT_CKPT:-/workspace/Counsel-o1/training/exp/2026-07-29_sft-qwen3omni-30b-r3-termination/checkpoints}"

# ---- 奖励/量表:与 r11/r12 相同 ---------------------------------------------
export HARNESS_RUBRICS="${HARNESS_RUBRICS:-v4}"
export HARNESS_RUBRIC_SAMPLE_K="${HARNESS_RUBRIC_SAMPLE_K:-3}"
export HARNESS_JUDGE_MODEL="${HARNESS_JUDGE_MODEL:-qwen3.5-9b}"
export HARNESS_JUDGE_WORKERS="${HARNESS_JUDGE_WORKERS:-64}"
# HARNESS_JUDGE_ENDPOINTS 不设:head 会用发现到的 2 台服务节点自动填。
export EPS_CLIP="${EPS_CLIP:-0.2}"
export LR="${LR:-1e-6}"

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-22}"
export NCCL_IB_RETRY_CNT="${NCCL_IB_RETRY_CNT:-13}"

# special token 不进 loss(r13 第二个目标)
# r14:special token 参与优化(r13 的剔除已撤销,见 launch_devcluster.sh 的说明)
export HARNESS_LOSS_EXCLUDE_TOKEN_IDS=""
# r14:情绪闭集 14 类多标签 + 强度(模板须以同一开关重新生成过)
export HARNESS_EMOTION_SET="${HARNESS_EMOTION_SET:-v2}"
export HARNESS_EMOTION_CLASS_WEIGHTS="${HARNESS_EMOTION_CLASS_WEIGHTS:-}"

export RUN_SCRIPT="${RUN_SCRIPT:-${HERE}/run_curriculum.sh}"

exec bash "${HERE}/launch_8node_gspo.sh" "$@"
