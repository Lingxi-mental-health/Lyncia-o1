#!/bin/bash
# =============================================================================
# ── r13 (2026-08-17):患者侧与 PsychAgent 评测对齐 + special token 不进 loss ──
#
# 与 r12 的差别只有两处,训练配方与拓扑一字不改(仍是 6 训练 + 2 服务,48 卡 DP6):
#   1. **患者 prompt 换成评测 client 模板的逐字节副本**
#      (HARNESS_PATIENT_PROMPT=psychagent):全量画像(10 项 static_traits + 流派
#      补充画像 + 成长经历列表)、session_index、历史每场摘要、上轮作业,纯口语输出;
#      并且每轮无状态(HARNESS_PATIENT_TRANSCRIPT=eval),与评测一致。隐藏状态改由
#      第三方提取器在 reward 侧产出,患者不再自报 → 结构上消灭 inline 泄漏通道。
#      扮演/判分/提取**全部用本地 qwen3.5-9b**:判分上云(deepseek-v4-pro)要 12.9 万,
#      而 judge 是内部奖励信号,与"训测对齐"这个目标无关。见 readme §4.1。
#   2. **HARNESS_LOSS_EXCLUDE_TOKEN_IDS=special** —— id>=151643 的 added token
#      (</think>、<|im_end|>、<think>、多模态标签)不进 policy loss
#      (harness_rl/relax_patches.py,走 RUNTIME_ENV_JSON 传给 trainer)。
#
# ⚠️ 服务侧那 2 台现在要接 患者(T 次)+ 提取器(T 次)+ judge(~19 次)每 episode,
#    比 r12 多约 40%。r7 的教训是 rollout 会被患者侧拖到 81% 步时 —— 盯首段步时,
#    劣化就改 N_TRAIN=5 N_PATIENT=3。
#
# 节点选择(开发机):训练 = s2/s3/s4/s5/s1/s7,服务 = s8/s6。
#   * s6 排除在训练之外 —— 四次 NCCL IB 故障它每次都是其中一端(见 r12 readme);
#   * s8 **没装 libibverbs**(实测 pkgs=0 / ibv_devices=0),也只能做服务节点。
#     服务走 HTTP,不参与 NCCL 集合通信,缺 RDMA 用户态库不影响。
#     任何节点进训练集合前先跑 memory `train-node-libibverbs-precheck` 的三条命令。
#
# ── 以下是 r8-r12 的历史说明,机制未变 ────────────────────────────────────────
# 8-node launcher — GSPO training of Qwen3-Omni-30B-A3B-Thinking,
# r9: TERMINATION training (</end> + Closure gate + session slices) from SFT-r3.
# Inherited r8 mechanics below; r9 deltas are in the SETTINGS block.
# r8: FRESH RL from the SFT-r2 checkpoint with rubrics v2 + a 4-train/4-patient
# GPU reallocation (r7 postmortems: continuation from r4 had no learnable
# signal left and drifted; rollout was patient-bound at 81% of step time).
#   * base = SFT-r2 (exp/2026-07-21_sft-qwen3omni-30b-r2, iter_285),
#     RESUME=0 (--load $SFT_CKPT, fresh optim). NOT an r4/r7 continuation.
#   * reward = rank_rubric with HARNESS_RUBRICS=v2: 5 universal scales x15
#     items + per-therapy School scale x15 (harness_rl/reward/rubrics/).
#     v2 restores judge discrimination under the local 9B judge (live smoke:
#     session rubric ~0.5-0.7 vs v1's saturated ~0.92).
#   * topology = 4 TRAIN nodes (32 GPU, TP4xPP2xEP8 -> DP4) + 4 PATIENT/judge
#     nodes (~31 dp instances): shifts GPU budget toward the actual
#     bottleneck (waiting for patient/judge round-trips).
#   * optimizer: lr 1e-6, EPS_CLIP 0.2 — the proven fresh-run recipe
#     (r3/r4); the 0.1 clip was a continuation-drift fix, not needed here.
#   * NUM_ROLLOUT=300, save/eval 25.
#   * WATCH: (1) possible OOM at first train step — DP4 shards the
#     distributed optimizer over fewer ranks than DP6 (~1.5x per-GPU optim
#     memory); if it OOMs lower --max-tokens-per-gpu. (2) grad_norm band
#     1-3 expected for fresh runs; monotonic climb past ~5 = drift signature.
# Judge = deepseek-v4-pro via qianfan (BAIDU_API_KEY from HARNESS_DIR/.env or
# Lyncia-OmniPsychoEval/.env on the PFS; train nodes need direct egress to
# qianfan.baidubce.com — proxies are scrubbed, no_proxy=*).
#
# Cluster split (8 nodes x 8 GPU = 64 GPU):
#   * 6 TRAIN nodes (48 GPU) — form a Ray cluster among themselves; the head
#     (rank 0) waits for all 6 + patient health, then submits the GSPO job with
#     RESUME=1: LOAD r4/checkpoints (iter_199, weights-only) -> SAVE this r7 folder.
#   * 2 PATIENT nodes (16 GPU) — leave Ray, run a standalone SGLang patient-sim
#     server each (Qwen3.5-9B, dp8, :30001) for the offline 患者 env (compliance D8).
#
# ── DEPLOYMENT: cloud console, single role, 8 replicas ───────────────────────
# The platform runs the SAME "执行命令" on all 8 pods and injects RANK (0-7) and
# MASTER_ADDR (rank-0's addr). Role is decided by RANK:
#     rank <  N_TRAIN                 -> train   (rank 0 = Ray head)
#     N_TRAIN <= rank < N_TRAIN+N_PAT -> patient
# Patient IPs are discovered via a rendezvous dir on the shared PFS (each pod
# writes its own IP; the head reads the patient ranks').
#
#   执行命令:
#     bash /workspace/Lyncia-o1/training/exp/2026-07-26_gspo-qwen3omni-30b-r7-lr5e7-300step/scripts/launch_8node_gspo.sh
#
# ── MANUAL fallback (no RANK injected) ───────────────────────────────────────
# If RANK is absent, the launcher falls back to matching this node's IP against
# the PATIENT_NODES / TRAIN_NODES lists below (fill them in, run same cmd/node).
# Force a role any time with ROLE=patient|train-head|train-worker.
#
# All 18 GSPO fixes stay in scripts/run_gspo_qwen3omni_30B_A3B.sh — this launcher
# only does conda bring-up, role dispatch, Ray formation, and patient serving.
# =============================================================================
set -eo pipefail

# ============================== SETTINGS =====================================
# ---- role layout (rank mode) ------------------------------------------------
N_TRAIN="${N_TRAIN:-6}"        # ranks 0..N_TRAIN-1 are TRAIN (rank 0 = head)
N_PATIENT="${N_PATIENT:-2}"    # ranks N_TRAIN..N_TRAIN+N_PATIENT-1 are PATIENT
HARNESS_EMOTION_EXTRACTOR_MODE="${HARNESS_EMOTION_EXTRACTOR_MODE:-dedicated}"
case "${HARNESS_EMOTION_EXTRACTOR_MODE}" in
    dedicated) N_EMOTION="${N_EMOTION:-1}" ;;
    shared)    N_EMOTION="${N_EMOTION:-0}" ;;
    *) echo "HARNESS_EMOTION_EXTRACTOR_MODE must be dedicated or shared" >&2; exit 2 ;;
esac
export HARNESS_EMOTION_EXTRACTOR_MODE N_EMOTION

# ---- manual IP-list fallback (only used when RANK is NOT injected) ----------
# r8 dev-cluster (see launch_devcluster.sh): train=server-2..5, patient=server-6/7/8/1
PATIENT_NODES=(${PATIENT_NODES:?set PATIENT_NODES})
TRAIN_NODES=(${TRAIN_NODES:?set TRAIN_NODES})
EMOTION_NODES=(${EMOTION_NODES:-})

NUM_GPUS="${NUM_GPUS:-8}"                 # GPUs per node
GCS_PORT="${GCS_PORT:-6379}"              # Ray head GCS port
DASHBOARD_PORT="${DASHBOARD_PORT:-8265}"  # Ray dashboard (ray job submit target)
PATIENT_PORT="${PATIENT_PORT:-30001}"     # SGLang patient server port
EMOTION_PORT="${EMOTION_PORT:-30001}"     # dedicated emotion-SFT server port
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-}"   # set on multi-NIC hosts (e.g. eth0/bond0)

# ---- paths (all on the shared filesystem /workspace, visible on every node) ----------
EXAMPLE_ROOT="${EXAMPLE_ROOT:-/workspace/relax_env}"
RELAX_ENV_PREFIX="${RELAX_ENV_PREFIX:-${EXAMPLE_ROOT}/relax}"   # real conda env prefix
RELAX_DIR="${RELAX_DIR:-/workspace/Lyncia-o1/training/third_party/Relax}"
MEGATRON_DIR="${MEGATRON_DIR:-${EXAMPLE_ROOT}/Megatron-LM}"
HARNESS_DIR="${HARNESS_DIR:-/workspace/Lyncia-o1/training}"
# r8: FRESH RL from the SFT-r2 checkpoint (RESUME=0 -> run script loads
# SFT_CKPT with --finetune; iteration starts at 0 by definition here).
# 本轮实验目录。**每开新轮必须改这里** —— r11 首次拉起时它仍指向 r10,导致 r11 的
# 训练日志与 tensorboard/transformer_config 写进了 r10 的文件夹(第 25 步还会把
# checkpoint 存过去)。改为从脚本自身位置推导,复制目录即自动正确,不会再漏改。
EXP_HOME="${EXP_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# r9 base = SFT-r3 (four-tag + </end> closing arcs + shared-template system);
# train SFT first: bin/build_seed_v3.py -> build_sft_dataset --v3 -> build_sft_relax
export SFT_CKPT="${SFT_CKPT:-${HARNESS_DIR}/exp/2026-07-29_sft-qwen3omni-30b-r3-termination/checkpoints}"
MODEL_DIR="${MODEL_DIR:-/workspace/models}"

# ---- conda (Miniforge; installer bundled on the PFS) ------------------------
CONDA_ROOT="${CONDA_ROOT:-/root/forge}"
MINIFORGE_INSTALLER="${MINIFORGE_INSTALLER:-/workspace/Miniforge3-Linux-x86_64.sh}"

# ---- patient server model ---------------------------------------------------
PATIENT_MODEL="${PATIENT_MODEL:-${MODEL_DIR}/Qwen3.5-9B}"
PATIENT_SERVED_NAME="${PATIENT_SERVED_NAME:-qwen3.5-9b}"
PATIENT_TP="${PATIENT_TP:-1}"
PATIENT_DP="${PATIENT_DP:-${NUM_GPUS}}"

# ---- dedicated emotion extractor (r14_train) -------------------------------
# SGLang 0.5.10 dynamic LoRA crashes on Qwen3.5's multimodal config.  This
# artifact merges into the text submodel and then restores the complete
# ForConditionalGeneration wrapper (see bin/merge_emotion_lora.py).
EMOTION_MODEL="${EMOTION_MODEL:-/workspace/Lyncia-o1/training/exp/2026-08-21_sft-qwen35-9b-emotion/merged_iter275_sglang_v2}"
EMOTION_SERVED_NAME="${EMOTION_SERVED_NAME:-qwen35-9b-emotion}"
EMOTION_TP="${EMOTION_TP:-1}"
EMOTION_DP="${EMOTION_DP:-${NUM_GPUS}}"

# ---- rendezvous (share pod IPs over the PFS; keyed per-job) ------------------
# RENDEZVOUS_ID must be identical across a job's pods and differ between jobs.
# MASTER_ADDR is a good default (same for all pods, changes when the head pod
# changes); override if two jobs could ever share a head addr concurrently.
RENDEZVOUS_ID="${RENDEZVOUS_ID:-${MASTER_ADDR:-manual}}"
RDV_DIR="${RDV_DIR:-${EXP_HOME}/.rendezvous/${RENDEZVOUS_ID}}"
RDV_FRESH_SLACK="${RDV_FRESH_SLACK:-1800}"   # accept peer files no older than head-start - this (s)

# ---- training continuation params (passed to run_gspo_qwen3omni_30B_A3B.sh) --
export RESUME="${RESUME:-0}"                    # 0 = fresh RL from SFT_CKPT (r8)
export NUM_ROLLOUT="${NUM_ROLLOUT:-300}"        # 300-step GSPO run from scratch (C1 段)
# C4 教训③:SAVE_INTERVAL 50 对不稳定跑太粗(C4b 崩前 38 步全丢)。保持 25。
export SAVE_INTERVAL="${SAVE_INTERVAL:-25}"     # checkpoint every 25 steps
export LR="${LR:-1e-6}"                         # proven fresh-run lr (r3/r4)
export EVAL_INTERVAL="${EVAL_INTERVAL:-25}"     # eval aligned with saves
RUN_SCRIPT="${RUN_SCRIPT:-${HARNESS_DIR}/scripts/run_gspo_qwen3omni_30B_A3B.sh}"

# staged session pool: proven 24 (r5's 48 didn't beat r4's step time even
# before the divergence — likely engine queueing).
export AGENTIC_PREPARE_POOL_SIZE="${AGENTIC_PREPARE_POOL_SIZE:-24}"

# ---- reward mode rank_rubric + rubrics v2 (forwarded into --agent-env) -------
export HARNESS_REWARD_MODE="${HARNESS_REWARD_MODE:-rank_rubric}"
export HARNESS_RUBRICS="${HARNESS_RUBRICS:-v4}"      # r11: PsychEval-aligned + Closure

# ---- r9 termination training + session-slice v1 prompts ---------------------
export HARNESS_TERMINATION="${HARNESS_TERMINATION:-1}"
# ---- r10 deltas ------------------------------------------------------------
# over-sampling envelope: submit 30 groups/wave, commit on first 24 finished;
# surplus carries to next step (kills the r9 straggler tail, wait_ratio 0.968)
export OVER_SAMPLING_BATCH_SIZE="${OVER_SAMPLING_BATCH_SIZE:-30}"
# session-level format term w_f x format_ok_rate (r9 C3: format 0.86->0.77 --
# per-turn gating alone prices one broken turn at ~1/T, too cheap at T 20-45)
export HARNESS_FORMAT_WEIGHT="${HARNESS_FORMAT_WEIGHT:-0.5}"
# r11: 流派均衡池(各 20.0%,对齐评测的五等分)。源标注 cbt 44%/bt 11%,旧池
# 只按阶段重加权 → cbt 得到 3.4x 曝光,正是 r10 唯一逼近论文的流派。旧池保留
# 不动以保 r10 可复现;生成命令见 bin/build_prompts_v1.py --therapy-balance。
export PROMPT_DATA="${PROMPT_DATA:-${HARNESS_DIR}/artifacts/prompts_v1_balanced.jsonl}"
export EVAL_PROMPT_DATA="${EVAL_PROMPT_DATA:-${HARNESS_DIR}/artifacts/prompts_v1_balanced_val.jsonl}"
# curriculum stage sets HARNESS_MAX_TURNS (12 -> 24 -> 45); see readme §curriculum
export HARNESS_MAX_TURNS="${HARNESS_MAX_TURNS:-12}"
# per-turn generation budget (audit H4): closing turns need 450-620 tokens —
# 512 truncated exactly the </end> suffix, punishing proper closings
export HARNESS_MAX_TOKENS="${HARNESS_MAX_TOKENS:-1024}"
# token budgets sized for 45-turn tail (audit H4: cap-hit episodes must NOT
# overflow the masked response span, else the −0.3 samples are systematically
# dropped at finalize and the group loses its termination contrast; if C3
# still overflows, fall back to HARNESS_MAX_TURNS=32 per readme)
export ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-20480}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-32768}"
# skill_rank judge budget: first 4 turns + even stride over the rest
export HARNESS_SKILL_JUDGE_MAX_TURNS="${HARNESS_SKILL_JUDGE_MAX_TURNS:-10}"
export HARNESS_JUDGE_MODEL="${HARNESS_JUDGE_MODEL:-qwen3.5-9b}"
export HARNESS_JUDGE_WORKERS="${HARNESS_JUDGE_WORKERS:-64}"
export HARNESS_RUBRIC_WEIGHT="${HARNESS_RUBRIC_WEIGHT:-1.0}"
export HARNESS_SKILL_JUDGE_TOPK="${HARNESS_SKILL_JUDGE_TOPK:-5}"
export HARNESS_SKILL_RECALL_AT="${HARNESS_SKILL_RECALL_AT:-3}"
# ============================ END SETTINGS ===================================

# NOTE: log MUST go to stderr — several helpers (build_patient_endpoints,
# resolve_*) are called inside $(...) and their stdout is the return value;
# logging to stdout would corrupt it.
log() { echo "[$(date '+%F %T')] [launch] $*" >&2; }
die() { echo "[$(date '+%F %T')] [launch][ERROR] $*" >&2; exit 1; }

# ---- proxy hygiene: keep the Anthropic-only tunnel out of the data path -----
export no_proxy="*"; export NO_PROXY="*"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true

# =============================================================================
# env activation. The relax stack (python/ray/sglang/torch) lives in a conda env
# on the PFS; the container image contributes only the NVIDIA driver + bash/curl.
#
# conda is BEST-EFFORT: on an ephemeral cloud container /root/forge is empty, so
# we try to install Miniforge from the PFS installer and `conda activate` — but
# if that is unavailable, we fall back to pure PATH activation (prepend the env's
# bin), which is exactly the proven relax_example_run/run.sh mechanism. Either
# way activate_env re-applies the authoritative PATH/LD_LIBRARY_PATH/CUDA_HOME.
# =============================================================================
CONDA_OK=0
ensure_conda() {
    if [ ! -x "${CONDA_ROOT}/bin/conda" ] && [ -f "${MINIFORGE_INSTALLER}" ]; then
        log "conda not found at ${CONDA_ROOT}; installing Miniforge from ${MINIFORGE_INSTALLER}"
        sh "${MINIFORGE_INSTALLER}" -b -p "${CONDA_ROOT}" || log "WARN: Miniforge install failed — falling back to PATH activation"
    fi
    if [ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
        # shellcheck disable=SC1091
        if source "${CONDA_ROOT}/etc/profile.d/conda.sh"; then CONDA_OK=1; fi
    fi
    if [ "$CONDA_OK" = 1 ]; then
        log "conda: $(command -v conda) ($(conda --version 2>&1))"
    else
        log "conda unavailable — using PATH-only activation (proven relax_example_run mechanism)"
    fi
}

activate_env() {
    [ -d "${RELAX_ENV_PREFIX}" ] || die "relax conda env prefix missing: ${RELAX_ENV_PREFIX} (is the PFS mounted?)"
    if [ "$CONDA_OK" = 1 ]; then
        conda activate "${RELAX_ENV_PREFIX}" || log "WARN: conda activate failed — continuing with PATH activation"
    fi
    # PATH prefix below is the guaranteed mechanism (works with or without conda).
    export RELAX="${RELAX_DIR}"
    export MEGATRON="${MEGATRON_DIR}"
    export PATH="${RELAX_ENV_PREFIX}/bin:${PATH}"
    export CUDA_HOME="${RELAX_ENV_PREFIX}"
    export CUDA_PATH="${RELAX_ENV_PREFIX}"
    export PYTHONPATH="${RELAX}:${MEGATRON}:${HARNESS_DIR}:${PYTHONPATH:-}"
    export PYTHONUNBUFFERED=1
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export TORCH_CUDA_ARCH_LIST="8.0"
    local sp="${RELAX_ENV_PREFIX}/lib/python3.12/site-packages"
    export LIBRARY_PATH="${RELAX_ENV_PREFIX}/targets/x86_64-linux/lib:${RELAX_ENV_PREFIX}/lib"
    # MUST keep the inherited tail — container's real libcuda; ldconfig default
    # is a stale 510 driver that breaks cudart 12.8 (fix #10).
    export LD_LIBRARY_PATH="${sp}/torch/lib:${sp}/nvidia/nccl/lib:${sp}/nvidia/cudnn/lib:${sp}/nvidia/cublas/lib:${sp}/nvidia/nvshmem/lib:${RELAX_ENV_PREFIX}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
    [ -n "${NCCL_SOCKET_IFNAME}" ] && export NCCL_SOCKET_IFNAME
    log "env ready: python=$(command -v python) ray=$(command -v ray)"
}

# =============================================================================
# rank / addr resolution — Baidu BML (PADDLE_*) first, then generic fallbacks.
#
# BML injects for a distributed job:
#   PADDLE_TRAINER_ID        this node's rank (0-based node index)
#   PADDLE_TRAINERS_NUM      number of nodes
#   PADDLE_TRAINER_ENDPOINTS "ip0:port,ip1:port,..." ALL nodes, ordered by rank
#   PADDLE_CURRENT_ENDPOINT  this node's ip:port
#   POD_IP / POD_NAME        this pod
# The endpoint list lets the head derive every node's IP directly (incl. the
# patient ranks), so no PFS rendezvous is needed on BML.
# =============================================================================
# NOTE: must end `return 0` — callers do myrank="$(resolve_rank)" under set -e,
# and a bare not-found fall-through would return 1 and kill the script on any
# host without injected RANK (manual/ROLE mode).
_first_env() { local v val; for v in "$@"; do val="${!v:-}"; [ -n "$val" ] && { echo "$val"; return; }; done; return 0; }
_strip_port() { echo "${1%%:*}"; }   # "192.0.2.1:6070" -> "192.0.2.1"
resolve_rank() { _first_env PADDLE_TRAINER_ID RANK NODE_RANK EDL_POD_RANK VC_TASK_INDEX PET_NODE_RANK OMPI_COMM_WORLD_RANK SLURM_NODEID; }
resolve_world() { _first_env PADDLE_TRAINERS_NUM WORLD_SIZE NNODES PET_NNODES VC_WORKER_NUM SLURM_NNODES; }
resolve_master() { _first_env MASTER_ADDR MASTER_IP PET_MASTER_ADDR; }
resolve_host_ip() {
    [ -n "${HOST_IP:-}" ] && { echo "${HOST_IP}"; return; }
    [ -n "${POD_IP:-}" ] && { echo "${POD_IP}"; return; }
    [ -n "${PADDLE_CURRENT_ENDPOINT:-}" ] && { _strip_port "${PADDLE_CURRENT_ENDPOINT}"; return; }
    hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9]+\.' | grep -v '^127\.' | head -n1
}
# space-separated node IPs ordered by rank (empty if the platform didn't give a list)
resolve_node_ips() {
    local raw ep; raw="$(_first_env PADDLE_TRAINER_ENDPOINTS DISTRIBUTED_TRAINER_ENDPOINTS TRAINER_ENDPOINTS PADDLE_WORKERS_ENDPOINTS)"
    [ -z "$raw" ] && return
    for ep in ${raw//,/ }; do _strip_port "$ep"; done | tr '\n' ' '
}

# ---- rendezvous over the PFS ------------------------------------------------
# rendezvous is only needed when the platform gives NO node-IP list (non-BML).
need_rdv() { [ -z "$(resolve_node_ips)" ] && [ -n "$(resolve_rank)" ]; }
rdv_write() {  # $1=rank  $2=ip
    mkdir -p "${RDV_DIR}"
    printf '%s\n' "$2" > "${RDV_DIR}/rank_${1}.ip"
    log "rendezvous: wrote rank_${1} -> $2  (${RDV_DIR})"
}
# head reads a peer rank's IP, waiting until the file is present, non-empty and
# fresh (mtime >= head_start - slack), so stale files from a prior job are ignored.
rdv_read_ip() {  # $1=rank  $2=head_start_epoch ; echoes ip or empty
    local f="${RDV_DIR}/rank_${1}.ip" i mt ip
    for i in $(seq 1 180); do   # up to 30 min
        if [ -s "$f" ]; then
            mt=$(stat -c %Y "$f" 2>/dev/null || echo 0)
            if [ "$mt" -ge "$(( $2 - RDV_FRESH_SLACK ))" ]; then
                ip=$(head -n1 "$f"); [ -n "$ip" ] && { echo "$ip"; return; }
            fi
        fi
        sleep 10
    done
}

# =============================================================================
# role detection
# =============================================================================
_local_names() { { hostname -I 2>/dev/null | tr ' ' '\n'; hostname 2>/dev/null; hostname -s 2>/dev/null; } | grep -v '^$' | sort -u; }
is_local() { local t="$1" h; while read -r h; do [ "$h" = "$t" ] && return 0; done < <(_local_names); return 1; }

detect_role() {
    if [ -n "${ROLE:-}" ]; then echo "${ROLE}"; return; fi
    local r; r="$(resolve_rank)"
    if [ -n "$r" ]; then                       # ── rank mode (cloud) ──
        if [ "$r" -lt "$N_TRAIN" ]; then
            [ "$r" -eq 0 ] && echo "train-head" || echo "train-worker"
        elif [ "$r" -lt "$(( N_TRAIN + N_PATIENT ))" ]; then
            echo "patient"
        elif [ "$r" -lt "$(( N_TRAIN + N_PATIENT + N_EMOTION ))" ]; then
            echo "emotion"
        else
            die "RANK=$r exceeds N_TRAIN($N_TRAIN)+N_PATIENT($N_PATIENT)+N_EMOTION($N_EMOTION); fix the layout"
        fi
        return
    fi
    local ip                                   # ── IP-list fallback (manual) ──
    for ip in "${EMOTION_NODES[@]}"; do is_local "$ip" && { echo "emotion"; return; }; done
    for ip in "${PATIENT_NODES[@]}"; do is_local "$ip" && { echo "patient"; return; }; done
    for ip in "${TRAIN_NODES[@]}"; do
        if is_local "$ip"; then
            [ "$ip" = "${TRAIN_NODES[0]}" ] && echo "train-head" || echo "train-worker"; return
        fi
    done
    die "no RANK injected and this node is in neither node list — set ROLE= or fix lists"
}

# =============================================================================
# EMOTION role — independently serve the merged emotion-SFT model.
# =============================================================================
run_emotion() {
    local myrank myip; myrank="$(resolve_rank)"; myip="$(resolve_host_ip)"
    log "role=emotion (rank=${myrank:-?} ip=${myip}) — launching SGLang (${EMOTION_SERVED_NAME}, tp${EMOTION_TP} dp${EMOTION_DP}, :${EMOTION_PORT})"
    need_rdv && rdv_write "$myrank" "$myip"
    ray stop --force 2>/dev/null || true
    pkill -f '[s]glang.launch_server' 2>/dev/null || true
    sleep 2
    [ -f "${EMOTION_MODEL}/config.json" ] || die "merged emotion model missing or incomplete: ${EMOTION_MODEL}"
    mkdir -p "${EXP_HOME}/log"
    local elog="${EXP_HOME}/log/emotion_rank${myrank:-$(hostname -s)}.log"
    log "emotion endpoint: http://${myip}:${EMOTION_PORT}/v1  (log: ${elog})"
    local emotion_model_override=()
    if [[ -n "${EMOTION_JSON_MODEL_OVERRIDE_ARGS:-}" ]]; then
        emotion_model_override=(--json-model-override-args "${EMOTION_JSON_MODEL_OVERRIDE_ARGS}")
    fi
    local emotion_graph_args=(--disable-cuda-graph)
    case "${EMOTION_ENABLE_CUDA_GRAPH:-0}" in
        1) emotion_graph_args=();;
        0) ;;
        *) die 'EMOTION_ENABLE_CUDA_GRAPH must be 0 or 1';;
    esac
    exec python -m sglang.launch_server \
        --model-path "${EMOTION_MODEL}" \
        "${emotion_model_override[@]}" \
        --served-model-name "${EMOTION_SERVED_NAME}" \
        --tp "${EMOTION_TP}" --dp "${EMOTION_DP}" \
        --host 0.0.0.0 --port "${EMOTION_PORT}" \
        --attention-backend triton --sampling-backend pytorch \
        "${emotion_graph_args[@]}" --mem-fraction-static "${EMOTION_MEM_FRACTION:-0.85}" \
        2>&1 | tee "${elog}"
}

# address the train workers dial to reach the Ray head (rank 0).
# prefer the platform's node-IP list (rank 0's IP), then MASTER_ADDR, then list.
head_addr() {
    local ips; ips="$(resolve_node_ips)"
    if [ -n "$ips" ]; then echo "${ips%% *}"; return; fi
    local m; m="$(resolve_master)"; [ -n "$m" ] && { echo "$m"; return; }
    echo "${TRAIN_NODES[0]}"
}

# =============================================================================
# PATIENT role — leave any pre-existing Ray, publish IP, launch SGLang server.
# =============================================================================
run_patient() {
    local scheduler_args=()
    local scheduler_strategy="${PATIENT_MAMBA_SCHEDULER_STRATEGY:-}"
    case "$scheduler_strategy" in
        '') ;;
        no_buffer|extra_buffer) scheduler_args=(--mamba-scheduler-strategy "$scheduler_strategy");;
        *) die 'PATIENT_MAMBA_SCHEDULER_STRATEGY must be no_buffer or extra_buffer';;
    esac
    local myrank myip; myrank="$(resolve_rank)"; myip="$(resolve_host_ip)"
    log "role=patient (rank=${myrank:-?} ip=${myip}) — launching SGLang (${PATIENT_SERVED_NAME}, tp${PATIENT_TP} dp${PATIENT_DP}, :${PATIENT_PORT})"
    need_rdv && rdv_write "$myrank" "$myip"   # let the head discover us (non-BML only)
    ray stop --force 2>/dev/null || true              # patient nodes are NOT in the training cluster
    if [ "${HARNESS_C7:-0}" != 1 ]; then
        pkill -f '[s]glang.launch_server' 2>/dev/null || true
    fi
    sleep 2
    [ -d "${PATIENT_MODEL}" ] || die "patient model missing: ${PATIENT_MODEL}"
    mkdir -p "${EXP_HOME}/log"
    local plog="${EXP_HOME}/log/patient_rank${myrank:-$(hostname -s)}.log"
    log "patient endpoint: http://${myip}:${PATIENT_PORT}/v1  (log: ${plog})"
    # Optional experiment-scoped override; never edit shared model files.
    local model_override_args=()
    if [ -n "${PATIENT_JSON_MODEL_OVERRIDE_ARGS:-}" ]; then
        model_override_args=(--json-model-override-args "${PATIENT_JSON_MODEL_OVERRIDE_ARGS}")
    fi
    local patient_graph_args=(--disable-cuda-graph)
    case "${PATIENT_ENABLE_CUDA_GRAPH:-0}" in
        1) patient_graph_args=();;
        0) ;;
        *) die 'PATIENT_ENABLE_CUDA_GRAPH must be 0 or 1';;
    esac
    local patient_module=sglang.launch_server
    [ "${HARNESS_C7:-0}" != 1 ] || patient_module=harness_rl.c7_patient
    exec python -m "${patient_module}" \
        "${model_override_args[@]}" "${scheduler_args[@]}" \
        --model-path "${PATIENT_MODEL}" \
        --served-model-name "${PATIENT_SERVED_NAME}" \
        --tp "${PATIENT_TP}" --dp "${PATIENT_DP}" \
        --host 0.0.0.0 --port "${PATIENT_PORT}" \
        --attention-backend triton --sampling-backend pytorch \
        "${patient_graph_args[@]}" --mem-fraction-static "${PATIENT_MEM_FRACTION:-0.85}" \
        2>&1 | tee "${plog}"
}

# =============================================================================
# TRAIN WORKER role — join the head's Ray cluster, then block.
# =============================================================================
run_train_worker() {
    local myrank myip head_ip; myrank="$(resolve_rank)"; myip="$(resolve_host_ip)"; head_ip="$(head_addr)"
    [ -n "$head_ip" ] || die "cannot resolve head address (MASTER_ADDR)"
    log "role=train-worker (rank=${myrank:-?} ip=${myip}) — joining Ray head ${head_ip}:${GCS_PORT}"
    need_rdv && rdv_write "$myrank" "$myip"
    ray stop --force 2>/dev/null || true; pkill -9 sglang 2>/dev/null || true; sleep 2

    local i
    for i in $(seq 1 120); do
        timeout 2 bash -c "</dev/tcp/${head_ip}/${GCS_PORT}" 2>/dev/null && { log "head GCS reachable (attempt ${i})"; break; }
        [ "$i" -eq 120 ] && die "head GCS ${head_ip}:${GCS_PORT} unreachable after 10min"
        sleep 5
    done
    local joined=0
    for i in $(seq 1 30); do
        ray stop --force >/dev/null 2>&1 || true
        if ray start --address="${head_ip}:${GCS_PORT}" --num-gpus "${NUM_GPUS}" \
               --node-ip-address "${myip}" --disable-usage-stats \
               --dashboard-host=0.0.0.0 --dashboard-port="${DASHBOARD_PORT}"; then
            joined=1; log "joined Ray cluster (attempt ${i})"; break
        fi
        log "ray start failed (attempt ${i}), retrying in 5s"; sleep 5
    done
    [ "$joined" -eq 1 ] || die "worker failed to join Ray after 30 attempts"
    log "train-worker ready; blocking (training runs on head). Ctrl-C to leave."
    sleep inf
}

# =============================================================================
# TRAIN HEAD role — Ray head, wait for N_TRAIN nodes + patient health, delegate.
# =============================================================================
build_patient_endpoints() {  # $1=head_start_epoch ; echoes CSV of http://ip:port/v1
    local eps="" ep r ip
    local -a ips; read -ra ips <<< "$(resolve_node_ips)"
    if [ "${#ips[@]}" -gt 0 ]; then            # BML: slice patient ranks out of the node-IP list
        for r in $(seq "$N_TRAIN" "$(( N_TRAIN + N_PATIENT - 1 ))"); do
            ip="${ips[$r]:-}"; [ -n "$ip" ] || die "node-IP list has no rank ${r} (len=${#ips[@]}); check N_TRAIN/N_PATIENT vs replica count"
            log "patient rank ${r} -> ${ip} (from platform endpoint list)"
            eps="${eps:+${eps},}http://${ip}:${PATIENT_PORT}/v1"
        done
    elif [ -n "$(resolve_rank)" ]; then        # rank mode w/o IP list: PFS rendezvous
        for r in $(seq "$N_TRAIN" "$(( N_TRAIN + N_PATIENT - 1 ))"); do
            log "resolving patient rank ${r} via rendezvous ${RDV_DIR}/rank_${r}.ip ..."
            ip="$(rdv_read_ip "$r" "$1")"
            [ -n "$ip" ] || die "patient rank ${r} did not publish its IP (rendezvous timeout)"
            log "patient rank ${r} -> ${ip}"
            eps="${eps:+${eps},}http://${ip}:${PATIENT_PORT}/v1"
        done
    else                                        # manual mode: static list
        for ep in "${PATIENT_NODES[@]}"; do eps="${eps:+${eps},}http://${ep}:${PATIENT_PORT}/v1"; done
    fi
    if [ "${HARNESS_C7:-0}" = 1 ]; then
        python -m harness_rl.c7_patient endpoints "$eps"
    else
        echo "$eps"
    fi
}

build_emotion_endpoints() {  # $1=head_start_epoch ; echoes CSV
    local eps="" ep r ip start="$(( N_TRAIN + N_PATIENT ))"
    local -a ips; read -ra ips <<< "$(resolve_node_ips)"
    if [ "${#ips[@]}" -gt 0 ]; then
        for r in $(seq "$start" "$(( start + N_EMOTION - 1 ))"); do
            ip="${ips[$r]:-}"; [ -n "$ip" ] || die "node-IP list has no emotion rank ${r} (len=${#ips[@]}); check 6+2+1 layout"
            log "emotion rank ${r} -> ${ip} (from platform endpoint list)"
            eps="${eps:+${eps},}http://${ip}:${EMOTION_PORT}/v1"
        done
    elif [ -n "$(resolve_rank)" ]; then
        for r in $(seq "$start" "$(( start + N_EMOTION - 1 ))"); do
            log "resolving emotion rank ${r} via rendezvous ${RDV_DIR}/rank_${r}.ip ..."
            ip="$(rdv_read_ip "$r" "$1")"
            [ -n "$ip" ] || die "emotion rank ${r} did not publish its IP"
            eps="${eps:+${eps},}http://${ip}:${EMOTION_PORT}/v1"
        done
    else
        [ "${#EMOTION_NODES[@]}" -gt 0 ] || die "manual mode needs EMOTION_NODES for N_EMOTION=${N_EMOTION}"
        for ep in "${EMOTION_NODES[@]}"; do eps="${eps:+${eps},}http://${ep}:${EMOTION_PORT}/v1"; done
    fi
    echo "$eps"
}

wait_patient_health() {  # $@ = endpoints CSV
    local ep host
    IFS=',' read -ra _eps <<< "$1"
    for ep in "${_eps[@]}"; do
        host=$(echo "$ep" | sed -E 's#https?://([^/:]+).*#\1#')
        log "waiting for patient server ${ep}/models ..."
        local i
        for i in $(seq 1 180); do   # up to 30 min (model load + JIT)
            if curl -s --max-time 3 --noproxy '*' "${ep}/models" | grep -q "${PATIENT_SERVED_NAME}"; then
                log "patient ${host} healthy (attempt ${i})"; break
            fi
            [ "$i" -eq 180 ] && die "patient ${ep} not healthy after 30min"
            sleep 10
        done
    done
}

wait_emotion_health() {
    local ep host i
    IFS=',' read -ra _eps <<< "$1"
    for ep in "${_eps[@]}"; do
        host=$(echo "$ep" | sed -E 's#https?://([^/:]+).*#\1#')
        log "waiting for emotion server ${ep}/models ..."
        for i in $(seq 1 180); do
            if curl -s --max-time 3 --noproxy '*' "${ep}/models" | grep -q "${EMOTION_SERVED_NAME}"; then
                log "emotion ${host} healthy (attempt ${i})"; break
            fi
            [ "$i" -eq 180 ] && die "emotion ${ep} not healthy after 30min"
            sleep 10
        done
    done
}

run_train_head() {
    local myip head_start; myip="$(resolve_host_ip)"; head_start="$(date +%s)"
    log "role=train-head (ip=${myip}) — starting Ray head; expecting ${N_TRAIN} train nodes / $(( N_TRAIN * NUM_GPUS )) GPU"
    need_rdv && rdv_write "0" "$myip"
    ray stop --force 2>/dev/null || true; pkill -9 sglang 2>/dev/null || true; sleep 3

    ray start --head --node-ip-address "${myip}" --num-gpus "${NUM_GPUS}" \
        --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port="${DASHBOARD_PORT}"
    sleep 5

    local i gpu dev
    for i in $(seq 1 240); do
        gpu=$(ray status 2>/dev/null | grep -oP '(?<=/)\d+\.\d+(?=\s*GPU)' | head -n1 | awk '{print int($1)}')
        dev=$(( ${gpu:-0} / NUM_GPUS ))
        log "ray: ${dev}/${N_TRAIN} train nodes joined (${gpu:-0} GPU)"
        [ "$dev" -ge "$N_TRAIN" ] && { log "Ray cluster ready: ${gpu} GPU"; break; }
        [ "$i" -eq 240 ] && die "only ${dev}/${N_TRAIN} train nodes joined after 20min"
        sleep 5
    done

    # patient servers must be up BEFORE rollout, else the env reset before the
    # first policy call fails -> zero-IR -> global restart (fix #15).
    # N_PATIENT=0(2026-08-17 拓扑):患者/judge/提取器全走千帆 API,无本地服务,
    # 整段发现+健康检查跳过(PATIENT_NODES 为空时 bash 的 :- 默认值会顶回旧列表,
    # 不能靠空列表自然短路)。
    local eps="" emotion_eps=""
    if [ "${N_PATIENT:-0}" -gt 0 ]; then
        eps="$(build_patient_endpoints "$head_start")"
        wait_patient_health "$eps"
    else
        log "N_PATIENT=0 — 患者/judge 走千帆 API,跳过本地服务发现与健康检查"
    fi
    if [ "${HARNESS_EMOTION_EXTRACTOR_MODE}" = dedicated ]; then
        [ "${N_EMOTION:-0}" -gt 0 ] || die "dedicated mode requires N_EMOTION > 0"
        emotion_eps="$(build_emotion_endpoints "$head_start")"
        wait_emotion_health "$emotion_eps"
    elif [ "${N_EMOTION:-0}" -ne 0 ]; then
        die "shared mode requires N_EMOTION=0"
    fi

    export RAY_SUBMIT_ADDRESS="http://127.0.0.1:${DASHBOARD_PORT}"
    export NUM_GPUS_TOTAL="$(( N_TRAIN * NUM_GPUS ))"
    export PATIENT_ENDPOINTS="${eps}"
    # r13: these SGLang nodes serve the patient AND the rubric/skill judge AND
    # the hidden-state extractor. Default the judge endpoints to the same list
    # so the two can never drift apart — before r13 they were two independent
    # env vars pointing at the same servers by hand.
    export HARNESS_JUDGE_ENDPOINTS="${HARNESS_JUDGE_ENDPOINTS:-${eps}}"
    export HARNESS_EMOTION_EXTRACTOR_ENDPOINTS="${HARNESS_EMOTION_EXTRACTOR_ENDPOINTS:-${emotion_eps}}"
    export HARNESS_EMOTION_EXTRACTOR_MODEL="${HARNESS_EMOTION_EXTRACTOR_MODEL:-${EMOTION_SERVED_NAME}}"
    export EXP_HOME
    log "delegating to ${RUN_SCRIPT}"
    log "  RESUME=${RESUME} NUM_ROLLOUT=${NUM_ROLLOUT} NUM_GPUS_TOTAL=${NUM_GPUS_TOTAL} SAVE_INTERVAL=${SAVE_INTERVAL}"
    log "  SFT_CKPT(fresh base)=${SFT_CKPT}"
    log "  RUBRICS=${HARNESS_RUBRICS}"
    log "  EXP_HOME(save)=${EXP_HOME}"
    log "  PATIENT_ENDPOINTS=${PATIENT_ENDPOINTS}"
    log "  EMOTION_EXTRACTOR_MODE=${HARNESS_EMOTION_EXTRACTOR_MODE} endpoints=${HARNESS_EMOTION_EXTRACTOR_ENDPOINTS:-<shared>} model=${HARNESS_EMOTION_EXTRACTOR_MODEL}"
    log "  REWARD_MODE=${HARNESS_REWARD_MODE} judge=${HARNESS_JUDGE_MODEL} w_r=${HARNESS_RUBRIC_WEIGHT} topk=${HARNESS_SKILL_JUDGE_TOPK} recall@${HARNESS_SKILL_RECALL_AT}"
    log "  LR=${LR} EVAL_INTERVAL=${EVAL_INTERVAL} PREPARE_POOL=${AGENTIC_PREPARE_POOL_SIZE} JUDGE_WORKERS=${HARNESS_JUDGE_WORKERS}"
    [ -f "${RUN_SCRIPT}" ] || die "training script missing: ${RUN_SCRIPT}"
    exec bash "${RUN_SCRIPT}"
}

# =============================================================================
# LAUNCH_PROBE=1 — dump what the platform injected + what we resolved, then exit.
# Run this ONCE as the 执行命令 for a first cloud bring-up to confirm rank/role/IPs
# BEFORE committing to a real training run. No conda / no GPU touched.
# =============================================================================
probe() {
    local emotion_layout="disabled"
    if [ "${N_EMOTION}" -gt 0 ]; then
        emotion_layout="ranks $((N_TRAIN+N_PATIENT))..$((N_TRAIN+N_PATIENT+N_EMOTION-1))"
    fi
    echo "=== LAUNCH PROBE (no training started) ==="
    echo "hostname   : $(hostname) / $(hostname -I 2>/dev/null)"
    echo "rank       : '$(resolve_rank)'   world: '$(resolve_world)'"
    echo "host_ip    : '$(resolve_host_ip)'"
    echo "head_addr  : '$(head_addr)'"
    echo "node_ips   : '$(resolve_node_ips)'"
    echo "layout     : N_TRAIN=${N_TRAIN} (ranks 0..$((N_TRAIN-1)), head=0)  N_PATIENT=${N_PATIENT} (ranks ${N_TRAIN}..$((N_TRAIN+N_PATIENT-1)))  N_EMOTION=${N_EMOTION} (${emotion_layout})"
    echo "role(here) : '$(detect_role 2>&1 || true)'"
    echo "--- injected env (PADDLE_* / RANK / WORLD / MASTER / POD_ / *ENDPOINT*) ---"
    env | grep -Ei 'PADDLE|(^|_)RANK|WORLD|MASTER|(^|_)POD_|NNODES|TRAINER|ENDPOINT|EDL_' | sort || true
    echo "=== end probe ==="
}

main() {
    if [ -n "${LAUNCH_PROBE:-}" ]; then probe; exit 0; fi
    ensure_conda
    activate_env
    local role; role="$(detect_role)"
    log "resolved role=${role} (rank='$(resolve_rank)' master='$(resolve_master)' host_ip='$(resolve_host_ip)')"
    case "${role}" in
        emotion)      run_emotion ;;
        patient)      run_patient ;;
        train-head)   run_train_head ;;
        train-worker) run_train_worker ;;
        *) die "unknown ROLE='${role}' (emotion|patient|train-head|train-worker)" ;;
    esac
}
main "$@"
