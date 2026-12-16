#!/bin/bash
set +x
# 多模态(音频) SFT: Qwen3-Omni-30B-A3B-Thinking。
# 与 run_sft_qwen3omni_30B_A3B.sh 同一套集群/并行配方(16xA800, TP4/PP2/EP8),
# 差异只有三处:
#   1. --multimodal-keys '{"audio": "audios"}' —— Relax 从每行顶层 `audios`
#      列读音频文件, 与消息文本中的 <audio> 占位符按出现顺序一一对应;
#   2. 数据由 mm_data_cook 侧产出(本仓不做数据加工), 路径经 PROMPT_DATA 传入,
#      行格式: {"messages": [...], "audios": ["/abs/path.wav", ...]},
#      <audio> 只出现在 user 消息, audios 须是全节点可读的绝对路径(NFS);
#   3. 超长样本 skip 而非 truncate_right —— 就地截断会切断 <|audio_pad|>
#      展开区, 导致音频 embedding 数与占位 token 数不匹配(Relax 文档明示
#      truncating multimodal samples may misalign multimodal_train_inputs)。
#
# val 推理走离线路线(不用训练期 predict): Relax 的 SFT+predict+colocate 路径
# 在权重同步(broadcast_and_apply_configs)处崩(config 广播被推迟到首个
# post-sleep 的 update_weights),故本脚本纯 Megatron 训练、不拉 SGLang;靠
# --save-hf 每次保存额外产出 HF checkpoint, 训练结束后自动遍历各 checkpoint
# 用 bin/eval_checkpoints_offline.py 数据并行离线生成 val 补全。
#
# SAVE_INTERVAL 默认 41 = 一个 epoch(num_rollout_per_epoch=41), 2 epoch 存 2 个点。
set -e
set -o pipefail
now=$(date "+%Y-%m-%d-%H:%M:%S")

# 仓库自身位置从脚本路径推导(可被环境变量覆盖),支持从任意 checkout 运行
HARNESS_DIR="${HARNESS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RELAX_DIR="${RELAX_DIR:-$HARNESS_DIR/.runtime/Relax}"
MODEL_DIR="${MODEL_DIR:-/workspace/models}"
# HF checkpoint 可整体覆盖:新版 sgl-router(Rust)要求现成 tokenizer.json,
# 原始模型目录只有 vocab.json+merges.txt(慢速原料,Python 侧能现场构建,
# router 不能)。/workspace/models 下有 symlink+补 tokenizer.json 的副本
HF_CKPT="${HF_CKPT:-${MODEL_DIR}/Qwen3-Omni-30B-A3B-Thinking}"
# 冻结阶梯配置(对照实验,每级只动一个变量):
#   A = 全参数放开(基线)
#   B = A + 冻音频塔/视觉塔/视觉投影(音频→LM 投影保持放开)
#   C = B + 冻 MoE router(走 relax_patches 的 HARNESS_FREEZE_MOE_ROUTER,
#       provider 在 DDP/optimizer 构建前调 model.freeze(),时机有保证)
FREEZE_CFG="${FREEZE_CFG:-A}"
FREEZE_ARGS=()
FREEZE_ROUTER=0
case "${FREEZE_CFG}" in
  A) ;;
  B) FREEZE_ARGS+=(--freeze-audio-model --freeze-vision-model --freeze-vision-projection) ;;
  C) FREEZE_ARGS+=(--freeze-audio-model --freeze-vision-model --freeze-vision-projection)
     FREEZE_ROUTER=1 ;;
  *) echo "ERROR: FREEZE_CFG 只能是 A/B/C, got: ${FREEZE_CFG}" >&2; exit 1 ;;
esac

# think 版默认目录(2026-07-28 preserve_thinking 修复后);修复前的无 think
# 产物保留在 exp/sweep_lr*/ 作对比
EXP_HOME=${EXP_HOME:-${HARNESS_DIR}/exp/2026-07-28_sft-qwen3omni-30b-mm-audio-think-cfg${FREEZE_CFG}}
SAVE_DIR=${SAVE_DIR:-${EXP_HOME}/checkpoints}
NUM_EPOCH="${NUM_EPOCH:=2}"
PROMPT_DATA="${PROMPT_DATA:-${HARNESS_DIR}/artifacts/mm_sft/train.jsonl}"
VAL_DATA="${VAL_DATA:-$(dirname "${PROMPT_DATA}")/val.jsonl}"
SAVE_INTERVAL="${SAVE_INTERVAL:-41}"            # 一个 epoch 一存
HF_SAVE="${HF_SAVE:-${EXP_HOME}/hf/step_{rollout_id}}"  # --save-hf 模板,产出离线推理用 HF ckpt
EVAL_AFTER_TRAIN="${EVAL_AFTER_TRAIN:-1}"       # 训练结束自动逐 ckpt 离线 val 推理
# wandb credentials (.env: WANDB_API_KEY / WANDB_ENTITY / WANDB_MODE)
set +x; source "${HARNESS_DIR}/.env" >/dev/null 2>&1 || true

[ -f "${PROMPT_DATA}" ] || { echo "ERROR: PROMPT_DATA not found: ${PROMPT_DATA}" >&2; exit 1; }
[ -f "${VAL_DATA}" ] || { echo "ERROR: VAL_DATA not found: ${VAL_DATA}" >&2; exit 1; }

EXAMPLE_ROOT="${EXAMPLE_ROOT:-/workspace/relax_env}"
RELAX_ENV_PREFIX="${RELAX_ENV_PREFIX:-${EXAMPLE_ROOT}/relax}"
DRIVER_PY="${RELAX_ENV_PREFIX}/bin/python"
export RELAX="${RELAX_DIR}"
export MEGATRON="${MEGATRON:-${EXAMPLE_ROOT}/Megatron-LM}"
export PATH="${RELAX_ENV_PREFIX}/bin:${PATH}"
export CUDA_HOME="${RELAX_ENV_PREFIX}"
export PYTHONPATH="${RELAX}:${MEGATRON}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
_SP=$("${RELAX_ENV_PREFIX}/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="${_SP}/torch/lib:${_SP}/nvidia/nccl/lib:${_SP}/nvidia/cudnn/lib:${_SP}/nvidia/cublas/lib:${_SP}/nvidia/nvshmem/lib:${RELAX_ENV_PREFIX}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export no_proxy="*"; export NO_PROXY="*"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || echo 0)
[ "$NVLINK_COUNT" -gt 0 ] && HAS_NVLINK=1 || HAS_NVLINK=0

RAY_SUBMIT_ADDRESS="${RAY_SUBMIT_ADDRESS:-http://127.0.0.1:8265}"
unset RAY_ADDRESS
ray status >/dev/null 2>&1 || { echo "ERROR: Ray cluster unreachable"; exit 1; }

# MASTER_ADDR for cross-node NCCL (pattern from relax_example_run/run.sh)
MASTER_ADDR=$(ray list nodes --format json 2>/dev/null | python3 -c "
import json,sys
ns=json.load(sys.stdin)
ns=[n for n in ns if n.get('state')=='ALIVE' and (n.get('resources_total',{}).get('GPU',0) or 0)>0]
ns.sort(key=lambda n: not n.get('is_head_node'))
print(ns[0]['node_ip'] if ns else '')
")
[ -z "$MASTER_ADDR" ] && { echo 'ERROR: cannot resolve MASTER_ADDR from Ray' >&2; exit 1; }
export MASTER_ADDR

export RELAX_ENTRYPOINT_MODE=manual
source "${RELAX_DIR}/scripts/models/qwen3-omni-30B-A3B.sh"   # -> MODEL_ARGS

# INIT_FROM=<prev-ckpt-dir>: warm-restart continuation (weights-only, fresh
# optimizer/cosine — scheduler state is tied to total steps, cf. GSPO RESUME)
if [ -n "${INIT_FROM:-}" ]; then
CKPT_ARGS=(
   --hf-checkpoint ${HF_CKPT}/
   --load ${INIT_FROM}/
   --finetune
   --no-load-optim
   --no-load-rng
   --save ${SAVE_DIR}/
   --save-hf "${HF_SAVE}"
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --save-interval ${SAVE_INTERVAL}
   --num-epoch ${NUM_EPOCH}
)
else
CKPT_ARGS=(
   --hf-checkpoint ${HF_CKPT}/
   --load ${SAVE_DIR}/
   --save ${SAVE_DIR}/
   --save-hf "${HF_SAVE}"
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --save-interval ${SAVE_INTERVAL}
   --num-epoch ${NUM_EPOCH}
)
fi

SFT_ARGS=(
   --loss-type sft
   --prompt-data ${PROMPT_DATA}
   --input-key messages
   --multimodal-keys '{"audio": "audios"}'
   # 必须显式保留 think:--multimodal-keys 使 build_messages 把所有行(含纯文本)
   # 的 content 转成 content-list,而 Qwen 模板"找最后一个 user 提问"只认字符串
   # content,找不到 → 末条 assistant 被当历史轮、<think> 被模板剥掉 → 1.1 万条
   # 思维链从未进过监督(首轮 LR 扫描即如此)。preserve_thinking 走 Relax
   # qwen_chat_template_patch 的后门 gate,对所有 assistant 轮保留 think。
   --apply-chat-template-kwargs '{"preserve_thinking": true}'
   --global-batch-size 480
   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
   --balance-data
   --sft-prefetch-num-workers 8
   --sft-oversize-strategy skip
   # save 点上 --save-hf 的 bridge 导出(收集 60GB 权重+写 NFS)可能远超默认
   # 30min TQ 超时;producer 等待期间误判 consumer 死亡会杀掉整个训练
   --sft-tq-timeout-minutes 120
)

# parallelism = proven omni recipe (TP4 x PP2 model parallel, EP8/ETP1) -> DP2
PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --data-parallel-sharding-strategy optim
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr ${LR:-2e-5}
   --min-lr ${MIN_LR:-1e-6}
   --lr-decay-style cosine
   --lr-warmup-fraction 0.03
   --weight-decay 0.0
   --adam-beta1 0.9
   --adam-beta2 0.999
   --adam-eps 1e-8
   --clip-grad 1.0
   --use-precision-aware-optimizer
   --no-rope-fusion
)

LOG_ARGS=(
   --tb-project-name counselor-sft
   --tb-experiment-name qwen3omni-30b-sft-mm-think-cfg${FREEZE_CFG}-lr${LR:-2e-5}-${now}
   --use-wandb
   --wandb-project counselor-harness-rl
   --wandb-group sft-mm-think
   --wandb-team ${WANDB_ENTITY:?set WANDB_ENTITY}
   --wandb-dir ${EXP_HOME}/wandb
)

MISC_ARGS=(
   --bf16
   --attention-backend flash
   --cross-entropy-fusion-impl te
   --log-interval 10
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --recompute-loss-function
   --log-probs-chunk-size 256
   --use-health-check
   --no-save-rng
)

mkdir -p "${SAVE_DIR}" "${EXP_HOME}/log" "${HARNESS_DIR}/log"
RUNTIME_ENV_JSON="{
\"worker_process_setup_hook\": \"harness_rl.relax_patches.install\",
\"env_vars\": {
   ${HARNESS_LOSS_EXCLUDE_TOKEN_IDS:+\"HARNESS_LOSS_EXCLUDE_TOKEN_IDS\": \"${HARNESS_LOSS_EXCLUDE_TOKEN_IDS}\",}
   ${HARNESS_RL_LOSS_EXCLUDE_TOKEN_IDS+\"HARNESS_RL_LOSS_EXCLUDE_TOKEN_IDS\": \"${HARNESS_RL_LOSS_EXCLUDE_TOKEN_IDS}\",}
   ${HARNESS_SFT_LOSS_EXCLUDE_TOKEN_IDS+\"HARNESS_SFT_LOSS_EXCLUDE_TOKEN_IDS\": \"${HARNESS_SFT_LOSS_EXCLUDE_TOKEN_IDS}\",}
   ${HARNESS_LOSS_EXCLUDE_TOKENIZER:+\"HARNESS_LOSS_EXCLUDE_TOKENIZER\": \"${HARNESS_LOSS_EXCLUDE_TOKENIZER}\",}
   ${HARNESS_LOSS_EXCLUDE_MIN_ID:+\"HARNESS_LOSS_EXCLUDE_MIN_ID\": \"${HARNESS_LOSS_EXCLUDE_MIN_ID}\",}
   \"PYTHONUNBUFFERED\": \"1\",
   \"PYTHONPATH\": \"${RELAX}:${MEGATRON}:${HARNESS_DIR}\",
   \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
   \"RAY_OVERRIDE_JOB_RUNTIME_ENV\": \"1\",
   \"http_proxy\": \"\", \"https_proxy\": \"\", \"HTTP_PROXY\": \"\", \"HTTPS_PROXY\": \"\",
   \"no_proxy\": \"*\", \"NO_PROXY\": \"*\",
   \"OMP_NUM_THREADS\": \"24\", \"MKL_NUM_THREADS\": \"24\", \"OPENBLAS_NUM_THREADS\": \"24\",
   \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
   \"MASTER_ADDR\": \"${MASTER_ADDR}\",
   \"NVSHMEM_DISABLE_NCCL\": \"1\",
   \"HARNESS_FREEZE_MOE_ROUTER\": \"${FREEZE_ROUTER}\",
   \"NVTE_USE_CUTLASS_GROUPED_GEMM\": \"1\",
   \"CUDA_HOME\": \"${RELAX_ENV_PREFIX}\",
   \"CUDA_PATH\": \"${RELAX_ENV_PREFIX}\",
   \"PATH\": \"${RELAX_ENV_PREFIX}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\",
   \"TORCH_CUDA_ARCH_LIST\": \"8.0\",
   \"LIBRARY_PATH\": \"${RELAX_ENV_PREFIX}/targets/x86_64-linux/lib:${RELAX_ENV_PREFIX}/lib\",
   \"LD_LIBRARY_PATH\": \"${LD_LIBRARY_PATH}\"
}
}"
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_SUBMIT_ADDRESS}" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- "${DRIVER_PY}" -m relax.entrypoints.train \
   --resource '{"sft": [1, 0], "actor": [1, 16]}' \
   --max-staleness 1 \
   --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${FREEZE_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${LOG_ARGS[@]}" \
    "${MISC_ARGS[@]}" 2>&1 | tee "${EXP_HOME}/log/qwen3omni-30b-sft-mm-think-cfg${FREEZE_CFG}-${now}.log"

# ---- 训练结束: 逐 HF checkpoint 离线 val 推理(8 卡数据并行) ----
# RAY_NO_WAIT 模式下 submit 立即返回、训练未完, 不触发; set -e/pipefail 保证
# 走到这里训练已成功。每个 ckpt 失败只跳过, 不影响其他 ckpt(可事后重跑)。
if [ "${EVAL_AFTER_TRAIN}" = "1" ] && [ -z "${RAY_NO_WAIT:-}" ]; then
   mkdir -p "${EXP_HOME}/predict"
   for d in "${EXP_HOME}"/hf/step_*; do
      [ -d "$d" ] || continue
      step=$(basename "$d" | sed 's/step_//')
      out="${EXP_HOME}/predict/predictions_step_${step}.jsonl"
      echo "[eval] checkpoint ${d} -> ${out}"
      torchrun --nproc_per_node=8 "${HARNESS_DIR}/bin/eval_checkpoints_offline.py" \
         --ckpt "$d" --val "${VAL_DATA}" --processor "${HF_CKPT}" \
         --out "$out" --max-new-tokens 4096 \
         || { echo "[eval] ${d} 失败, 跳过"; continue; }
      cat "${out}".part* > "$out" 2>/dev/null && rm -f "${out}".part*
      echo "[eval] 完成 ${out} ($(wc -l < "$out") 行)"
   done
fi
