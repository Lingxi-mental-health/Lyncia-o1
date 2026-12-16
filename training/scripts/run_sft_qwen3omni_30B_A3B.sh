#!/bin/bash
set +x
# SFT cold-start: Qwen3-Omni-30B-A3B-Thinking on the PsychEval four-tag seed.
# Same技术方案 as run_sft_qwen35_9B.sh; model/parallelism swapped to the proven
# Qwen3-Omni recipe from relax_example_run/run.sh (16xA800, TP4/PP2/EP8,
set -e
set -o pipefail
now=$(date "+%Y-%m-%d-%H:%M:%S")

HARNESS_DIR="${HARNESS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RELAX_DIR="${RELAX_DIR:-$HARNESS_DIR/.runtime/Relax}"
MODEL_DIR="${MODEL_DIR:-/workspace/models}"
EXP_HOME=${EXP_HOME:-${HARNESS_DIR}/exp/2026-07-20_sft-qwen3omni-30b-psycheval-fourtag}
SAVE_DIR=${SAVE_DIR:-${EXP_HOME}/checkpoints}
NUM_EPOCH="${NUM_EPOCH:=2}"
# wandb credentials (.env: WANDB_API_KEY / WANDB_ENTITY / WANDB_MODE)
set +x; source "${HARNESS_DIR}/.env" >/dev/null 2>&1 || true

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
   --hf-checkpoint ${MODEL_DIR}/Qwen3-Omni-30B-A3B-Thinking/
   --load ${INIT_FROM}/
   --finetune
   --no-load-optim
   --no-load-rng
   --save ${SAVE_DIR}/
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --save-interval 100
   --num-epoch ${NUM_EPOCH}
)
else
CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}/Qwen3-Omni-30B-A3B-Thinking/
   --load ${SAVE_DIR}/
   --save ${SAVE_DIR}/
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --save-interval 100
   --num-epoch ${NUM_EPOCH}
)
fi

# r3: SFT_DATA=artifacts/sft_relax_r3.train.jsonl SFT_INPUT_KEY=instruction
# SFT_LABEL_KEY=output (chat template pre-baked into `instruction`, target in
# `output` — build_sft_relax.py). Defaults = r1/r2 behavior, byte-identical.
SFT_ARGS=(
   --loss-type sft
   --prompt-data ${SFT_DATA:-${HARNESS_DIR}/artifacts/sft_qwen35_counselor.train.jsonl}
   --input-key ${SFT_INPUT_KEY:-messages}
   ${SFT_LABEL_KEY:+--label-key ${SFT_LABEL_KEY}}
   --global-batch-size 480
   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
   --balance-data
   --sft-prefetch-num-workers 8
   --sft-oversize-strategy truncate_right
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
   --lr 2e-5
   --min-lr 1e-6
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
   --tb-experiment-name qwen3omni-30b-sft-${now}
   --use-wandb
   --wandb-project counselor-harness-rl
   --wandb-group sft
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
\"worker_process_setup_hook\": \"relax.utils.logging_utils.install_asyncio_noise_filter\",
\"env_vars\": {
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
   --resource "{\"sft\": [1, 0], \"actor\": [1, ${SFT_NUM_GPUS:-16}]}" \
   --max-staleness 1 \
   --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${LOG_ARGS[@]}" \
    "${MISC_ARGS[@]}" 2>&1 | tee "${EXP_HOME}/log/qwen3omni-30b-sft-${now}.log"
