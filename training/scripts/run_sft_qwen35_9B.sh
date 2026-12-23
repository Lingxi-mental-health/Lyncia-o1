#!/bin/bash
set +x
# SFT cold-start: Qwen3.5-9B on the PsychEval four-tag seed (WP5 stage 1).
# Template: Relax examples/cot_compression/run_relax_qwen3_4b_thinking_sft_8xGPU.sh
# Env recipe + model args identical to the proven GSPO run (all 18 fixes apply).
set -e
set -o pipefail
now=$(date "+%Y-%m-%d-%H:%M:%S")

HARNESS_DIR="${HARNESS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RELAX_DIR="${RELAX_DIR:-$HARNESS_DIR/.runtime/Relax}"
MODEL_DIR="${MODEL_DIR:-/workspace/models}"
EXP_HOME=${EXP_HOME:-${HARNESS_DIR}/exp/2026-07-20_sft-qwen35-9b-psycheval-fourtag}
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

export RELAX_ENTRYPOINT_MODE=manual
source "${RELAX_DIR}/scripts/models/qwen35-9B.sh"   # -> MODEL_ARGS

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}/Qwen3.5-9B/
   --load ${SAVE_DIR}/
   --save ${SAVE_DIR}/
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --save-interval 200
   --num-epoch ${NUM_EPOCH}
)

SFT_ARGS=(
   --loss-type sft
   --prompt-data ${HARNESS_DIR}/artifacts/sft_qwen35_counselor.train.jsonl
   --input-key messages
   --global-batch-size 480
   --use-dynamic-batch-size
   --max-tokens-per-gpu 16384
   --balance-data
   --sft-prefetch-num-workers 8
   --sft-oversize-strategy truncate_right
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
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
   --no-rope-fusion
)

LOG_ARGS=(
   --tb-project-name counselor-sft
   --tb-experiment-name qwen35-9b-sft-${now}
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
   --recompute-loss-function
   --log-probs-chunk-size 256
   --use-health-check
   --no-save-rng
)

mkdir -p "${SAVE_DIR}" "${HARNESS_DIR}/log"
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
   --resource '{"sft": [1, 0], "actor": [1, 48]}' \
   --max-staleness 1 \
   --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${LOG_ARGS[@]}" \
    "${MISC_ARGS[@]}" 2>&1 | tee "${EXP_HOME}/log/qwen35-9b-sft-${now}.log"
