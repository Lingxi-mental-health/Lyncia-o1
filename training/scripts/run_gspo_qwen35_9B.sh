#!/bin/bash
# GSPO smoke: Qwen3.5-9B policy + agentic counseling episodes (WP4).
# Based on Relax scripts/training/text/run-qwen3-4B-8xgpu.sh (colocate template,
# flags verified against relax/utils/arguments.py 2026-07-19) +
# examples/deepeyes_agentic/* (agentic wiring) + examples/algorithms/README.md (GSPO).
#
# Prereqs:
#   1. Ray head on server-1 (verified running, 10 nodes).
#   2. Prompt data: python bin/build_prompts.py   -> artifacts/prompts_rft.jsonl
#   3. offline patient servers running (scripts/launch_patient_server.sh on 4 detached nodes)
set -e
set -o pipefail

# A source/path probe exits before dotenv, Ray, CUDA or cluster commands.
source "$(dirname "${BASH_SOURCE[0]}")/workspace_launch_binding.sh"
if [[ "${COUNSELOR_LAUNCH_PROBE:-0}" == "1" ]]; then
    exit 0
fi

now=$(date "+%Y-%m-%d-%H:%M:%S")

RELAX_DIR="${RELAX_DIR:-/workspace/Lyncia-o1/training/third_party/Relax}"
HARNESS_DIR="${HARNESS_DIR:-/workspace/Lyncia-o1/training}"
MODEL_DIR="${MODEL_DIR:-/workspace/models}"
EXP_HOME=${EXP_HOME:-${HARNESS_DIR}/exp/2026-07-20_gspo-r2-qwen35-9b-sft-base}
EXP_DIR=${EXP_DIR:-${EXP_HOME}}
SFT_CKPT=${SFT_CKPT:-${HARNESS_DIR}/exp/2026-07-20_sft-qwen35-9b-psycheval-fourtag/checkpoints}
source "${HARNESS_DIR}/.env" >/dev/null 2>&1 || true
source "$(dirname "${BASH_SOURCE[0]}")/workspace_launch_binding.sh"
NUM_ROLLOUT="${NUM_ROLLOUT:=50}"

# ── environment: bundled cluster venv (pattern from relax_example_run/run.sh) ─
EXAMPLE_ROOT="${EXAMPLE_ROOT:-/workspace/relax_env}"
RELAX_ENV_PREFIX="${RELAX_ENV_PREFIX:-${EXAMPLE_ROOT}/relax}"
AGENT_PY="${RELAX_ENV_PREFIX}/bin/python"
export RELAX="${RELAX_DIR}"
export MEGATRON="${EXAMPLE_ROOT}/Megatron-LM"
export PATH="${RELAX_ENV_PREFIX}/bin:${PATH}"
export CUDA_HOME="${RELAX_ENV_PREFIX}"
export PYTHONPATH="${RELAX}:${MEGATRON}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
_SP="${RELAX_ENV_PREFIX}/lib/python3.12/site-packages"
# order matches the proven relax_example_run/run.sh recipe; MUST keep the
# inherited tail — it holds the container's real libcuda (driver API); the
# ldconfig default is a stale 510 driver that breaks cudart 12.8 (fix #10)
export LD_LIBRARY_PATH="${_SP}/torch/lib:${_SP}/nvidia/nccl/lib:${_SP}/nvidia/cudnn/lib:${_SP}/nvidia/cublas/lib:${_SP}/nvidia/nvshmem/lib:${RELAX_ENV_PREFIX}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
# keep the Anthropic-only proxy tunnel out of the cluster/NCCL data path
export no_proxy="*"
export NO_PROXY="*"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || echo 0)
[ "$NVLINK_COUNT" -gt 0 ] && HAS_NVLINK=1 || HAS_NVLINK=0

RAY_SUBMIT_ADDRESS="${RAY_SUBMIT_ADDRESS:-http://127.0.0.1:8265}"
unset RAY_ADDRESS
ray status >/dev/null 2>&1 || { echo "ERROR: Ray cluster unreachable"; exit 1; }

# ── fix #13: single-launch discipline ────────────────────────────────────────
# Ray Serve deployments are DETACHED: a stopped job leaves its stack running
# (orphan can even keep training), and a second submission ray.kill-races it in
# the shared serve namespace — both die. Enforce: refuse if a relax job is
# RUNNING; take a lockfile against concurrent launcher sessions; then clear
# leftover serve apps from stopped jobs.
LOCK="${HARNESS_DIR}/artifacts/LAUNCH_LOCK"
if [ -f "$LOCK" ] && [ $(( $(date +%s) - $(stat -c %Y "$LOCK") )) -lt 900 ]; then
    echo "ERROR: launch lock held ($(cat "$LOCK")); another session is launching. Remove $LOCK to override."; exit 1
fi
echo "$$ $(date '+%F %T') $(whoami)@$(hostname)" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
if ray job list 2>/dev/null | grep -q 'JobStatus.RUNNING'; then
    echo "ERROR: a Ray job is already RUNNING — stop it first (ray job stop <id>)."; exit 1
fi
serve shutdown -y 2>/dev/null || true
sleep 5

# reserve sglang ports (idempotent); deliberately NOT running kill_for_ray.sh —
# it kills every python on every node (incl. unrelated background jobs)
python3 "${RELAX}/scripts/tools/run_on_each_ray_node.py" --timeout 30 \
  "sysctl -w net.ipv4.ip_local_reserved_ports=15000-20000,30000-32768" 2>/dev/null || true

export RELAX_ENTRYPOINT_MODE=manual
source "${RELAX_DIR}/scripts/models/qwen35-9B.sh"   # -> MODEL_ARGS

# RESUME=1: continue RL from EXP_HOME/checkpoints (optimizer state intact);
# default: initialize fresh from the SFT checkpoint (finetune mode)
if [ "${RESUME:-0}" = "1" ]; then
# weights-only resume: scheduler state is tied to num_rollout, so extending
# the run trips OptimizerParamScheduler asserts — reload weights, fresh optim
CKPT_ARGS=(
   --hf-checkpoint ${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.5-9B}/
   --ref-load ${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.5-9B}/
   --megatron-to-hf-mode bridge
   --load ${LOAD_CKPT:-${EXP_HOME}/checkpoints}/
   --finetune
   --no-load-optim
   --no-load-rng
   --save ${EXP_HOME}/checkpoints/
   --save-interval 5
)
else
CKPT_ARGS=(
   --hf-checkpoint ${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.5-9B}/
   --ref-load ${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.5-9B}/
   --megatron-to-hf-mode bridge
   --load ${SFT_CKPT}/
   --finetune
   --no-load-optim
   --no-load-rng
   --save ${EXP_HOME}/checkpoints/
   --save-interval 5
)
fi

ROLLOUT_ARGS=(
   --prompt-data ${PROMPT_DATA:-${HARNESS_DIR}/artifacts/prompts_rft.jsonl}
   --input-key messages
   --metadata-key metadata
   --rollout-shuffle

   --num-rollout ${NUM_ROLLOUT}
   --rollout-batch-size 24
   --n-samples-per-prompt 4            # GSPO group size
   --rollout-max-response-len 4096
   --rollout-temperature 1

   --global-batch-size 96
   --balance-data
   --use-fault-tolerance
)

AGENTIC_ARGS=(
   --use-agentic-rollout
   --agentic-prepare-pool-size 0   # no pre-warming: agents spawn at rollout admission
                                   # (prepare-gate held sessions kept dying -> group churn)
   --agent-cwd "${HARNESS_DIR}"
   --agent-command "${AGENT_PY} -m harness_rl.agent.relax_app"
   # ALL pairs on ONE --agent-env flag: it is nargs="+" with a STORE action, so
   # repeating the flag keeps only the last (drops HARNESS_PATIENT_ENDPOINTS ->
   # agent uses config.py default IPs -> APIConnectionError -> reward 0). Fix #19.
   --agent-env
      "HARNESS_USE_LOCAL_PATIENT=1"
      "HARNESS_PATIENT_ENDPOINTS=${PATIENT_ENDPOINTS:?set PATIENT_ENDPOINTS}"
      "HARNESS_MAX_TURNS=6"
      "PYTHONPATH=${HARNESS_DIR}"
   --agent-timeout 3600
)
# Workspace-bound role settings (COUNSELOR_AGENT_ENV) replace the matching defaults above and
# stay on the single --agent-env flag; without them the arguments are unchanged.
counselor_assert_owned  # no unowned HARNESS_* may have arrived since the binding (bound launches only)
_agentic_args=()
while IFS= read -r _arg; do _agentic_args+=("${_arg}"); done < <(counselor_agent_args "${AGENTIC_ARGS[@]}")
AGENTIC_ARGS=("${_agentic_args[@]}")
# Reward comes back via RELAX_OUTPUT_JSON["reward"] (episode_return);
# no --custom-rm-path needed.

EVAL_ARGS=(
   --eval-interval 5
   --eval-prompt-data counseling ${EVAL_PROMPT_DATA:-${HARNESS_DIR}/artifacts/prompts_sample_small.jsonl}
   --n-samples-per-eval-prompt 1
   --eval-max-response-len 4096
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --calculate-per-token-loss
   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
   --log-probs-max-tokens-per-gpu 20480
)

GSPO_ARGS=(
   --advantage-estimator gspo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 8
   --sglang-mem-fraction-static 0.5
   # driver 535 vs flashinfer TVM-FFI: cudaErrorInsufficientDriver in BOTH
   # graph capture (#11) and decode plan (#12) — avoid flashinfer entirely
   # via triton attention; keep cuda graph off until triton path is proven
   --sglang-disable-cuda-graph
   --sglang-attention-backend triton
   # sampling default is ALSO flashinfer — same tvm_ffi crash surface; the
   # proven omni run pairs triton attention with pytorch sampling (run.sh L211)
   --sglang-sampling-backend pytorch
)

LOG_ARGS=(
   --tb-project-name counselor-gspo
   --tb-experiment-name qwen35-9b-gspo-r2-${now}
   --use-wandb
   --wandb-project counselor-harness-rl
   --wandb-group gspo
   --wandb-team ${WANDB_ENTITY:?set WANDB_ENTITY}
   --wandb-key ${WANDB_API_KEY}
   --wandb-dir ${EXP_HOME}/wandb
)

MISC_ARGS=(
   --no-rope-fusion            # Qwen3.5 multi-axis RoPE (validator requirement)
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

mkdir -p "${EXP_DIR}" "${HARNESS_DIR}/log"
cd "${HARNESS_DIR}"
# runtime env mirrors relax_example_run/run.sh (proven on this cluster 80-GPU)
RUNTIME_ENV_JSON="{
\"worker_process_setup_hook\": \"relax.utils.logging_utils.install_asyncio_noise_filter\",
\"env_vars\": {
   \"PYTHONUNBUFFERED\": \"1\",
   \"PYTHONPATH\": \"${RELAX}:${MEGATRON}:${HARNESS_DIR}\",
   \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
   \"RAY_OVERRIDE_JOB_RUNTIME_ENV\": \"1\",
   \"http_proxy\": \"\", \"https_proxy\": \"\", \"HTTP_PROXY\": \"\", \"HTTPS_PROXY\": \"\",
   \"no_proxy\": \"*\", \"NO_PROXY\": \"*\",
   \"OMP_NUM_THREADS\": \"24\",
   \"MKL_NUM_THREADS\": \"24\",
   \"OPENBLAS_NUM_THREADS\": \"24\",
   \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
   \"NVSHMEM_DISABLE_NCCL\": \"1\",
   \"SGLANG_HEALTH_CHECK_TIMEOUT\": \"180\",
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
   -- "${AGENT_PY}" -m relax.entrypoints.train \
   --resource '{"actor": [1, 48], "rollout": [1, 48]}' \
   --max-staleness 0 \
   --num-data-storage-units 1 \
   --colocate \
   --use-health-check \
   --skip-eval-before-train \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${AGENTIC_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${GSPO_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${LOG_ARGS[@]}" \
    "${MISC_ARGS[@]}" 2>&1 | tee "${EXP_HOME}/log/qwen35-9b-gspo-r2-${now}.log"
