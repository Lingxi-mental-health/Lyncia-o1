#!/usr/bin/env bash
set -euo pipefail
output="${1:?Usage: bash bin/launch_empathy_eval_judges.sh OUTPUT_DIR}"
case "$output" in /workspace/*) ;; *) echo 'Output must be under /workspace' >&2; exit 1;; esac
runtime="${EMPATHY_JUDGE_RUNTIME:-/workspace/relax_env/relax}"
model="${EMPATHY_JUDGE_MODEL:-/workspace/models/Qwen3.5-9B}"
while read -r used; do
    if (( ${used// /} > 100 )); then echo 'GPU is occupied; refusing to start judges' >&2; exit 1; fi
done < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
mkdir -p "$output"
export PYTHONDONTWRITEBYTECODE=1
export PATH="$runtime/bin:$PATH" CUDA_HOME="$runtime"
"$runtime/bin/python" "$(dirname "${BASH_SOURCE[0]}")/../harness_rl/util/private_host.py" "${SGLANG_HOST:-127.0.0.1}"
export LD_LIBRARY_PATH="$runtime/lib/python3.12/site-packages/torch/lib:$runtime/lib/python3.12/site-packages/nvidia/nccl/lib:$runtime/lib/python3.12/site-packages/nvidia/cudnn/lib:$runtime/lib/python3.12/site-packages/nvidia/cublas/lib:$runtime/lib:${LD_LIBRARY_PATH:-}"
for gpu in {0..7}; do
    CUDA_VISIBLE_DEVICES="$gpu" nohup "$runtime/bin/python" -m sglang.launch_server \
        --model-path "$model" --served-model-name qwen3.5-9b --tp 1 --dp 1 \
        --host "${SGLANG_HOST:-127.0.0.1}" --port "$((30001+gpu))" --context-length 65536 \
        --attention-backend triton --sampling-backend pytorch --disable-cuda-graph \
        --mem-fraction-static 0.65 --json-model-override-args '{"eos_token_id":[248044,248046]}' \
        > "$output/judge_server_gpu${gpu}.log" 2>&1 < /dev/null &
    echo "$!" > "$output/judge_server_gpu${gpu}.pid"
done
echo 'Started eight judges on GPUs 0..7, ports 30001..30008; check readiness before scoring.'
