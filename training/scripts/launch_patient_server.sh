#!/bin/bash
# Launch a shared offline patient-sim SGLang server (Qwen3.5-9B, dp=8) on this node.
set -e
RELAX_ENV=/workspace/relax_env/relax
SP=$RELAX_ENV/lib/python3.12/site-packages
export PATH=$RELAX_ENV/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH="$SP/torch/lib:$SP/nvidia/nccl/lib:$SP/nvidia/cudnn/lib:$SP/nvidia/cublas/lib:$SP/nvidia/nvshmem/lib:$RELAX_ENV/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
export CUDA_HOME=$RELAX_ENV
# sglang JIT kernels link -lcudart via ld search path; without this the build
# dies with "cannot find -lcudart" and takes the server down (seen 2026-07-21)
export LIBRARY_PATH="$RELAX_ENV/targets/x86_64-linux/lib:$RELAX_ENV/lib"
export no_proxy='*' NO_PROXY='*'
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
pkill -f '[s]glang.launch_server' 2>/dev/null || true
sleep 2
nohup $RELAX_ENV/bin/python -m sglang.launch_server \
  --model-path /workspace/models/Qwen3.5-9B \
  --served-model-name qwen3.5-9b \
  --tp 1 --dp 8 --host 0.0.0.0 --port 30001 \
  --attention-backend triton --sampling-backend pytorch \
  --disable-cuda-graph --mem-fraction-static 0.85 \
  > /root/sglang_patient.log 2>&1 &
echo "launched on $(hostname -I | awk '{print $1}')"
