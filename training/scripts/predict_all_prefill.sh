#!/usr/bin/env bash
# 带前导 <think> 的全量 val 重推:base + 4 配置 × 5 LR × 2 步点(共 41 组)。
#
# 背景:训练时 Relax 把响应开头的 '<think>\n' 排除在 loss 外(视作骨架,假定
# 推理侧提供),而 Qwen3-Omni 模板推理时不预置,SFT 后模型吐不出开标签。
# eval_checkpoints_offline.py 现默认 --prefill-think,本脚本逐 ckpt 重推,
# 输出文件带 _prefill 后缀,不覆盖旧结果;输出已存在则跳过(可断点续跑)。
#
# 用法(SFT1 上,前台):
#   bash scripts/predict_all_prefill.sh
# Exception REP-3: this operator batch/watch loop deliberately continues after
# failed probes/jobs; each failure is reported by its branch. Owner: trainer.
# Revisit when replacing this historical launcher with structured job results.
set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXP_ROOT="${EXP_ROOT:-${HARNESS_DIR}/exp}"
VAL_DATA="${VAL_DATA:?必须指定 VAL_DATA}"
BASE_CKPT="${BASE_CKPT:?必须指定 BASE_CKPT}"
PROCESSOR="${PROCESSOR:-${BASE_CKPT}}"
TORCHRUN="${TORCHRUN:-torchrun}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
batch_failed=0

run_one() {  # run_one <ckpt_dir> <out_jsonl>
   local ckpt="$1" out="$2"
   if [ -s "$out" ]; then
      echo "[skip] 已存在 ${out}"
      return 0
   fi
   mkdir -p "$(dirname "$out")" || { batch_failed=1; return 1; }
   echo "[eval] ${ckpt} -> ${out}"
   "${TORCHRUN}" --nproc_per_node=8 "${HARNESS_DIR}/bin/eval_checkpoints_offline.py" \
      --ckpt "$ckpt" --val "${VAL_DATA}" --processor "${PROCESSOR}" \
      --out "$out" --max-new-tokens "${MAX_NEW_TOKENS}" --prefill-think \
      || { echo "[eval] ${ckpt} 失败, 跳过"; batch_failed=1; rm -f "${out}".part*; return 1; }
   if cat "${out}".part* > "${out}.tmp" && mv "${out}.tmp" "$out"; then
      rm -f "${out}".part*
   else
      batch_failed=1; rm -f "${out}.tmp"; return 1
   fi
   echo "[eval] 完成 ${out} ($(wc -l < "$out") 行)"
}

# 1) baseline(原版模型)
run_one "${BASE_CKPT}" "${EXP_ROOT}/baseline_qwen3omni_thinking/predict/predictions_base_prefill.jsonl"

# 2) 各 sweep 的全部 HF checkpoint
for exp in "${EXP_ROOT}"/sweep_lr* "${EXP_ROOT}"/sweep_think_cfg*_lr*; do
   [ -d "$exp" ] || continue
   for d in "$exp"/hf/step_*; do
      [ -d "$d" ] || continue
      step=$(basename "$d" | sed 's/step_//')
      run_one "$d" "${exp}/predict/predictions_step_${step}_prefill.jsonl"
   done
done

echo "[done] 全部重推结束"
exit "${batch_failed}"
