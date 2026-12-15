#!/usr/bin/env bash
# 外部 benchmark 端到端：build（每条 route 一个包）→ 合并成一个 val → 每个 ckpt 推理**一次**
# → 按 route 分别打分出报告。
#
# 为什么合并：30B 模型 8 卡各读 60GB 权重，一次加载 2~5 分钟。按 route 分开跑会把这笔
# 开销乘上 route 数。包里的 case_id 带 `@route` 后缀，所以 cat 到一起也不会串。
# 中断可续（产物已存在就跳过）。
#
# 用法（在有 GPU 的机器上，前台）：
#   BENCH=mmau DATA_ROOT=/data/MMAU bash scripts/run_bench.sh
#   BENCH=mmar DATA_ROOT=/data/MMAR SUBSET=speech_emotion ROUTES="a_mcq b_free" \
#       CKPTS="base=/workspace/models/Qwen3-Omni-30B-A3B-Thinking sft=/path/hf/step_81" \
#       bash scripts/run_bench.sh
#
# 环境变量：
#   BENCH      mmau | mmar（新数据集加了 adapter 后同样可用）
#   DATA_ROOT  数据集根目录（含标注文件与音频）
#   SUBSET     all | emotion | speech | speech_emotion（默认 speech_emotion）
#   ROUTES     空格分隔，默认 "a_mcq b_free b_d1style"
#   CKPTS      空格分隔的 name=path，默认只跑 BASE_CKPT
#   PROCESSOR  分词器/模板来源。**必须对所有 ckpt 用同一个**，否则 prompt 不可比；
#              默认用原始底座（它的模板不预置 <think>，配合 --prefill-think 正好一次）
#   LIMIT      >0 时抽样，先冒烟再全量（强烈建议第一次设 LIMIT=8）
# Exception REP-3: this operator batch/watch loop deliberately continues after
# failed probes/jobs; each failure is reported by its branch. Owner: trainer.
# Revisit when replacing this historical launcher with structured job results.
set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
TORCHRUN="${TORCHRUN:-torchrun}"
BASE_CKPT="${BASE_CKPT:?必须指定 BASE_CKPT}"
# 注意：counselor-e1-think-omni 的 chat template 自己预置了 <think>\n（OpenQwenChat 部署补丁），
# 拿它当 PROCESSOR 再加 --prefill-think 会出双开标签。统一用原始底座的模板。
PROCESSOR="${PROCESSOR:-${BASE_CKPT}}"

BENCH="${BENCH:?必须指定 BENCH，如 mmau/mmar}"
DATA_ROOT="${DATA_ROOT:?必须指定 DATA_ROOT}"
SUBSET="${SUBSET:-speech_emotion}"
ROUTES="${ROUTES:-a_mcq b_free b_d1style}"
CKPTS="${CKPTS:-base=${BASE_CKPT}}"
LIMIT="${LIMIT:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
NPROC="${NPROC:-8}"
OUT_ROOT="${OUT_ROOT:-${HARNESS_DIR}/exp/bench/${BENCH}_${SUBSET}}"

mkdir -p "${OUT_ROOT}" || exit 1
batch_failed=0
echo "[cfg] bench=${BENCH} subset=${SUBSET} routes='${ROUTES}' ckpts='${CKPTS}'"
echo "[cfg] processor=${PROCESSOR} max_new_tokens=${MAX_NEW_TOKENS} out=${OUT_ROOT}"

# ---------------------------------------------------------------- 1) 构建输入包 --
ALL="${OUT_ROOT}/all.jsonl"
: > "${ALL}.tmp" || exit 1
for route in ${ROUTES}; do
   pack="${OUT_ROOT}/${route}"
   if [ -s "${pack}.jsonl" ]; then
      echo "[skip build] ${pack}.jsonl"
   else
      "${PY}" "${HARNESS_DIR}/bin/bench_build.py" \
         --benchmark "${BENCH}" --data-root "${DATA_ROOT}" \
         --route "${route}" --subset "${SUBSET}" --limit "${LIMIT}" \
         --out "${pack}" || { echo "[build] ${route} 失败"; batch_failed=1; continue; }
   fi
   cat "${pack}.jsonl" >> "${ALL}.tmp" || exit 1
done
mv "${ALL}.tmp" "${ALL}" || exit 1
[ -s "${ALL}" ] || { echo "[build] 无可用输入"; exit 1; }
echo "[build] 合并 $(wc -l < "${ALL}") 条 → ${ALL}"

# ------------------------------------------------------------------ 2) 推理 --
preds=()
for spec in ${CKPTS}; do
   name="${spec%%=*}"; ckpt="${spec#*=}"
   out="${OUT_ROOT}/pred_${name}.jsonl"
   preds+=("${name}=${out}")
   if [ -s "${out}" ]; then
      echo "[skip infer] ${out}"
      continue
   fi
   echo "[infer] ${name} (${ckpt}) — $(wc -l < "${ALL}") 条，${NPROC} 卡"
   "${TORCHRUN}" --nproc_per_node="${NPROC}" \
      "${HARNESS_DIR}/bin/eval_checkpoints_offline.py" \
      --ckpt "${ckpt}" --val "${ALL}" --processor "${PROCESSOR}" \
      --out "${out}" --max-new-tokens "${MAX_NEW_TOKENS}" --prefill-think \
      || { echo "[infer] ${name} 失败，跳过"; batch_failed=1; rm -f "${out}".part*; continue; }
   if cat "${out}".part* > "${out}.tmp" && mv "${out}.tmp" "${out}"; then
      rm -f "${out}".part*
   else
      batch_failed=1; rm -f "${out}.tmp"; continue
   fi
   echo "[infer] 完成 ${out} ($(wc -l < "${out}") 行)"
done

# ------------------------------------------------------------------ 3) 打分 --
args=()
for p in "${preds[@]}"; do
   [ -s "${p#*=}" ] && args+=(--pred "${p}")
done
if [ ${#args[@]} -eq 0 ]; then
   echo "[score] 无可用预测，退出"; exit 1
fi
for route in ${ROUTES}; do
   [ -s "${OUT_ROOT}/${route}.meta.jsonl" ] || { batch_failed=1; continue; }
   "${PY}" "${HARNESS_DIR}/bin/bench_score.py" \
      --meta "${OUT_ROOT}/${route}.meta.jsonl" "${args[@]}" \
      --out "${OUT_ROOT}/report_${route}.md" \
      --json "${OUT_ROOT}/report_${route}.json" \
      --details "${OUT_ROOT}/details_${route}.jsonl" || batch_failed=1
done

echo "[done] 报告在 ${OUT_ROOT}/report_*.md"
exit "${batch_failed}"
