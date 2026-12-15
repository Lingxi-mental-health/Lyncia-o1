#!/bin/bash
# GSPO: Qwen3-Omni-30B-A3B-Thinking policy + agentic counseling episodes.
# 同技术方案 as run_gspo_qwen35_9B.sh (all 18 fixes apply); model/parallelism
# swapped to the proven Qwen3-Omni recipe (relax_example_run/run.sh, 16xA800,
# TP4/PP2/EP8, TP2 sglang engines, driver-535 workarounds).
#
# Prereqs:
#   1. Ray head on server-11 + worker server-12 (16 GPU).
#   2. SFT checkpoint: exp/2026-07-20_sft-qwen3omni-30b-psycheval-fourtag/checkpoints
#   3. Patient server on server-13: scripts/launch_patient_server.sh (Qwen3.5-9B dp8)
set -e
set -o pipefail

# A source/path probe exits before dotenv, Ray, CUDA or cluster commands.
source "$(dirname "${BASH_SOURCE[0]}")/workspace_launch_binding.sh"
if [[ "${COUNSELOR_LAUNCH_PROBE:-0}" == "1" ]]; then
    exit 0
fi

# R19 uses one explicit patient endpoint pool; never inherit the legacy fallback.
if [[ "${HARNESS_R19:-0}" == 1 ]]; then
    if [[ -z "${HARNESS_PATIENT_ENDPOINTS:-}" ]]; then
        echo "R19 requires HARNESS_PATIENT_ENDPOINTS" >&2
        exit 2
    fi
    if [[ -n "${PATIENT_ENDPOINTS:-}" && "${PATIENT_ENDPOINTS}" != "${HARNESS_PATIENT_ENDPOINTS}" ]]; then
        echo "R19 patient endpoint settings conflict" >&2
        exit 2
    fi
    export PATIENT_ENDPOINTS="${HARNESS_PATIENT_ENDPOINTS}"
fi

# R19 must pass its independent launch gate before dotenv, Ray or GPU side effects.
if [[ "${HARNESS_R19:-0}" == 1 ]]; then
    if [[ "${R19_GENERATION_PROBE:-}" == 1 ]]; then
        python3 -m harness_rl.r19_generation_probe --check-shell
    elif [[ "${PILOT_FINAL_EVAL:-}" == 1 ]]; then
        python3 -m harness_rl.r19_final_eval --check-shell
    elif [[ -n "${R19_REFILL_ACCEPTANCE_PHASE:-}" ]]; then
        python3 -m harness_rl.r19_refill_acceptance check-shell --config "${HARNESS_R19_CONFIG:?}" --phase "$R19_REFILL_ACCEPTANCE_PHASE"
    elif [[ -n "${R19_ACCEPTANCE_PHASE:-}" ]]; then
        python3 -m harness_rl.r19_acceptance check-shell --phase "$R19_ACCEPTANCE_PHASE" --stage "${HARNESS_CURRICULUM:?}"
    elif [[ -n "${HARNESS_R19_TRIAL_MANIFEST:-}" ]]; then
        python3 -m harness_rl.r19_trial check-shell --manifest "$HARNESS_R19_TRIAL_MANIFEST"
    else
        R19_RESUME_ARGS=()
        if [[ -n "${HARNESS_R19_RESUME_UPDATE:-}" ]]; then
            R19_RESUME_ARGS=(--resume-update "$HARNESS_R19_RESUME_UPDATE")
        fi
        python3 -m harness_rl.r19_train "${R19_RESUME_ARGS[@]}" --config "${HARNESS_R19_CONFIG:?}" --stage "${HARNESS_CURRICULUM:?}" --load "${LOAD_CKPT:?}" --check-launch
    fi
fi

# Explicit, isolated evaluation dispatch. Ordinary training keeps its old path.
ENTRYPOINT=harness_rl.relax_entrypoint
HEALTH_ARGS=(--use-health-check)
if [[ -n "${R18_C6_REVALIDATE_DIR:-}" ]]; then
   python3 -m harness_rl.c6_revalidate_launch --verify-runtime
   ENTRYPOINT=harness_rl.c6_revalidate
   HEALTH_ARGS=()
fi

if [[ "${PILOT_FINAL_EVAL:-}" == 1 ]]; then
    ENTRYPOINT=harness_rl.r19_final_eval
    HEALTH_ARGS=()
fi

if [[ "${R19_GENERATION_PROBE:-}" == 1 ]]; then
    ENTRYPOINT=harness_rl.r19_generation_probe
    HEALTH_ARGS=()
fi

now=$(date "+%Y-%m-%d-%H:%M:%S")

RELAX_DIR="${RELAX_DIR:-/workspace/Lyncia-o1/training/third_party/Relax}"
HARNESS_DIR="${HARNESS_DIR:-/workspace/Lyncia-o1/training}"
MODEL_DIR="${MODEL_DIR:-/workspace/models}"
EXP_HOME=${EXP_HOME:-${HARNESS_DIR}/exp/2026-07-20_gspo-qwen3omni-30b}
EXP_DIR=${EXP_DIR:-${EXP_HOME}}
SFT_CKPT=${SFT_CKPT:-${HARNESS_DIR}/exp/2026-07-20_sft-qwen3omni-30b-psycheval-fourtag/checkpoints}
set +x
if [[ "${HARNESS_SKIP_DOTENV:-0}" != 1 ]]; then
   source "${HARNESS_DIR}/.env" >/dev/null 2>&1 || true
fi
# Notification secrets belong only to the external watchdog/reporters.
unset JUDGE_WEBHOOK_URL R17_JUDGE_WEBHOOK_URL
set -x
source "$(dirname "${BASH_SOURCE[0]}")/workspace_launch_binding.sh"
# A resumed R16 run may use the team's W&B settings from a separate dotenv.
# Apply them after the local dotenv so its credentials/entity cannot override it.
if [[ -n "${R16_WANDB_ENV_FILE:-}" ]]; then
   set +x
   wandb_exports="$(python3 "${HARNESS_DIR}/bin/wandb_config_env.py")" || exit 1
   eval "$wandb_exports"
   unset wandb_exports
fi
NUM_ROLLOUT="${NUM_ROLLOUT:=50}"
OMNI_HF="${OMNI_HF:-${MODEL_DIR}/Qwen3-Omni-30B-A3B-Thinking}"
# cluster size (16 = server-11/12; 48 = server-1..6) and patient endpoints
NUM_GPUS_TOTAL="${NUM_GPUS_TOTAL:-16}"
PATIENT_ENDPOINTS="${PATIENT_ENDPOINTS:?set PATIENT_ENDPOINTS}"

# ── environment: bundled cluster venv (proven relax_example_run recipe) ───────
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
# MUST keep the inherited tail — container's real libcuda (fix #10)
export LD_LIBRARY_PATH="${_SP}/torch/lib:${_SP}/nvidia/nccl/lib:${_SP}/nvidia/cudnn/lib:${_SP}/nvidia/cublas/lib:${_SP}/nvidia/nvshmem/lib:${RELAX_ENV_PREFIX}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export no_proxy="*"
export NO_PROXY="*"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || echo 0)
[ "$NVLINK_COUNT" -gt 0 ] && HAS_NVLINK=1 || HAS_NVLINK=0

RAY_SUBMIT_ADDRESS="${RAY_SUBMIT_ADDRESS:-http://127.0.0.1:8265}"
unset RAY_ADDRESS
ray status >/dev/null 2>&1 || { echo "ERROR: Ray cluster unreachable"; exit 1; }

# ── fix #13: single-launch discipline ────────────────────────────────────────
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

# reserve sglang ports (idempotent); NOT running kill_for_ray.sh (fix #1)
python3 "${RELAX}/scripts/tools/run_on_each_ray_node.py" --timeout 30 \
  "sysctl -w net.ipv4.ip_local_reserved_ports=15000-20000,30000-32768" 2>/dev/null || true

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

# Stage transitions initialize weights only. Interrupted same-stage training
# explicitly restores optimizer, RNG and scheduler as well.
STATE_LOAD_ARGS=(--finetune --no-load-optim --no-load-rng)
if [[ -n "${HARNESS_R19_INITIAL_STEP:-}" ]]; then
    STATE_LOAD_ARGS+=(--ckpt-step "$HARNESS_R19_INITIAL_STEP" --ref-ckpt-step "${HARNESS_R19_REFERENCE_STEP:?missing pinned reference iteration}")
fi
if [[ "${R16_RESUME_FULL_STATE:-0}" == 1 ]]; then
    [[ "${RESUME:-0}" == 1 && -n "${LOAD_CKPT:-}" ]] || {
        echo 'Full-state resume requires RESUME=1 and LOAD_CKPT' >&2; exit 2;
    }
    STATE_LOAD_ARGS=(--use-checkpoint-opt_param-scheduler)
    if [[ -n "${HARNESS_R19_RESUME_UPDATE:-}" ]]; then
        STATE_LOAD_ARGS+=(--ckpt-step "$HARNESS_R19_RESUME_UPDATE" --ref-ckpt-step "${HARNESS_R19_REFERENCE_STEP:?missing pinned reference iteration}")
    fi
fi
if [ "${RESUME:-0}" = "1" ]; then
CKPT_ARGS=(
   --hf-checkpoint ${OMNI_HF}/
   --ref-load ${REF_CKPT:-${OMNI_HF}}/
   --megatron-to-hf-mode bridge
   --load ${LOAD_CKPT:-${EXP_HOME}/checkpoints}/
   "${STATE_LOAD_ARGS[@]}"
   --save ${EXP_HOME}/checkpoints/
   --save-interval ${SAVE_INTERVAL:-5}
)
else
CKPT_ARGS=(
   --hf-checkpoint ${OMNI_HF}/
   --ref-load ${REF_CKPT:-${OMNI_HF}}/
   --megatron-to-hf-mode bridge
   --load ${SFT_CKPT}/
   --finetune
   --no-load-optim
   --no-load-rng
   --save ${EXP_HOME}/checkpoints/
   --save-interval ${SAVE_INTERVAL:-5}
)
fi

R16_FILTER_ARGS=()
V6_LOG_ARGS=()
if [[ "${HARNESS_R16_RUBRICS:-v5}" == v6 ]]; then
    V6_LOG_ARGS=(--custom-rollout-log-function-path harness_rl.reward.v6_tracking.log_rollout
                 --custom-eval-rollout-log-function-path harness_rl.reward.v6_tracking.log_eval)
fi
if [[ -n "${R16_STAGE_POLICY_FILE:-}" ]]; then
    V6_LOG_ARGS=(--custom-rollout-log-function-path harness_rl.reward.v6_tracking.log_rollout
                 --custom-eval-rollout-log-function-path harness_rl.curriculum_control.log_eval)
fi
if [[ -n "${R18_C6_REVALIDATE_DIR:-}" ]]; then
    V6_LOG_ARGS=(--custom-eval-rollout-log-function-path harness_rl.c6_revalidate.log_eval)
fi
if [[ "${HARNESS_C7_DRAIN_ADMITTED:-0}" == 1 ]]; then
    V6_LOG_ARGS=(--custom-rollout-log-function-path harness_rl.c7_drain.log_rollout)
fi
if [[ "${HARNESS_REWARD_MODE:-}" == r16_v5 ]]; then
    # New stages start at zero; same-stage resumes retain the saved counter.
    R16_FILTER_ARGS=(--start-rollout-id "${R16_START_ROLLOUT_ID:-0}" --dynamic-sampling-filter-path harness_rl.reward.r16_filter.filter_group)
fi
if [[ "${HARNESS_R19:-0}" == 1 ]]; then
    R16_FILTER_ARGS=(--start-rollout-id "${R16_START_ROLLOUT_ID:-0}"
        --group-rm --custom-rm-path harness_rl.reward.r19_group.reward_group --reward-key score
        --dynamic-sampling-filter-path harness_rl.reward.r19_group.filter_group)
    V6_LOG_ARGS=()
fi
if [[ "${PILOT_FINAL_EVAL:-}" == 1 ]]; then
    V6_LOG_ARGS=(--custom-eval-rollout-log-function-path harness_rl.r19_final_eval.log_eval)
fi
ROLLOUT_ARGS=(
   "${V6_LOG_ARGS[@]}"
   "${R16_FILTER_ARGS[@]}"
   # r9 (session-slice v1): PROMPT_DATA=artifacts/prompts_v1.jsonl
   --prompt-data ${PROMPT_DATA:-${HARNESS_DIR}/artifacts/prompts_rft.jsonl}
   --input-key messages
   --metadata-key metadata
   --rollout-shuffle

   --num-rollout ${NUM_ROLLOUT}
   --rollout-batch-size ${ROLLOUT_BATCH_SIZE:-24}
   # r10: over-sampling envelope — submit N>batch prompt groups per wave; the
   # step commits on the first 24 finished groups, surplus finished groups
   # carry to the next step's buffer (nothing dropped). Kills the straggler
   # tail (r9 C3: wait_time_ratio 0.968, slowest episode 1147s vs mean 15.6s).
   # Default = rollout-batch-size = today's zero-slack behavior.
   --over-sampling-batch-size ${OVER_SAMPLING_BATCH_SIZE:-${ROLLOUT_BATCH_SIZE:-24}}
   --n-samples-per-prompt 8            # GSPO group size (24 x 8 = 192 = gbs -> 1 train step/rollout, on-policy)
   # r9 (45-turn termination episodes): 16384 — 4096 truncates the masked
   # response span far below a full session (~9-16k policy tokens/episode)
   --rollout-max-response-len ${ROLLOUT_MAX_RESPONSE_LEN:-4096}
   --rollout-temperature 1

   --global-batch-size ${GLOBAL_BATCH_SIZE:-192}
   --balance-data
   --use-fault-tolerance
)

AGENTIC_ARGS=(
   --use-agentic-rollout
   # was 0 (fix #17: prepare-pool churn) — but #17 was a downstream symptom of
   # the now-fixed root cause #18, so a positive pool should be safe again and
   # raises rollout concurrency (more sessions in flight -> higher GPU util).
   # Keep 0 to reproduce the proven smoke; bump (e.g. 12-24 groups) to speed up.
   --agentic-prepare-pool-size ${AGENTIC_PREPARE_POOL_SIZE:-0}
   --agent-cwd "${HARNESS_DIR}"
   --agent-command "${AGENT_PY} -m harness_rl.agent.relax_app"
   # --agent-env is nargs="+" with a STORE (not append) action: repeating the
   # flag keeps ONLY the last occurrence. All KEY=VALUE pairs MUST ride on a
   # SINGLE --agent-env flag, else HARNESS_PATIENT_ENDPOINTS gets dropped and the
   # agent falls back to config.py's hardcoded (old local-cluster) patient IPs ->
   # APIConnectionError every episode -> reward 0. (Masked locally where the
   # defaults happened to be the real servers; exposed on the cloud.)
   --agent-env
      ${HARNESS_R19_JOURNAL:+"HARNESS_R19_JOURNAL=${HARNESS_R19_JOURNAL}"}
      "HARNESS_USE_LOCAL_PATIENT=1"
      "HARNESS_PATIENT_ENDPOINTS=${PATIENT_ENDPOINTS}"
      "HARNESS_PATIENT_MODEL=${PATIENT_SERVED_NAME:-qwen3.5-9b}"
      # upper bound on counselor turns per episode (episode may end earlier
      # on a patient farewell); one policy sample = one turn
      "HARNESS_MAX_TURNS=${HARNESS_MAX_TURNS:-6}"
      # per-turn generation budget (audit H4: closing turns need 450-620
      # tokens — 512 truncates exactly the </end> suffix / </think>; r9 sets
      # 1024. Was previously NOT forwarded, so agents silently used the
      # relax_app default 512.)
      "HARNESS_MAX_TOKENS=${HARNESS_MAX_TOKENS:-512}"
      "PYTHONPATH=${HARNESS_DIR}"
      # reward mode (r4+): legacy | rank_rubric (skill top-5 recall@3 × valid,
      # + OmniPsychoEval rubric session term via deepseek-v4-pro judge)
      "HARNESS_REWARD_MODE=${HARNESS_REWARD_MODE:-legacy}"
      "HARNESS_TOKENIZER_PATH=${OMNI_HF}"
      "HARNESS_CONTEXT_LIMIT=65536"
      "HARNESS_CURRICULUM=${HARNESS_CURRICULUM:-C1}"
      "HARNESS_RISK_REQUIRED=${HARNESS_RISK_REQUIRED:-0}"
      "HARNESS_COURSE_SESSIONS=${HARNESS_COURSE_SESSIONS:-3}"
      "HARNESS_R16_JUDGE_WORKERS=${HARNESS_R16_JUDGE_WORKERS:-4}"
      "HARNESS_R16_RUBRICS=${HARNESS_R16_RUBRICS:-v5}"
      "HARNESS_V6_SIMPLE_BATCH=${HARNESS_V6_SIMPLE_BATCH:-48}"
      "HARNESS_V6_BACKEND=${HARNESS_V6_BACKEND:-local}"
      "HARNESS_V6_WORKERS=${HARNESS_V6_WORKERS:-4}"
      ${HARNESS_V6_ENV_FILE:+"HARNESS_V6_ENV_FILE=${HARNESS_V6_ENV_FILE}"}
      ${DEEPSEEK_4_1_FLASH_MODEL_NAME:+"DEEPSEEK_4_1_FLASH_MODEL_NAME=${DEEPSEEK_4_1_FLASH_MODEL_NAME}"}
      ${HARNESS_V6_QUOTA_HOSTS:+"HARNESS_V6_QUOTA_HOSTS=${HARNESS_V6_QUOTA_HOSTS}"}
      ${HARNESS_V6_QUOTA_RPM:+"HARNESS_V6_QUOTA_RPM=${HARNESS_V6_QUOTA_RPM}"}
      ${HARNESS_V6_QUOTA_TPM:+"HARNESS_V6_QUOTA_TPM=${HARNESS_V6_QUOTA_TPM}"}
      ${HARNESS_V6_QUOTA_DIR:+"HARNESS_V6_QUOTA_DIR=${HARNESS_V6_QUOTA_DIR}"}
      ${HARNESS_V6_TELEMETRY:+"HARNESS_V6_TELEMETRY=${HARNESS_V6_TELEMETRY}"}
      ${HARNESS_V6_TRANSPORT_RETRIES:+"HARNESS_V6_TRANSPORT_RETRIES=${HARNESS_V6_TRANSPORT_RETRIES}"}
      "HARNESS_V6_COMPLEX_BATCH=${HARNESS_V6_COMPLEX_BATCH:-12}"
      "HARNESS_V6_MAX_PROMPT_BYTES=${HARNESS_V6_MAX_PROMPT_BYTES:-120000}"
      "HARNESS_V6_JUDGE_TOKENIZER=${HARNESS_V6_JUDGE_TOKENIZER:-/workspace/models/Qwen3.5-9B}"
      "HARNESS_V6_CONTEXT_TOKENS=${HARNESS_V6_CONTEXT_TOKENS:-65536}"
      "HARNESS_V6_MAX_OUTPUT_TOKENS=${HARNESS_V6_MAX_OUTPUT_TOKENS:-4096}"
      "HARNESS_R16_EARLY_RISK=${HARNESS_R16_EARLY_RISK:-1}"
      "HARNESS_R16_EARLY_EMPATHY=${HARNESS_R16_EARLY_EMPATHY:-1}"
      "HARNESS_R16_EARLY_EMOTION=${HARNESS_R16_EARLY_EMOTION:-1}"
      ${HARNESS_PATIENT_TRANSPORT_RETRIES:+"HARNESS_PATIENT_TRANSPORT_RETRIES=${HARNESS_PATIENT_TRANSPORT_RETRIES}"}
      ${HARNESS_REQUEST_RETRIES:+"HARNESS_REQUEST_RETRIES=${HARNESS_REQUEST_RETRIES}"}
      ${HARNESS_JUDGE_RETRIES:+"HARNESS_JUDGE_RETRIES=${HARNESS_JUDGE_RETRIES}"}
      ${HARNESS_JUDGE_TRANSPORT_RETRIES:+"HARNESS_JUDGE_TRANSPORT_RETRIES=${HARNESS_JUDGE_TRANSPORT_RETRIES}"}
      ${HARNESS_JUDGE_TRACE:+"HARNESS_JUDGE_TRACE=${HARNESS_JUDGE_TRACE}"}
      "HARNESS_R16_JUDGE_BATCH_SIZE=${HARNESS_R16_JUDGE_BATCH_SIZE:-6}"
      "HARNESS_EPISODE_DIR=${HARNESS_EPISODE_DIR:-${EXP_HOME}/episodes}"
      "HARNESS_SAVE_TRANSCRIPTS=${HARNESS_SAVE_TRANSCRIPTS:-sample}"
      "HARNESS_READABILITY_WEIGHT=${HARNESS_READABILITY_WEIGHT:-0}"
      "HARNESS_READABILITY_WORKERS=${HARNESS_READABILITY_WORKERS:-8}"
      # R16 formal batches six valid turns per request; each turn still scores
      # all skills declared for that turn independently.
      "HARNESS_SKILL_CONSISTENCY_WORKERS=${HARNESS_SKILL_CONSISTENCY_WORKERS:-8}"
      ${HARNESS_JUDGE_MODEL:+"HARNESS_JUDGE_MODEL=${HARNESS_JUDGE_MODEL}"}
      ${HARNESS_JUDGE_BACKEND:+"HARNESS_JUDGE_BACKEND=${HARNESS_JUDGE_BACKEND}"}
      ${HARNESS_EMPATHY_BACKEND:+"HARNESS_EMPATHY_BACKEND=${HARNESS_EMPATHY_BACKEND}"}
      ${HARNESS_JUDGE_SHARED_V6_QUOTA:+"HARNESS_JUDGE_SHARED_V6_QUOTA=${HARNESS_JUDGE_SHARED_V6_QUOTA}"}
      ${HARNESS_JUDGE_CONTROL_DIR:+"HARNESS_JUDGE_CONTROL_DIR=${HARNESS_JUDGE_CONTROL_DIR}"}
      ${R17_JOB_TOKEN:+"R17_JOB_TOKEN=${R17_JOB_TOKEN}"}
      "HARNESS_JUDGE_WORKERS=${HARNESS_JUDGE_WORKERS:-8}"
      # local judge (r7 dev-cluster): CSV of OpenAI-compatible base URLs,
      # selected in auto/local mode (see harness_rl/config.py).
      ${HARNESS_JUDGE_ENDPOINTS:+"HARNESS_JUDGE_ENDPOINTS=${HARNESS_JUDGE_ENDPOINTS}"}
      "HARNESS_RUBRIC_WEIGHT=${HARNESS_RUBRIC_WEIGHT:-1.0}"
      # rubrics version: v1 = legacy 6 scales; v2 (r8+) = 15-item scales +
      # per-therapy School scale (harness_rl/reward/rubrics/)
      "HARNESS_RUBRICS=${HARNESS_RUBRICS:-v1}"
      # v4 SHARED-pool sampling width. r11/r12 exported this from their
      # launchers but it was NEVER on this list, so the agent processes only
      # ever saw session_rubrics.py's own default. That default is also 3, so
      # both runs got what they wanted by luck — setting it to anything else
      # would have been a silent no-op. Forward it.
      ${HARNESS_RUBRIC_SAMPLE_K:+"HARNESS_RUBRIC_SAMPLE_K=${HARNESS_RUBRIC_SAMPLE_K}"}
      "HARNESS_SKILL_JUDGE_TOPK=${HARNESS_SKILL_JUDGE_TOPK:-5}"
      "HARNESS_SKILL_RECALL_AT=${HARNESS_SKILL_RECALL_AT:-3}"
      # r9 termination training (defaults keep pre-r9 behavior byte-identical):
      # HARNESS_TERMINATION=1  counselor </end> ends the episode, ended_by +
      #   termination reward scored (needs HARNESS_RUBRICS=v3 for the Closure
      #   gate); HARNESS_PROMPT_VERSION only overrides rows lacking
      #   metadata.prompt_version (v1 rows carry it themselves).
      "HARNESS_TERMINATION=${HARNESS_TERMINATION:-0}"
      ${HARNESS_PROMPT_VERSION:+"HARNESS_PROMPT_VERSION=${HARNESS_PROMPT_VERSION}"}
      ${HARNESS_TERM_BONUS:+"HARNESS_TERM_BONUS=${HARNESS_TERM_BONUS}"}
      ${HARNESS_TERM_CAP_PENALTY:+"HARNESS_TERM_CAP_PENALTY=${HARNESS_TERM_CAP_PENALTY}"}
      # 时机折扣只在 HARNESS_TERM_TIME_START(35)→cap 窗口内线性生效
      ${HARNESS_TERM_TIME_LAMBDA:+"HARNESS_TERM_TIME_LAMBDA=${HARNESS_TERM_TIME_LAMBDA}"}
      ${HARNESS_TERM_TIME_START:+"HARNESS_TERM_TIME_START=${HARNESS_TERM_TIME_START}"}
      # r10: 会话级格式奖励 w_f × format_ok_rate(默认 0 = r9 及以前行为)
      ${HARNESS_FORMAT_WEIGHT:+"HARNESS_FORMAT_WEIGHT=${HARNESS_FORMAT_WEIGHT}"}
      ${HARNESS_XSESSION_WEIGHT:+"HARNESS_XSESSION_WEIGHT=${HARNESS_XSESSION_WEIGHT}"}
      # skill_rank judge budget per episode (45-turn cost control; 0 = all turns)
      "HARNESS_SKILL_JUDGE_MAX_TURNS=${HARNESS_SKILL_JUDGE_MAX_TURNS:-0}"
      # ---- r13: patient aligned with the PsychAgent eval client -------------
      # backend=qianfan  -> deepseek-v4-flash drives the visitor (decision 1)
      # prompt=psychagent-> full ground-truth profile + session index + prior
      #                     recaps + last homework, plain text out (2,3)
      # extractor        -> hidden state read off the transcript by a third
      #                     party on the reward side (4)
      # All default to the pre-r13 values, so r9-r12 reproductions are
      # byte-identical when these are unset.
      ${HARNESS_PATIENT_BACKEND:+"HARNESS_PATIENT_BACKEND=${HARNESS_PATIENT_BACKEND}"}
      ${HARNESS_PATIENT_PROMPT:+"HARNESS_PATIENT_PROMPT=${HARNESS_PATIENT_PROMPT}"}
      ${HARNESS_R19:+"HARNESS_R19=${HARNESS_R19}"}
      ${HARNESS_R19_DR_TULU:+"HARNESS_R19_DR_TULU=${HARNESS_R19_DR_TULU}"}
      ${HARNESS_R19_FORMAL_TURNS:+"HARNESS_R19_FORMAL_TURNS=${HARNESS_R19_FORMAL_TURNS}"}
      ${HARNESS_CRISIS_API_URL:+"HARNESS_CRISIS_API_URL=${HARNESS_CRISIS_API_URL}"}
      ${HARNESS_CRISIS_API_TIMEOUT:+"HARNESS_CRISIS_API_TIMEOUT=${HARNESS_CRISIS_API_TIMEOUT}"}
      ${HARNESS_CRISIS_API_MAX_INFLIGHT:+"HARNESS_CRISIS_API_MAX_INFLIGHT=${HARNESS_CRISIS_API_MAX_INFLIGHT}"}
      ${HARNESS_CRISIS_API_QPS:+"HARNESS_CRISIS_API_QPS=${HARNESS_CRISIS_API_QPS}"}
      ${HARNESS_CRISIS_API_QUEUE_TIMEOUT:+"HARNESS_CRISIS_API_QUEUE_TIMEOUT=${HARNESS_CRISIS_API_QUEUE_TIMEOUT}"}
      ${HARNESS_R19_STATE_ROOT:+"HARNESS_R19_STATE_ROOT=${HARNESS_R19_STATE_ROOT}"}
      ${HARNESS_R19_PROFILE:+"HARNESS_R19_PROFILE=${HARNESS_R19_PROFILE}"}
      ${HARNESS_R19_LEDGER:+"HARNESS_R19_LEDGER=${HARNESS_R19_LEDGER}"}
      ${HARNESS_R18:+"HARNESS_R18=${HARNESS_R18}"}
      ${HARNESS_C7:+"HARNESS_C7=${HARNESS_C7}"}
      ${HARNESS_C7_JSON_RETRIES:+"HARNESS_C7_JSON_RETRIES=${HARNESS_C7_JSON_RETRIES}"}
      ${HARNESS_C7_SCORING_RETRIES:+"HARNESS_C7_SCORING_RETRIES=${HARNESS_C7_SCORING_RETRIES}"}
      ${HARNESS_JUDGE_JSON_POLICY:+"HARNESS_JUDGE_JSON_POLICY=${HARNESS_JUDGE_JSON_POLICY}"}
      ${HARNESS_JUDGE_JSON_REGENERATIONS:+"HARNESS_JUDGE_JSON_REGENERATIONS=${HARNESS_JUDGE_JSON_REGENERATIONS}"}
      ${HARNESS_PSYCHEVAL_DATA_DIR:+"HARNESS_PSYCHEVAL_DATA_DIR=${HARNESS_PSYCHEVAL_DATA_DIR}"}
      ${HARNESS_C7_BUNDLE_FILE:+"HARNESS_C7_BUNDLE_FILE=${HARNESS_C7_BUNDLE_FILE}"}
      ${HARNESS_C7_BUNDLE_SHA256:+"HARNESS_C7_BUNDLE_SHA256=${HARNESS_C7_BUNDLE_SHA256}"}
      ${HARNESS_C7_WINDOW_ROOT:+"HARNESS_C7_WINDOW_ROOT=${HARNESS_C7_WINDOW_ROOT}"}
      ${HARNESS_C7_WINDOW_ID:+"HARNESS_C7_WINDOW_ID=${HARNESS_C7_WINDOW_ID}"}
      ${HARNESS_C7_API_BUDGET_ROOT:+"HARNESS_C7_API_BUDGET_ROOT=${HARNESS_C7_API_BUDGET_ROOT}"}
      ${HARNESS_R18_ADMISSION_DIR:+"HARNESS_R18_ADMISSION_DIR=${HARNESS_R18_ADMISSION_DIR}"}
      ${HARNESS_PATIENT_TRANSCRIPT:+"HARNESS_PATIENT_TRANSCRIPT=${HARNESS_PATIENT_TRANSCRIPT}"}
      ${HARNESS_PATIENT_FACTORY:+"HARNESS_PATIENT_FACTORY=${HARNESS_PATIENT_FACTORY}"}
      ${HARNESS_PATIENT_SOURCE_ROOT:+"HARNESS_PATIENT_SOURCE_ROOT=${HARNESS_PATIENT_SOURCE_ROOT}"}
      ${HARNESS_PATIENT_SOURCE_SHA256:+"HARNESS_PATIENT_SOURCE_SHA256=${HARNESS_PATIENT_SOURCE_SHA256}"}
      ${HARNESS_PATIENT_CONFIG:+"HARNESS_PATIENT_CONFIG=${HARNESS_PATIENT_CONFIG}"}
      ${HARNESS_PATIENT_MAX_TOKENS:+"HARNESS_PATIENT_MAX_TOKENS=${HARNESS_PATIENT_MAX_TOKENS}"}
      ${HARNESS_EXTRACTOR_BACKEND:+"HARNESS_EXTRACTOR_BACKEND=${HARNESS_EXTRACTOR_BACKEND}"}
      ${HARNESS_EXTRACTOR_MODEL:+"HARNESS_EXTRACTOR_MODEL=${HARNESS_EXTRACTOR_MODEL}"}
      # r14 optional emotion specialist.  It has independent endpoints/model
      # so enabling it cannot replace the patient simulator or rubric judge.
      ${HARNESS_EMOTION_EXTRACTOR_ENDPOINTS:+"HARNESS_EMOTION_EXTRACTOR_ENDPOINTS=${HARNESS_EMOTION_EXTRACTOR_ENDPOINTS}"}
      ${HARNESS_EMOTION_EXTRACTOR_MODE:+"HARNESS_EMOTION_EXTRACTOR_MODE=${HARNESS_EMOTION_EXTRACTOR_MODE}"}
      ${HARNESS_EMOTION_EXTRACTOR_MODEL:+"HARNESS_EMOTION_EXTRACTOR_MODEL=${HARNESS_EMOTION_EXTRACTOR_MODEL}"}
      ${HARNESS_EMOTION_EXTRACTOR_MAX_TOKENS:+"HARNESS_EMOTION_EXTRACTOR_MAX_TOKENS=${HARNESS_EMOTION_EXTRACTOR_MAX_TOKENS}"}
      ${HARNESS_EMOTION_EXTRACTOR_CONTEXT_LINES:+"HARNESS_EMOTION_EXTRACTOR_CONTEXT_LINES=${HARNESS_EMOTION_EXTRACTOR_CONTEXT_LINES}"}
      # qianfan RPM guard: deepseek-v4-flash is capped at 500 req/min and one
      # step wants thousands. The budget is GLOBAL and divided by node count;
      # unset (or 0) = no limiter, which is only safe off-cluster.
      ${HARNESS_QIANFAN_RPM:+"HARNESS_QIANFAN_RPM=${HARNESS_QIANFAN_RPM}"}
      ${HARNESS_QIANFAN_NODES:+"HARNESS_QIANFAN_NODES=${HARNESS_QIANFAN_NODES}"}
      # per-pool overrides: qianfan quotas are PER MODEL, so patient/extractor
      # (flash) and judge (pro) get separate buckets — see util/ratelimit.py
      ${HARNESS_QIANFAN_FLASH_RPM:+"HARNESS_QIANFAN_FLASH_RPM=${HARNESS_QIANFAN_FLASH_RPM}"}
      ${HARNESS_QIANFAN_JUDGE_RPM:+"HARNESS_QIANFAN_JUDGE_RPM=${HARNESS_QIANFAN_JUDGE_RPM}"}
      # ---- r14: emotion closed set ----------------------------------------
      # v2 = the 14-label taxonomy with multi-label + intensity. This MUST match
      # the counselor template on disk (prompts/counsel/*/system_ours.jinja2,
      # regenerated by bin/sync_ours_templates.py) — relax_app refuses to start
      # on a mismatch, because the failure mode is a silent 0% format rate.
      ${HARNESS_EMOTION_SET:+"HARNESS_EMOTION_SET=${HARNESS_EMOTION_SET}"}
      # per-class weights for the macro-recall term; empty = uniform
      ${HARNESS_EMOTION_CLASS_WEIGHTS:+"HARNESS_EMOTION_CLASS_WEIGHTS=${HARNESS_EMOTION_CLASS_WEIGHTS}"}
      # judge auth: .env is sourced above; pass through when set (agent
      # processes also fall back to reading .env from --agent-cwd)
      ${BAIDU_API_KEY:+"BAIDU_API_KEY=${BAIDU_API_KEY}"}
      ${QIANFAN_BASE_URL:+"QIANFAN_BASE_URL=${QIANFAN_BASE_URL}"}
   --agent-timeout 3600            # fix #16
)
# Workspace-bound role settings (COUNSELOR_AGENT_ENV) replace the matching defaults above and
# stay on the single --agent-env flag; without them the arguments are unchanged.
counselor_assert_owned  # no unowned HARNESS_* may have arrived since the binding (bound launches only)
_agentic_args=()
while IFS= read -r _arg; do _agentic_args+=("${_arg}"); done < <(counselor_agent_args "${AGENTIC_ARGS[@]}")
AGENTIC_ARGS=("${_agentic_args[@]}")
# Reward comes back via RELAX_OUTPUT_JSON["reward"] (episode_return).
if [[ "${HARNESS_C7_DRAIN_ADMITTED:-0}" == 1 ]]; then
   AGENTIC_ARGS+=(--agentic-drain-admitted --agentic-drain-timeout 300)
fi

EVAL_ARGS=(
   --eval-interval ${EVAL_INTERVAL:-5}
   --eval-prompt-data counseling ${EVAL_PROMPT_DATA:-${HARNESS_DIR}/artifacts/prompts_sample_small.jsonl}
   --n-samples-per-eval-prompt ${EVAL_SAMPLES_PER_PROMPT:-1}
   --eval-max-response-len ${ROLLOUT_MAX_RESPONSE_LEN:-4096}
)
if [[ "${HARNESS_C7:-0}" == 1 ]]; then
   EVAL_ARGS+=(--custom-eval-rollout-log-function-path harness_rl.c7_acceptance.log_evaluation)
fi

# parallelism = proven omni recipe (TP4 x PP2, EP8/ETP1) -> DP2 over 16 GPU
PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --context-parallel-size ${CONTEXT_PARALLEL_SIZE:-1}
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --calculate-per-token-loss
   --use-dynamic-batch-size
   # r9 (45-turn episodes): 32768 — a full packed session (system 8-12k +
   # 45 exchanges) must fit one packing unit; OOM fallback: 16384 + CP2
   --max-tokens-per-gpu ${MAX_TOKENS_PER_GPU:-8192}
   --log-probs-max-tokens-per-gpu ${MAX_TOKENS_PER_GPU:-8192}
)

GSPO_ARGS=(
   --advantage-estimator gspo
   --use-kl-loss
   # Keep the policy close to the SFT/reference model while it learns the r14
   # emotion/intensity schema.  Set KL_LOSS_COEF=0 to reproduce r1-r14.
   --kl-loss-coef ${KL_LOSS_COEF:-0.005}
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip ${EPS_CLIP:-0.2}
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr ${LR:-1e-6}
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   # Relax/Megatron currently defaults to 1.0; keep it explicit so an
   # environment upgrade cannot silently remove/change gradient clipping.
   --clip-grad ${CLIP_GRAD:-1.0}
   --use-precision-aware-optimizer
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2     # 8 engines x TP2 (proven omni layout)
   --sglang-mem-fraction-static 0.8
   # driver 535 vs flashinfer TVM-FFI (fixes #11-#13): pure triton/pytorch paths
   # --sglang-disable-cuda-graph
   --sglang-attention-backend triton
   --sglang-sampling-backend pytorch
)

# On Baige, all pods receive WANDB_API_KEY through the platform secret env.
# Do not embed the formal run's key in Ray's persisted command line.
WANDB_KEY_ARGS=()
if [[ "${HARNESS_REWARD_MODE:-}" != r16_v5 ]]; then
   WANDB_KEY_ARGS=(--wandb-key "${WANDB_API_KEY}")
fi
LOG_ARGS=(
   --tb-project-name counselor-gspo
   --tb-experiment-name "${WANDB_PILOT_NAME:-${MODEL_NAME:-qwen3omni-30b-gspo}-${now}}"
   --use-wandb
   --wandb-project ${WANDB_PROJECT:-counselor-harness-rl}
   --wandb-group ${WANDB_RUN_GROUP:-gspo}
   ${WANDB_PILOT_NAME:+--disable-wandb-random-suffix}
   ${HARNESS_JUDGE_CONTROL_DIR:+--disable-wandb-random-suffix}
   --wandb-team ${WANDB_ENTITY:?set WANDB_ENTITY}
   "${WANDB_KEY_ARGS[@]}"
   --wandb-dir ${EXP_HOME}/wandb
)
if [[ ( "${HARNESS_C7:-0}" == 1 || -n "${HARNESS_R19_TRIAL_MANIFEST:-}" ) && "${WANDB_MODE:-}" == disabled ]]; then
   # Relax's shared W&B adapter overrides disabled mode; omit opt-in entirely.
   LOG_ARGS=(--tb-project-name counselor-gspo
             --tb-experiment-name "${MODEL_NAME:-qwen3omni-30b-gspo}-${now}")
fi
if [[ -n "${R18_C6_REVALIDATE_DIR:-}" ]]; then
   LOG_ARGS=()  # Independent artifacts only; no W&B or formal tracking writes.
fi

if [[ "${PILOT_FINAL_EVAL:-}" == 1 ]]; then LOG_ARGS=(); fi

MISC_ARGS=(
   --no-rope-fusion
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

mkdir -p "${EXP_DIR}" "${EXP_HOME}/log" "${HARNESS_DIR}/log"
cd "${HARNESS_DIR}"
   # hook 换成 harness 补丁入口(内部先执行原 install_asyncio_noise_filter,
   # 见 relax_patches.py 模块注释)。HARNESS_LOSS_EXCLUDE_TOKEN_IDS 未设置时
   # 所有新补丁 no-op,行为与原 hook 完全一致。
RUNTIME_ENV_JSON="{
\"worker_process_setup_hook\": \"harness_rl.relax_patches.install\",
\"env_vars\": {
   ${R18_C6_REVALIDATE_DIR:+\"R18_C6_REVALIDATE_DIR\": \"${R18_C6_REVALIDATE_DIR}\",}
   ${HARNESS_R19:+\"HARNESS_R19\": \"${HARNESS_R19}\",}
   ${HARNESS_R19_DR_TULU:+\"HARNESS_R19_DR_TULU\": \"${HARNESS_R19_DR_TULU}\",}
   ${HARNESS_R19_FORMAL_TURNS:+\"HARNESS_R19_FORMAL_TURNS\": \"${HARNESS_R19_FORMAL_TURNS}\",}
   ${HARNESS_CRISIS_API_URL:+\"HARNESS_CRISIS_API_URL\": \"${HARNESS_CRISIS_API_URL}\",}
   ${HARNESS_CRISIS_API_TIMEOUT:+\"HARNESS_CRISIS_API_TIMEOUT\": \"${HARNESS_CRISIS_API_TIMEOUT}\",}
   ${HARNESS_CRISIS_API_MAX_INFLIGHT:+\"HARNESS_CRISIS_API_MAX_INFLIGHT\": \"${HARNESS_CRISIS_API_MAX_INFLIGHT}\",}
   ${HARNESS_CRISIS_API_QPS:+\"HARNESS_CRISIS_API_QPS\": \"${HARNESS_CRISIS_API_QPS}\",}
   ${HARNESS_CRISIS_API_QUEUE_TIMEOUT:+\"HARNESS_CRISIS_API_QUEUE_TIMEOUT\": \"${HARNESS_CRISIS_API_QUEUE_TIMEOUT}\",}
   ${HARNESS_V6_BACKEND:+\"HARNESS_V6_BACKEND\": \"${HARNESS_V6_BACKEND}\",}
   ${HARNESS_V6_ENV_FILE:+\"HARNESS_V6_ENV_FILE\": \"${HARNESS_V6_ENV_FILE}\",}
   ${HARNESS_V6_QUOTA_HOSTS:+\"HARNESS_V6_QUOTA_HOSTS\": \"${HARNESS_V6_QUOTA_HOSTS}\",}
   ${HARNESS_V6_QUOTA_DIR:+\"HARNESS_V6_QUOTA_DIR\": \"${HARNESS_V6_QUOTA_DIR}\",}
   ${HARNESS_V6_QUOTA_RPM:+\"HARNESS_V6_QUOTA_RPM\": \"${HARNESS_V6_QUOTA_RPM}\",}
   ${HARNESS_V6_QUOTA_TPM:+\"HARNESS_V6_QUOTA_TPM\": \"${HARNESS_V6_QUOTA_TPM}\",}
   ${DEEPSEEK_4_1_FLASH_MODEL_NAME:+\"DEEPSEEK_4_1_FLASH_MODEL_NAME\": \"${DEEPSEEK_4_1_FLASH_MODEL_NAME}\",}
   ${HARNESS_R19_DIFFICULTY:+\"HARNESS_R19_DIFFICULTY\": \"${HARNESS_R19_DIFFICULTY}\",}
   ${HARNESS_R19_JOURNAL:+\"HARNESS_R19_JOURNAL\": \"${HARNESS_R19_JOURNAL}\",}
   ${HARNESS_R19_CONFIG:+\"HARNESS_R19_CONFIG\": \"${HARNESS_R19_CONFIG}\",}
   ${HARNESS_R19_REFERENCE_STEP:+\"HARNESS_R19_REFERENCE_STEP\": \"${HARNESS_R19_REFERENCE_STEP}\",}
   ${HARNESS_CURRICULUM:+\"HARNESS_CURRICULUM\": \"${HARNESS_CURRICULUM}\",}
   ${HARNESS_R19_PROFILE:+\"HARNESS_R19_PROFILE\": \"${HARNESS_R19_PROFILE}\",}
   ${HARNESS_R19_LEDGER:+\"HARNESS_R19_LEDGER\": \"${HARNESS_R19_LEDGER}\",}
   ${HARNESS_R18:+\"HARNESS_R18\": \"${HARNESS_R18}\",}
   ${HARNESS_C7:+\"HARNESS_C7\": \"${HARNESS_C7}\",}
   ${HARNESS_C7_JSON_RETRIES:+\"HARNESS_C7_JSON_RETRIES\": \"${HARNESS_C7_JSON_RETRIES}\",}
   ${HARNESS_C7_SCORING_RETRIES:+\"HARNESS_C7_SCORING_RETRIES\": \"${HARNESS_C7_SCORING_RETRIES}\",}
   ${HARNESS_JUDGE_JSON_POLICY:+\"HARNESS_JUDGE_JSON_POLICY\": \"${HARNESS_JUDGE_JSON_POLICY}\",}
   ${HARNESS_JUDGE_JSON_REGENERATIONS:+\"HARNESS_JUDGE_JSON_REGENERATIONS\": \"${HARNESS_JUDGE_JSON_REGENERATIONS}\",}
   ${HARNESS_PSYCHEVAL_DATA_DIR:+\"HARNESS_PSYCHEVAL_DATA_DIR\": \"${HARNESS_PSYCHEVAL_DATA_DIR}\",}
   ${HARNESS_C7_BUNDLE_FILE:+\"HARNESS_C7_BUNDLE_FILE\": \"${HARNESS_C7_BUNDLE_FILE}\",}
   ${HARNESS_C7_BUNDLE_SHA256:+\"HARNESS_C7_BUNDLE_SHA256\": \"${HARNESS_C7_BUNDLE_SHA256}\",}
   ${HARNESS_C7_WINDOW_ROOT:+\"HARNESS_C7_WINDOW_ROOT\": \"${HARNESS_C7_WINDOW_ROOT}\",}
   ${HARNESS_C7_WINDOW_ID:+\"HARNESS_C7_WINDOW_ID\": \"${HARNESS_C7_WINDOW_ID}\",}
   ${HARNESS_C7_API_BUDGET_ROOT:+\"HARNESS_C7_API_BUDGET_ROOT\": \"${HARNESS_C7_API_BUDGET_ROOT}\",}
   ${HARNESS_R18_ADMISSION_DIR:+\"HARNESS_R18_ADMISSION_DIR\": \"${HARNESS_R18_ADMISSION_DIR}\",}
   ${R16_STAGE_POLICY_FILE:+\"R16_STAGE_POLICY_FILE\": \"${R16_STAGE_POLICY_FILE}\",}
   ${R17_JOB_TOKEN:+\"R17_JOB_TOKEN\": \"${R17_JOB_TOKEN}\",}
   ${NCCL_SOCKET_IFNAME:+\"NCCL_SOCKET_IFNAME\": \"${NCCL_SOCKET_IFNAME}\",}
   ${GLOO_SOCKET_IFNAME:+\"GLOO_SOCKET_IFNAME\": \"${GLOO_SOCKET_IFNAME}\",}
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
   \"OMP_NUM_THREADS\": \"24\",
   \"MKL_NUM_THREADS\": \"24\",
   \"OPENBLAS_NUM_THREADS\": \"24\",
   \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
   \"MASTER_ADDR\": \"${MASTER_ADDR}\",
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
INITIAL_EVAL_ARGS=(--skip-eval-before-train)
if [[ "${HARNESS_C7:-0}" == 1 ]]; then
   INITIAL_EVAL_ARGS=()
fi
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_SUBMIT_ADDRESS}" \
   ${HARNESS_C7_RAY_JOB_ID:+--submission-id "${HARNESS_C7_RAY_JOB_ID}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- "${AGENT_PY}" -m "${ENTRYPOINT}" \
   --resource "{\"actor\": [1, ${NUM_GPUS_TOTAL}], \"rollout\": [1, ${NUM_GPUS_TOTAL}]}" \
   --max-staleness 0 \
   --num-data-storage-units 1 \
   --colocate \
   "${HEALTH_ARGS[@]}" \
   "${INITIAL_EVAL_ARGS[@]}" \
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
    "${MISC_ARGS[@]}" 2>&1 | tee "${EXP_HOME}/log/${MODEL_NAME:-qwen3omni-30b-gspo}-${now}.log"
