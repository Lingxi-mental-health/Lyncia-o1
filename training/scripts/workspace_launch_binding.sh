#!/bin/bash
# Sourced by the two GSPO launchers. Workspace bindings take precedence over dotenv.
# With no COUNSELOR_ENGINE_ROOT, native standalone launch defaults are unchanged.
if [[ -n "${COUNSELOR_ENGINE_ROOT:-}" ]]; then
    # Freeze caller identities before the launcher sources its dotenv.
    readonly COUNSELOR_ENGINE_ROOT COUNSELOR_HARNESS_ROOT COUNSELOR_HF_CHECKPOINT
    readonly COUNSELOR_LOAD_CHECKPOINT COUNSELOR_PROMPT_DATA COUNSELOR_EXP_HOME COUNSELOR_LAUNCH_PROBE
    RELAX_DIR="${COUNSELOR_ENGINE_ROOT}"
    HARNESS_DIR="${COUNSELOR_HARNESS_ROOT:?workspace harness root required}"
    HF_CHECKPOINT="${COUNSELOR_HF_CHECKPOINT:?workspace HF checkpoint required}"
    OMNI_HF="${HF_CHECKPOINT}"
    SFT_CKPT="${COUNSELOR_LOAD_CHECKPOINT:?workspace load checkpoint required}"
    LOAD_CKPT="${SFT_CKPT}"
    PROMPT_DATA="${COUNSELOR_PROMPT_DATA:?workspace prompt data required}"
    EXP_HOME="${COUNSELOR_EXP_HOME:?workspace experiment root required}"
    EXP_DIR="${EXP_HOME}"
fi
# Agent settings of the workspace-bound patient/reward/harness roles: COUNSELOR_AGENT_ENV names
# the HARNESS_* variables. They are captured before dotenv, restored after it, and replace the
# matching defaults on the single --agent-env flag (counselor_agent_args). Unset, nothing changes.
if [[ -n "${COUNSELOR_AGENT_ENV:-}" ]]; then
    if [[ -z "${COUNSELOR_AGENT_ENV_PAIRS+x}" ]]; then
        COUNSELOR_AGENT_ENV_PAIRS=""
        for _counselor_key in ${COUNSELOR_AGENT_ENV}; do
            if [[ ! "${_counselor_key}" =~ ^HARNESS_[A-Z0-9_]+$ || -z "${!_counselor_key+x}" ]]; then
                echo "workspace agent setting ${_counselor_key} is not a set HARNESS_* variable" >&2
                exit 2
            fi
            COUNSELOR_AGENT_ENV_PAIRS+="${_counselor_key}=${!_counselor_key}"$'\n'
        done
        readonly COUNSELOR_AGENT_ENV COUNSELOR_AGENT_ENV_PAIRS
    fi
    while IFS= read -r _counselor_pair; do
        [[ -z "${_counselor_pair}" ]] || export "${_counselor_pair?}"
    done <<< "${COUNSELOR_AGENT_ENV_PAIRS}"
fi
# Trainer-owned settings are forwarded too, without allowing dotenv to rewrite them.
# Capture once; the ownership guard below still compares live values with the snapshot.
if [[ -n "${COUNSELOR_ENGINE_ROOT:-}" && -z "${COUNSELOR_TRAINER_ENV_PAIRS+x}" ]]; then
    COUNSELOR_TRAINER_ENV_PAIRS=""
    for _counselor_key in ${COUNSELOR_TRAINER_ENV:-}; do
        if [[ ! "${_counselor_key}" =~ ^HARNESS_[A-Z0-9_]+$ || -z "${!_counselor_key+x}" ]]; then
            echo "workspace trainer setting ${_counselor_key} is not a set HARNESS_* variable" >&2
            exit 2
        fi
        # Role conflicts were checked by the backend; identical settings appear once.
        [[ " ${COUNSELOR_AGENT_ENV:-} " == *" ${_counselor_key} "* ]] && continue
        COUNSELOR_TRAINER_ENV_PAIRS+="${_counselor_key}=${!_counselor_key}"$'\n'
    done
    readonly COUNSELOR_TRAINER_ENV COUNSELOR_TRAINER_ENV_PAIRS
fi
counselor_agent_env() {
    # Default KEY=VALUE pairs minus the workspace-bound keys, then the bound pairs.
    local pair trainer_keys=""
    [[ -z "${COUNSELOR_ENGINE_ROOT:-}" ]] || trainer_keys="${COUNSELOR_TRAINER_ENV:-}"
    for pair in "$@"; do
        [[ " ${COUNSELOR_AGENT_ENV:-} ${trainer_keys} " == *" ${pair%%=*} "* ]] || printf '%s\n' "${pair}"
    done
    [[ -z "${COUNSELOR_AGENT_ENV_PAIRS:-}" ]] || printf '%s' "${COUNSELOR_AGENT_ENV_PAIRS}"
    if [[ -n "${COUNSELOR_ENGINE_ROOT:-}" ]]; then
        printf '%s' "${COUNSELOR_TRAINER_ENV_PAIRS:-}"
    fi
}
counselor_agent_args() {
    # Print an argument list one per line with its --agent-env pairs passed through counselor_agent_env.
    local arg in_env=0 pairs=()
    for arg in "$@"; do
        if [[ "${in_env}" == 1 && "${arg}" == --* ]]; then
            counselor_agent_env ${pairs[@]+"${pairs[@]}"}
            in_env=0
        fi
        if [[ "${in_env}" == 1 ]]; then
            pairs+=("${arg}")
            continue
        fi
        printf '%s\n' "${arg}"
        [[ "${arg}" != "--agent-env" ]] || in_env=1
    done
    [[ "${in_env}" != 1 ]] || counselor_agent_env ${pairs[@]+"${pairs[@]}"}
}
# Behavioral HARNESS_* settings of a workspace-bound launch must be owned: bound by a role
# (COUNSELOR_AGENT_ENV), recorded in the trainer environment (COUNSELOR_TRAINER_ENV), or one of
# the workspace paths below. Anything else from the ambient environment or the dotenv would
# change the job without changing its identity, so the launch is refused. Unbound, nothing changes.
COUNSELOR_INFRASTRUCTURE="HARNESS_DIR HARNESS_EPISODE_DIR"
counselor_harness_pairs() {
    local name
    for name in $(compgen -v HARNESS_); do
        printf '%s=%s\n' "${name}" "${!name}"
    done
}
counselor_ambient_unowned() {
    # Present HARNESS_* names that no role, trainer record or workspace path owns.
    local pair name
    while IFS= read -r pair; do
        name="${pair%%=*}"
        [[ -z "${name}" || " ${COUNSELOR_AGENT_ENV:-} ${COUNSELOR_TRAINER_ENV:-} ${COUNSELOR_INFRASTRUCTURE} " == *" ${name} "* ]] \
            || printf '%s (ambient)\n' "${name}"
    done <<< "$(counselor_harness_pairs)"
}
counselor_dotenv_unowned() {
    # HARNESS_* names added or changed since the snapshot in $1; bound keys and HARNESS_DIR are re-asserted.
    local pair name
    while IFS= read -r pair; do
        name="${pair%%=*}"
        [[ -z "${name}" || " ${COUNSELOR_AGENT_ENV:-} HARNESS_DIR " == *" ${name} "* ]] && continue
        printf '%s\n' "$1" | grep -Fqx -- "${pair}" || printf '%s (dotenv)\n' "${name}"
    done <<< "$(counselor_harness_pairs)"
}
counselor_refuse_unowned() {
    if [[ -n "${1//$'\n'/}" ]]; then
        echo "workspace launch refuses unowned settings:" $1 \
             "(bind them through a role or record them in relax_train.environment)" >&2
        exit 2
    fi
}
counselor_assert_owned() {
    # Called again by the launchers right before --agent-env is built, after every later source/eval.
    [[ -z "${COUNSELOR_ENGINE_ROOT:-}" ]] || counselor_refuse_unowned "$(counselor_dotenv_unowned "${COUNSELOR_HARNESS_BEFORE}")"
}
if [[ -n "${COUNSELOR_ENGINE_ROOT:-}" ]]; then
    if [[ -z "${COUNSELOR_HARNESS_BEFORE+x}" ]]; then
        COUNSELOR_HARNESS_BEFORE="$(counselor_harness_pairs)"
        readonly COUNSELOR_HARNESS_BEFORE
        COUNSELOR_UNOWNED="$(counselor_ambient_unowned)"
        if [[ "${COUNSELOR_LAUNCH_PROBE:-0}" == "1" ]]; then
            # The probe reports what the launch would refuse, including the dotenv, without launching.
            COUNSELOR_UNOWNED+=$'\n'"$( (source "${HARNESS_DIR}/.env" >/dev/null 2>&1 || true
                                         counselor_dotenv_unowned "${COUNSELOR_HARNESS_BEFORE}") )"
        else
            counselor_refuse_unowned "${COUNSELOR_UNOWNED}"
        fi
    else
        counselor_assert_owned
    fi
fi
if [[ "${COUNSELOR_LAUNCH_PROBE:-0}" == "1" ]]; then
    "${COUNSELOR_PROBE_PYTHON:-python3}" - "${RELAX_DIR:?}" "${HARNESS_DIR:?}" "${HF_CHECKPOINT:?}" \
        "${SFT_CKPT:?}" "${PROMPT_DATA:?}" "${EXP_HOME:?}" "${COUNSELOR_AGENT_ENV_PAIRS:-}${COUNSELOR_TRAINER_ENV_PAIRS:-}" "${COUNSELOR_UNOWNED:-}" <<'PY'
import json, sys
from pathlib import Path
keys = ("engine_root", "harness_root", "hf_checkpoint", "load", "prompt_data", "exp_home")
probe = dict(zip(keys, (str(Path(p).resolve()) for p in sys.argv[1:7])))
probe["agent_env"] = dict(line.split("=", 1) for line in sys.argv[7].splitlines() if line)
probe["unowned"] = sorted({line for line in sys.argv[8].splitlines() if line})
print(json.dumps(probe))
PY
fi
