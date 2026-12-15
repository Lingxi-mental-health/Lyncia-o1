#!/usr/bin/env bash
set -euo pipefail
cd "${HARNESS_DIR:?}"
export HARNESS_PATIENT_ENDPOINTS="${PATIENT_ENDPOINTS:?}"
if [[ "${R19_RUN_MODE:?}" == refill-acceptance ]]; then
    exec python3 -m harness_rl.r19_refill_acceptance run --config "${R19_RUN_CONFIG:?}"
fi
if [[ "${R19_RUN_MODE:?}" == acceptance ]]; then
    exec python3 -m harness_rl.r19_acceptance run
fi
if [[ "$R19_RUN_MODE" == c5-acceptance ]]; then
    exec python3 -m harness_rl.r19_acceptance run --stage C5
fi
if [[ "$R19_RUN_MODE" == c4-acceptance ]]; then
    exec python3 -m harness_rl.r19_acceptance run --stage C4
fi
if [[ "$R19_RUN_MODE" == generation-probe ]]; then
    exec python3 -m harness_rl.r19_generation_probe --launch
fi
if [[ "$R19_RUN_MODE" == formal && "$R19_START_STAGE" == C6 ]] &&
    python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["experiment"] != "r19_c6_no_drtulu")' "$R19_RUN_CONFIG"; then
    for resume in 99 100; do
        if (( resume >= R19_RESUME_UPDATE )); then
            python3 -m harness_rl.r19_train --config "$R19_RUN_CONFIG" --stage C6 --launch --load "$R19_RESUME_LOAD" --resume-update "$resume"
        fi
    done
    if (( R19_RESUME_UPDATE <= 101 )); then
        PYTHONPATH="$HARNESS_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 "$HARNESS_DIR/exp/2026-11-20_r19-formal/review_refill_acceptance.py" --c6-ablation --update 99 --publish
        export R19_RESUME_UPDATE=101
    fi
fi
if [[ "$R19_RUN_MODE" == formal && "$R19_START_STAGE" == C6 ]] &&
    python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["experiment"] != "r19_c6_drtulu_s299")' "$R19_RUN_CONFIG"; then
    review_args=()
    if [[ "$(basename "$(dirname "$R19_RUN_CONFIG")")" == r19_c6_route_audit_20261203 ]]; then
        review_args+=(--fresh)
    elif [[ "$(basename "$(dirname "$R19_RUN_CONFIG")")" == r19_c6_eval_scoped_20261203 ]]; then
        review_args+=(--fresh --restart)
    fi
    start=199
    if [[ "$(basename "$(dirname "$R19_RUN_CONFIG")")" == r19_c6_s233_recovery_20261203 ]]; then
        start=224
        if (( R19_RESUME_UPDATE == 225 )); then
            python3 -m exp.2026-11-20_r19-formal.evaluate_recovered_s225 --launch
        fi
    fi
    for resume in "$start" "$((start+1))"; do
        if (( resume >= R19_RESUME_UPDATE )); then
            python3 -m harness_rl.r19_train --config "$R19_RUN_CONFIG" --stage C6 --launch --load "$R19_RESUME_LOAD" --resume-update "$resume"
        fi
    done
    if (( R19_RESUME_UPDATE <= start+2 )); then
        PYTHONPATH="$HARNESS_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 "$HARNESS_DIR/exp/2026-11-20_r19-formal/review_refill_acceptance.py" --c6-continuation --update "$start" --publish ${review_args[@]:+"${review_args[@]}"}
        export R19_RESUME_UPDATE=$((start+2))
    fi
fi
first=${R19_START_STAGE:?}
[[ "$first" =~ ^C[1-6]$ ]] || exit 2
for (( n=${first#C}; n<=6; n++ )); do
    args=(--config "${R19_RUN_CONFIG:?}" --stage "C$n" --launch)
    if [[ "C$n" == "$first" && -n "${R19_RESUME_LOAD:-}" ]]; then
        args+=(--load "$R19_RESUME_LOAD" --resume-update "${R19_RESUME_UPDATE:?}")
    elif [[ "$n" == 4 && -n "${R19_HANDOFF125_LOAD:-}" ]]; then
        args+=(--load "$R19_HANDOFF125_LOAD" --resume-update 124)
    elif (( n>1 )); then
        args+=(--load "${EXP_HOME}/C$((n-1))/checkpoints")
    fi
    python3 -m harness_rl.r19_train "${args[@]}"
done
python3 - <<'PY'
import os
from pathlib import Path
from harness_rl.r19_train import load_config
from harness_rl.r19_journal import Journal
from harness_rl.r19_recovery import verify_checkpoint
config = load_config(Path(os.environ['R19_RUN_CONFIG']))
stage = Path(config['deployment']['output_root']) / 'C6'
verify_checkpoint(Journal(stage / 'restricted-curriculum'), stage / 'checkpoints', config['updates']['C6'] - 1)
PY
