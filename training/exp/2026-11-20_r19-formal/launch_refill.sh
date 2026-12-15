#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || exit 2
mode=$1
update=$2
expected_sha=$3
export RENDEZVOUS_ID=$4
[[ "$mode" == formal || "$mode" == refill-acceptance ]] || exit 2
[[ "$update" =~ ^[0-9]+$ && "$expected_sha" =~ ^[0-9a-f]{40}$ && "$RENDEZVOUS_ID" =~ ^[a-zA-Z0-9-]+$ ]] || exit 2
cd "$(dirname "$0")/../.."
python=/workspace/relax_env/relax/bin/python
output=$("$python" - "$mode" "$update" <<'PY'
import sys
from harness_rl.r19_refill_handoff import recipe
print(recipe(int(sys.argv[2]), acceptance=sys.argv[1] == 'refill-acceptance')['deployment']['output_root'])
PY
)
args=(--mode "$mode" --start-stage C5 --config "$output/recipe.json" --expected-sha "$expected_sha")
if [[ "$mode" == formal ]]; then
    args+=(--load "$output/C5/checkpoints" --resume-update "$update")
fi
exec "$python" -m harness_rl.r19_launch "${args[@]}"
