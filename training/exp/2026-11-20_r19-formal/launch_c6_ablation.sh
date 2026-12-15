#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/../.."
[[ $# == 3 && "$1" =~ ^[0-9a-f]{40}$ && "$2" =~ ^[0-9]+$ && "$3" =~ ^[a-zA-Z0-9-]+$ ]]
export RENDEZVOUS_ID=$3
root=/workspace/artifacts/r19_c6_nodrtulu_from100_20261129
python=/workspace/relax_env/relax/bin/python
exec "$python" -m harness_rl.r19_launch --mode formal --start-stage C6 \
    --config "$root/recipe.json" --load "$root/C6/checkpoints" \
    --resume-update "$2" --expected-sha "$1"
