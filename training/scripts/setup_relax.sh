#!/usr/bin/env bash
# Leave the public submodule pristine. Prepare a separate, verifiable runtime.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source_dir="${RELAX_SOURCE:-$PWD/third_party/Relax}"
if [[ -z "${RELAX_SOURCE:-}" && ! -e "$source_dir/.git" ]]; then
    git submodule update --init -- third_party/Relax
fi
exec "${PYTHON:-python3}" -m harness_rl.r19_engine \
    --source "$source_dir" --output "${RELAX_DIR:-$PWD/.runtime/Relax}"
