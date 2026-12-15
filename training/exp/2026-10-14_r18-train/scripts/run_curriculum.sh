#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The shared bootstrap fills local judge defaults while discovering patients.
# R18 uses the discovered endpoints only for patient simulation.
unset HARNESS_JUDGE_ENDPOINTS HARNESS_EMOTION_ENDPOINTS HARNESS_EMOTION_MODEL
exec python "$HERE/curriculum.py" "$@"
