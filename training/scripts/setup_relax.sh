#!/usr/bin/env bash
# Prepare the Relax training engine used for Lyncia-o1 (R19, C6-S199).
#
# The engine is the public Relax repository pinned at its fork point plus two
# patches shipped in this repository:
#
#   1. patches/relax/0001-lyncia-o1-engine.patch
#        17 engine changes made on top of the fork point (rollout resume,
#        SGLang context budget, eval lifecycle, LoRA, SFT tokenizer loading,
#        Qwen3-Omni model fix). After this patch, relax/ is byte-identical to
#        the engine revision the run was built on.
#   2. patches/relax/r19-difficulty.patch
#        Runtime hooks that route rollout, evaluation and data loading through
#        harness_rl (difficulty curriculum, recoverable rollout, refill
#        scheduling). Its expected pre-image hashes are in r19-difficulty.json.
#
# The script is idempotent: it refuses to run on a modified tree it does not
# recognise, and does nothing if both patches are already applied.
set -euo pipefail

TRAINING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELAX_DIR="${TRAINING_DIR}/third_party/Relax"
BASE_COMMIT="4899b8f3a90489840a736897b4c341d87c6267cf"
PATCH_ENGINE="${TRAINING_DIR}/patches/relax/0001-lyncia-o1-engine.patch"
PATCH_R19="${TRAINING_DIR}/patches/relax/r19-difficulty.patch"
PREIMAGES="${TRAINING_DIR}/patches/relax/r19-difficulty.json"

log() { printf '[setup_relax] %s\n' "$*"; }
die() { printf '[setup_relax] ERROR: %s\n' "$*" >&2; exit 1; }

cd "${TRAINING_DIR}/.."
git submodule update --init training/third_party/Relax

head="$(git -C "${RELAX_DIR}" rev-parse HEAD)"
[[ "${head}" == "${BASE_COMMIT}" ]] \
  || die "Relax is at ${head:0:12}, expected fork point ${BASE_COMMIT:0:8}. Run: git submodule update --init"

# r19-difficulty is always applied last, so if it reverses cleanly both are in place.
if git -C "${RELAX_DIR}" apply --reverse --check "${PATCH_R19}" 2>/dev/null; then
  log "both patches already applied; nothing to do"
  exit 0
fi

if [[ -n "$(git -C "${RELAX_DIR}" status --porcelain)" ]]; then
  die "third_party/Relax has local changes that are not the Lyncia-o1 patches; reset it first"
fi

log "applying engine patch"
git -C "${RELAX_DIR}" apply --index "${PATCH_ENGINE}"

log "checking r19-difficulty pre-images"
python3 - "${RELAX_DIR}" "${PREIMAGES}" <<'PY'
import hashlib, json, pathlib, sys
root, manifest = pathlib.Path(sys.argv[1]), json.loads(pathlib.Path(sys.argv[2]).read_text())
bad = [f for f, h in manifest["preimages"].items()
       if hashlib.sha256((root / f).read_bytes()).hexdigest() != h]
if bad:
    sys.exit("pre-image mismatch: " + ", ".join(bad))
print("[setup_relax] pre-images match")
PY

log "applying r19-difficulty patch"
git -C "${RELAX_DIR}" apply --index "${PATCH_R19}"

log "done: $(git -C "${RELAX_DIR}" diff --cached --shortstat)"
log "install the engine into your GPU environment, e.g.: pip install -e ${RELAX_DIR}"
