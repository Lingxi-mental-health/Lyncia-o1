#!/bin/bash
set -uo pipefail
# No errexit: disconnected log/status probes retry on the next iteration.
# Snapshot a Ray job's logs into a file every 60s (robust to reconnects).
# usage: log_snapshotter.sh <job_id> <out_file>
J=${1:?job_id required}; OUT=${2:?out_file required}
export RAY_ADDRESS=${RAY_ADDRESS:?explicit Ray endpoint required}
RAYBIN=${RAYBIN:-ray}
while true; do
  $RAYBIN job logs "$J" > "$OUT.tmp" 2>/dev/null && mv "$OUT.tmp" "$OUT"
  S=$($RAYBIN job status "$J" 2>/dev/null | grep -oE 'SUCCEEDED|FAILED|STOPPED' | head -1)
  [ -n "$S" ] && { echo "[snapshotter] job $S, final snapshot taken" >> "$OUT"; break; }
  sleep 60
done
