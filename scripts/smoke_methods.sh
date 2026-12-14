#!/usr/bin/env bash
# Per-method smoke test — checks that every method runs end to end with
# 2 samples / 64 new tokens. Results land in results/smoke_<tag>/.
#
# Usage: MODEL_TAG=l31-8b MODEL_PATH=meta-llama/Llama-3.1-8B M=14 bash scripts/smoke_methods.sh
set -uo pipefail
MODEL_TAG="${MODEL_TAG:?}"; MODEL_PATH="${MODEL_PATH:?}"; M="${M:-14}"
GPU="${GPU:-0}"; TASK="${TASK:-mt_bench}"; N=2; MAXNEW=64
WS="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
OUT="$WS/results/smoke_${MODEL_TAG}"; mkdir -p "$OUT"

run_core () {  # $1=method, rest = extra args
  local m="$1"; shift; local AF="$OUT/${MODEL_TAG}-${m}-${TASK}.jsonl"
  echo "===== SMOKE $m ====="
  CUDA_VISIBLE_DEVICES=$GPU $PY "$WS/run.py" --method "$m" \
    --model-path "$MODEL_PATH" --model-id "$MODEL_TAG" --run-tag "smoke_${MODEL_TAG}" \
    --task "$TASK" --source spec_bench --limit $N --max-new-tokens $MAXNEW \
    --answer-file "$AF" "$@" \
    && { n=$(wc -l < "$AF"); echo ">>> $m PASS ($n lines)"; } || echo ">>> $m FAIL"
}

run_core vanilla
run_core clasp --skip-budget "$M"
run_core blast --skip-budget "$M" --beam-width 8
run_core knapspec --coefficients 1,1,1

echo; echo "===== SMOKE summary ====="; ls -la "$OUT"
