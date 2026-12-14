#!/usr/bin/env bash
# Main benchmark: all 6 Spec-Bench tasks x selected methods for one model.
#
# Usage: MODEL_TAG=l31-8b MODEL_PATH=meta-llama/Llama-3.1-8B bash scripts/run_eval.sh
#   METHODS="vanilla blast"   # override the method list
#   M=14                      # skip budget (blast/clasp)
set -uo pipefail
MODEL_TAG="${MODEL_TAG:?}"; MODEL_PATH="${MODEL_PATH:?}"
GPU="${GPU:-0}"; M="${M:-14}"; MAXNEW="${MAXNEW:-1024}"
METHODS="${METHODS:-vanilla clasp knapspec blast}"
TASKS="${TASKS:-mt_bench gsm8k cnndm nq wmt14 dpr_rag}"
RUN_TAG="${RUN_TAG:-main_${MODEL_TAG}}"
WS="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"

for task in $TASKS; do
  for method in $METHODS; do
    echo "===== $MODEL_TAG / $method / $task ====="
    extra=()
    case "$method" in
      blast) extra=(--skip-budget "$M" --beam-width 8) ;;
      clasp) extra=(--skip-budget "$M") ;;
    esac
    CUDA_VISIBLE_DEVICES=$GPU $PY "$WS/run.py" --method "$method" \
      --model-path "$MODEL_PATH" --model-id "$MODEL_TAG" --run-tag "$RUN_TAG" \
      --task "$task" --max-new-tokens "$MAXNEW" "${extra[@]}"
  done
done

echo "Done. Aggregate with e.g.:"
echo "  python $WS/calc_speed.py --answer results/$RUN_TAG/${MODEL_TAG}-blast-mt_bench.jsonl \\"
echo "                           --base   results/$RUN_TAG/${MODEL_TAG}-vanilla-mt_bench.jsonl"
