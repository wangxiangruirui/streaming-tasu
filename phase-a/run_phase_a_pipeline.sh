#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

PHASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
FULL_TC=$PHASE/../full-test-clean
NPUS=${TASU_V31_NPUS:-4}
TEST_OTHER=/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/data/test-other-full/multitask.jsonl
STATUS="$PHASE/STATUS.md"

log_status() {
  local ts
  ts=$(date "+%Y-%m-%d %H:%M:%S")
  printf '[%s] %s\n' "$ts" "$1" | tee -a "$STATUS"
}

run_if_missing() {
  local out_dir="$1"
  shift
  if [[ -f "$out_dir/official-tasu/summary.json" && -f "$out_dir/candidates.jsonl" ]]; then
    log_status "SKIP (already complete): $out_dir"
    return 0
  fi
  log_status "START: $out_dir"
  python "$PHASE/run_sharded.py" --out-dir "$out_dir" --num-npus "$NPUS" "$@"
  log_status "DONE:  $out_dir"
}

mkdir -p "$PHASE/runs"
log_status "=== Phase A Full Pipeline Started (PID $$) ==="

DEV_CLEAN="$PHASE/data/dev-clean/multitask.jsonl"
DEV_OTHER="$PHASE/data/dev-other/multitask.jsonl"

run_if_missing "$PHASE/runs/dev-clean-base" --manifest "$DEV_CLEAN" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 1.0 --max-new-tokens 200 --dump-candidates
run_if_missing "$PHASE/runs/dev-other-base" --manifest "$DEV_OTHER" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 1.0 --max-new-tokens 200 --dump-candidates

run_if_missing "$PHASE/runs/dev-clean-hyg-lp05" --manifest "$DEV_CLEAN" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 0.5 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --dump-candidates
run_if_missing "$PHASE/runs/dev-other-hyg-lp05" --manifest "$DEV_OTHER" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 0.5 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --dump-candidates

run_if_missing "$PHASE/runs/dev-clean-hyg-lp00" --manifest "$DEV_CLEAN" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 0.0 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --dump-candidates
run_if_missing "$PHASE/runs/dev-other-hyg-lp00" --manifest "$DEV_OTHER" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 0.0 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --dump-candidates

run_if_missing "$PHASE/runs/dev-clean-hyg-greedy" --manifest "$DEV_CLEAN" --batch-size 8 --num-beams 1 --num-return-sequences 1 --length-penalty 1.0 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --dump-candidates
run_if_missing "$PHASE/runs/dev-other-hyg-greedy" --manifest "$DEV_OTHER" --batch-size 8 --num-beams 1 --num-return-sequences 1 --length-penalty 1.0 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --dump-candidates

run_if_missing "$PHASE/runs/dev-clean-psd080" --manifest "$DEV_CLEAN" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 0.5 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --psd-blank-threshold 0.80 --dump-candidates
run_if_missing "$PHASE/runs/dev-clean-psd070" --manifest "$DEV_CLEAN" --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 0.5 --max-new-tokens 200 --budget-alpha 1.4 --budget-beta 12 --loop-guard --pure-blank-gate --psd-blank-threshold 0.70 --dump-candidates

log_status "START: CPU Rescoring Sweep & Dev Selection"
python "$PHASE/select_best_dev.py"
log_status "DONE:  CPU Rescoring Sweep & Dev Selection"

mapfile -t WINNER_FLAGS < <(python -c "import json; d=json.load(open('$PHASE/best_selection.json')); print('\n'.join(d['winner_flags']))")
log_status "LOCKED WINNER FLAGS: ${WINNER_FLAGS[*]}"

run_if_missing "$PHASE/runs/test-clean-base" \
  --manifest "$FULL_TC/data/multitask.jsonl" \
  --official-manifest "$FULL_TC/data/official_manifest.jsonl" \
  --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 1.0 --max-new-tokens 200 --dump-candidates

run_if_missing "$PHASE/runs/test-clean-locked" \
  --manifest "$FULL_TC/data/multitask.jsonl" \
  --official-manifest "$FULL_TC/data/official_manifest.jsonl" \
  --batch-size 8 "${WINNER_FLAGS[@]}" --dump-candidates

python "$PHASE/sweep_rescore.py" apply \
  --candidates "$PHASE/runs/test-clean-locked/candidates.jsonl" \
  --manifest "$FULL_TC/data/official_manifest.jsonl" \
  --config "$PHASE/best_rescore_config.json" \
  --out-dir "$PHASE/runs/test-clean-locked/rescored"
log_status "DONE:  test-clean-locked rescored"

run_if_missing "$PHASE/runs/test-other-base" \
  --manifest "$TEST_OTHER" \
  --batch-size 8 --num-beams 4 --num-return-sequences 4 --length-penalty 1.0 --max-new-tokens 200 --dump-candidates

run_if_missing "$PHASE/runs/test-other-locked" \
  --manifest "$TEST_OTHER" \
  --batch-size 8 "${WINNER_FLAGS[@]}" --dump-candidates

python "$PHASE/sweep_rescore.py" apply \
  --candidates "$PHASE/runs/test-other-locked/candidates.jsonl" \
  --manifest "$TEST_OTHER" \
  --config "$PHASE/best_rescore_config.json" \
  --out-dir "$PHASE/runs/test-other-locked/rescored"
log_status "DONE:  test-other-locked rescored"

python "$PHASE/build_summary.py"
log_status "=== PHASE A PIPELINE COMPLETE ==="
