#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
MODE=${1:-smoke}
TASU_V31_NPUS=${2:-4}
SMOKE_ROWS=${TASU_V31_SMOKE_ROWS:-16}
PHASE_A="$ROOT/phase-a"
ASSETS=${TASU_V31_ASSETS:-$ROOT/full-test-clean/assets}

if [[ $# -gt 2 || ! "$TASU_V31_NPUS" =~ ^[1-8]$ || ! "$SMOKE_ROWS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Usage: %s {smoke|a-base|a|b|all} [NPU_COUNT=4]\n' "$0" >&2
  exit 2
fi
export TASU_V31_NPUS TASU_V31_ASSETS="$ASSETS"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false

for required in best_streaming_ctc.pt recipe.json v31_stream.py v31_lookahead.py; do
  test -s "$ASSETS/$required"
done

run_base() {
  local out=$1 decode_manifest=$2 official_manifest=$3
  python "$PHASE_A/run_sharded.py" \
    --manifest "$decode_manifest" --official-manifest "$official_manifest" \
    --out-dir "$out" --num-npus "$TASU_V31_NPUS" \
    --batch-size 8 --num-beams 4 --num-return-sequences 4 \
    --length-penalty 1.0 --max-new-tokens 200 --dump-candidates
}

case "$MODE" in
  smoke)
    if (( SMOKE_ROWS < TASU_V31_NPUS )); then
      printf 'Smoke needs at least one utterance per assigned card.\n' >&2
      exit 2
    fi
    mkdir -p "$ROOT/smoke"
    run_dir=$(mktemp -d "$ROOT/smoke/run.XXXXXXXX")
    printf 'Smoke output %s\n' "$run_dir"
    head -n "$SMOKE_ROWS" "$PHASE_A/data/dev-clean/multitask.jsonl" > "$run_dir/manifest.jsonl"
    run_base "$run_dir/eval" "$run_dir/manifest.jsonl" "$run_dir/manifest.jsonl"
    ;;
  a-base)
    dev_clean="$PHASE_A/data/dev-clean/multitask.jsonl"
    run_base "$PHASE_A/runs/dev-clean-base" "$dev_clean" "$dev_clean"
    ;;
  a)
    bash "$PHASE_A/run_phase_a_pipeline.sh"
    ;;
  b)
    bash "$ROOT/phase-b/run_phase_b_pipeline.sh"
    ;;
  all)
    bash "$PHASE_A/run_phase_a_pipeline.sh"
    bash "$ROOT/phase-b/run_phase_b_pipeline.sh"
    ;;
  *)
    printf 'Unknown mode %s\n' "$MODE" >&2
    exit 2
    ;;
esac
