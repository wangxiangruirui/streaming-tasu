#!/usr/bin/env bash
set -euo pipefail

# TASU-Stream v4 (interleave-v1) explicit workflow launcher.
# Writes strictly under Stream_v3.1/runs/<run_id>/ and never touches Phase B artifacts.

PHASE_B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(dirname "$PHASE_B")
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HCCL_CONNECT_TIMEOUT=1800

usage() {
  cat >&2 <<'EOF'
Usage:
  bash phase-b/run_v4_pipeline.sh test
  bash phase-b/run_v4_pipeline.sh audit-pilot <OUT_DIR>
  bash phase-b/run_v4_pipeline.sh audit-full <MFA_DIR> <OUT_DIR> [SHORTRUN_COUNT=0]
  bash phase-b/run_v4_pipeline.sh check <RUN_ID> <MANIFEST> [--check-fast]
  bash phase-b/run_v4_pipeline.sh smoke <RUN_ID> <MANIFEST> [V4-MFA|FULL]
  bash phase-b/run_v4_pipeline.sh overfit32 <RUN_ID> <PILOT32_MANIFEST> [EPOCHS=30]
  bash phase-b/run_v4_pipeline.sh train <RUN_ID> <MANIFEST> <V4-MFA|FULL> <NPUS> [BATCH] [ACCUM] [EPOCHS] [WARMUP] [INTERVAL] [--pre-check]
EOF
  exit 2
}

MODE=${1:-}
[[ -n "$MODE" ]] || usage
shift

case "$MODE" in
  test)
    python -m unittest discover -s "$ROOT/phase-b" -p 'test_v4_*.py' -v
    python -m unittest discover -s "$ROOT/full-test-clean/driver" -p 'test_v4_*.py' -v
    python -m unittest discover -s "$ROOT/online" -p 'test_*.py' -v
    ;;

  audit-pilot)
    OUT=${1:?Missing OUT_DIR}
    python -u "$PHASE_B/v4_data.py" --pilot --out "$OUT"
    ;;

  audit-full)
    MFA_DIR=${1:?Missing MFA_DIR}
    OUT=${2:?Missing OUT_DIR}
    SHORTRUN=${3:-0}
    shift 2
    if [[ $# -gt 0 ]]; then shift; fi
    python -u "$PHASE_B/v4_data.py" --mfa-dir "$MFA_DIR" --out "$OUT" --shortrun-count "$SHORTRUN" "$@"
    ;;

  check)
    RUN_ID=${1:?Missing RUN_ID}
    MANIFEST=${2:?Missing MANIFEST}
    shift 2
    python -u "$PHASE_B/run_v4_train.py" \
      --experiment V4-MFA --run-id "$RUN_ID" --manifest "$MANIFEST" \
      --check-only "$@"
    ;;

  check-off)
    MANIFEST=${1:?Missing MANIFEST}
    OUT=${2:?Missing OUT_JSON}
    COUNT=${3:-32}
    python -u "$ROOT/online/verify_off_parity.py" \
      --manifest "$MANIFEST" --count "$COUNT" --output "$OUT"
    ;;

  smoke)
    RUN_ID=${1:?Missing RUN_ID}
    MANIFEST=${2:?Missing MANIFEST}
    EXP=${3:-V4-MFA}
    python -u "$PHASE_B/run_v4_train.py" \
      --experiment "$EXP" --run-id "$RUN_ID" --manifest "$MANIFEST" \
      --epochs 2 --batch-size 2 --accum 1 --warmup 1 --interval 2 \
      --stop-after 2 --check-reload --pre-check --post-replay 2
    ;;

  overfit32)
    RUN_ID=${1:?Missing RUN_ID}
    MANIFEST=${2:?Missing PILOT32_MANIFEST}
    EPOCHS=${3:-30}
    python -u "$PHASE_B/run_v4_train.py" \
      --experiment V4-MFA --run-id "$RUN_ID" --manifest "$MANIFEST" \
      --epochs "$EPOCHS" --batch-size 4 --accum 2 --warmup 5 --interval 20 \
      --check-reload --post-replay 32
    ;;

  train)
    RUN_ID=${1:?Missing RUN_ID}
    MANIFEST=${2:?Missing MANIFEST}
    EXP=${3:?Missing V4-MFA|FULL}
    NPUS=${4:?Missing NPUS}
    BATCH=${5:-4}
    ACCUM=${6:-3}
    EPOCHS=${7:-2}
    WARMUP=${8:-200}
    INTERVAL=${9:-750}
    EXTRA=()
    if (( $# > 9 )); then
      [[ $# == 10 && ${10} == --pre-check && "$EXP" == V4-MFA ]] || usage
      EXTRA+=(--pre-check)
    fi
    if [[ "$NPUS" == "1" ]]; then
      python -u "$PHASE_B/run_v4_train.py" \
        --experiment "$EXP" --run-id "$RUN_ID" --manifest "$MANIFEST" \
        --epochs "$EPOCHS" --batch-size "$BATCH" --accum "$ACCUM" \
        --warmup "$WARMUP" --interval "$INTERVAL" "${EXTRA[@]}"
    else
      torchrun --standalone --nproc_per_node="$NPUS" "$PHASE_B/run_v4_train.py" \
        --experiment "$EXP" --run-id "$RUN_ID" --manifest "$MANIFEST" \
        --epochs "$EPOCHS" --batch-size "$BATCH" --accum "$ACCUM" \
        --warmup "$WARMUP" --interval "$INTERVAL" "${EXTRA[@]}"
    fi
    ;;

  *)
    usage
    ;;
esac
