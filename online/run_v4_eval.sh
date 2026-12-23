#!/usr/bin/env bash
set -euo pipefail

# Sharded online replay + official WeNet scoring for V4-MFA, FULL, and OFF arms.

ONLINE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(dirname "$ONLINE")
REPRO=$(dirname "$(dirname "$ROOT")")/tasu-reproduction
SCORE_PY="${TASU_SCORE_PY:-$REPRO/bench-tools/score.py}"
if [[ -z "${TASU_SCORE_PY:-}" && ! -f "$SCORE_PY" && -f "$ROOT/full-test-clean/runtime/Multitask/utils/wenet_compute_cer.py" ]]; then
  SCORE_PY="$ROOT/repro/score.py"
fi
if [[ -n "${TASU_SCORE_PY:-}" && ! -f "$SCORE_PY" ]]; then
  echo "Missing TASU_SCORE_PY: $SCORE_PY" >&2
  exit 1
fi
QWEN_DIR="/aistor/sjtu/hpc_stor01/home/yangyi/model/Qwen2.5-1.5B-Instruct"

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

usage() {
  cat >&2 <<'EOF'
Usage:
  bash online/run_v4_eval.sh <MODE:V4-MFA|FULL|OFF> <MANIFEST> <OUT_DIR> [SNAPSHOT_DIR|none] [NPUS=1] [BACKEND=native] [PACE=0|1] [OFFICIAL_MANIFEST=auto]
EOF
  exit 2
}

MODE=${1:-}
MANIFEST=${2:-}
OUT_DIR=${3:-}
SNAPSHOT=${4:-none}
NPUS=${5:-1}
BACKEND=${6:-native}
PACE=${7:-0}
OFFICIAL=${8:-auto}
if [[ $# -ge 8 ]]; then shift 8; else shift $#; fi

[[ -n "$MODE" && -n "$MANIFEST" && -n "$OUT_DIR" ]] || usage
mkdir -p "$OUT_DIR/shards"
OUT_DIR=$(cd "$OUT_DIR" && pwd -P)

EXTRA=("$@")
if [[ "$SNAPSHOT" != "none" ]]; then
  EXTRA+=(--snapshot "$SNAPSHOT")
fi
if [[ "$PACE" == "1" ]]; then
  EXTRA+=(--pace)
fi

PIDS=()
SHARD_FILES=()
CACHE_BASE="/tmp/v4_ascend_cache_$$"
trap 'rm -rf "$CACHE_BASE"' EXIT
for ((s=0; s<NPUS; s++)); do
  DEV="npu:$s"
  SHARD_OUT="$OUT_DIR/shards/events.shard${s}.jsonl"
  SHARD_CACHE="$CACHE_BASE/s${s}"
  mkdir -p "$SHARD_CACHE"
  SHARD_FILES+=("$SHARD_OUT")
  ASCEND_CACHE_PATH="$SHARD_CACHE" \
  python -u "$ONLINE/run_v4_replay.py" \
    --mode "$MODE" \
    --manifest "$MANIFEST" \
    --output "$SHARD_OUT" \
    --backend "$BACKEND" \
    --num-shards "$NPUS" \
    --shard-id "$s" \
    --device "$DEV" \
    "${EXTRA[@]}" >"$OUT_DIR/shards/worker${s}.log" 2>&1 &
  PIDS+=($!)
done

RC=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    RC=1
  fi
done
if [[ "$RC" != "0" ]]; then
  echo "One or more replay shards failed; see $OUT_DIR/shards/worker*.log" >&2
  exit 1
fi

EVAL_ARGS=(
  --manifest "$MANIFEST"
  --events "${SHARD_FILES[@]}"
  --output-dir "$OUT_DIR/score"
  --mode "$MODE"
)
if [[ "$OFFICIAL" != "auto" ]]; then
  EVAL_ARGS+=(--official-manifest "$OFFICIAL")
fi
if [[ -f "$SCORE_PY" ]]; then
  EVAL_ARGS+=(--score-py "$SCORE_PY")
fi
if [[ "$MODE" == "V4-MFA" && -d "$QWEN_DIR" ]]; then
  EVAL_ARGS+=(--tokenizer "$QWEN_DIR")
fi

python -u "$ONLINE/eval_v4.py" "${EVAL_ARGS[@]}"
