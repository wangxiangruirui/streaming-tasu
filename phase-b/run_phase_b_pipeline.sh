#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=1800

PHASE_B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(dirname "$PHASE_B")
NPUS=${TASU_V31_NPUS:-4}
BATCH_SIZE=8
if [[ "$NPUS" == 8 ]]; then BATCH_SIZE=4; fi
TRAIN_MAN=/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/data/librispeech/train/multitask.jsonl
VAL_MAN="$PHASE_B/../phase-a/data/dev-other/multitask.jsonl"
OUT_DIR="$PHASE_B/run_blank_lora_e2"
TRAIN_VARIANT=()
case "${1:-}" in
  "") ;;
  --wait-eos)
    OUT_DIR="$PHASE_B/run_blank_lora_wait_eos_e2"
    TRAIN_VARIANT=(--wait-eos)
    ;;
  *)
    printf 'Usage: %s [--wait-eos]\n' "$0" >&2
    exit 2
    ;;
esac

if [[ -e "$OUT_DIR/config.json" ]]; then
  printf 'Phase B already has a training run in %s
' "$OUT_DIR" >&2
  exit 1
fi
mkdir -p "$OUT_DIR"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting Phase B DDP Training ===" | tee -a "$OUT_DIR/STATUS.md"

torchrun --standalone --nproc_per_node="$NPUS" "$PHASE_B/train_streaming_blank.py" \
  --train-manifest "$TRAIN_MAN" \
  --val-manifest "$VAL_MAN" \
  --out-dir "$OUT_DIR" \
  --epochs 2 \
  --batch-size "$BATCH_SIZE" \
  --grad-accum 3 \
  --lr-proj 5e-5 \
  --lr-lora 1e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --warmup-steps 200 \
  --eval-interval 750 \
  --log-interval 50 \
  --num-workers 4 \
  --pure-blank-prob 0.07 \
  --trunc-prob 0.18 \
  --min-blank-run 3 "${TRAIN_VARIANT[@]}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting Phase B Post-Training Full 4-Split Evaluation ===" | tee -a "$OUT_DIR/STATUS.md"
python "$PHASE_B/run_phase_b_eval.py" --ckpt-dir "$OUT_DIR/best" --eval-root "$OUT_DIR/eval_best" --num-npus "$NPUS"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Phase B Full 4-Split Evaluation Complete ===" | tee -a "$OUT_DIR/STATUS.md"

if [[ ${#TRAIN_VARIANT[@]} -eq 0 ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting Full Online ASR Replay (test-clean, test-other) ===" | tee -a "$OUT_DIR/STATUS.md"
  python "$ROOT/online/run_full_online_eval.py" --run-dir "$OUT_DIR" --num-npus "$NPUS" --pace \
    --annotations "$ROOT/online/data/librispeech-test-word-alignment.jsonl"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Full Online ASR Replay Complete ===" | tee -a "$OUT_DIR/STATUS.md"
fi
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === PHASE B PIPELINE COMPLETE ===" | tee -a "$OUT_DIR/STATUS.md"
