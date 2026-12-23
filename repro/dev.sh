#!/usr/bin/env bash
# Run inside an allocation. The wrappers never submit jobs or select a checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export HCCL_CONNECT_TIMEOUT=1800 PYTHONUNBUFFERED=1
export TASU_SCORE_PY="$PWD/repro/score.py"
projector="$PWD/../../tasu-reproduction/ckpt/half_audio_finetuned/pytorch_model.bin"

usage() {
  echo 'bash repro/dev.sh [--dry-run] train d0|d60|d120|full|mfa10k|full10k AUDIT RUN_ID' >&2
  echo 'bash repro/dev.sh [--dry-run] eval  ARM AUDIT SNAPSHOT OUT   (also raw or dynamic on D0)' >&2
  exit 2
}
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
run() {
  if ((dry)); then printf '%q ' "$@"; printf '\n'; else "$@"; fi
}
[[ $# == 4 && $1 == train || $# == 5 && $1 == eval ]] || usage
action=$1 arm=$2 audit=$3
mode=V4-MFA delay=0 cards=4 accum=6 warmup=200 interval=750 step=00005860
manifest=train.jsonl
model=$arm
bias=()
pre=()
case "$arm" in
  d0|d60|d120)
    delay=${arm#d}
    pre=(--pre-check)
    bias=(--wait-bias 0.5)
    ;;
  raw|dynamic)
    [[ $action == eval ]] || usage
    model=d0
    if [[ $arm == dynamic ]]; then bias=(--dynamic-wait); fi
    ;;
  full) mode=FULL ;;
  full10k|mfa10k)
    if [[ $arm == full10k ]]; then mode=FULL; fi
    cards=8 accum=3 warmup=20 interval=105 step=00000210
    manifest=shortrun_10000.jsonl
    ;;
  *) usage ;;
esac

if [[ $action == train ]]; then
  id=$4
  [[ $id =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || usage
  if [[ -e runs/$id || -L runs/$id ]]; then echo "Existing run: $id" >&2; exit 1; fi
  run python repro/verify.py --audit "$audit" --sources
  run torchrun --standalone --nproc_per_node="$cards" phase-b/run_v4_train.py \
    --run-id "$id" --manifest "$audit/$manifest" --experiment "$mode" --mfa-delay-ms "$delay" \
    --projector-file "$projector" \
    --seed 42 --batch-size 4 --accum "$accum" --epochs 2 --warmup "$warmup" --interval "$interval" "${pre[@]}"
  run python repro/verify.py --snapshot "$model" "runs/$id/checkpoints/step-$step"
else
  snap=$4 out=$5
  run python repro/verify.py --audit "$audit" --sources --snapshot "$model" "$snap"
  run mkdir -- "$out"
  for split in dev-clean dev-other; do
    run bash online/run_v4_eval.sh "$mode" "$audit/$split.jsonl" "$out/$split" \
      "$snap" "$cards" fused-ge 1 "$PWD/phase-a/data/$split/multitask.jsonl" \
      --projector-file "$projector" --warmup-utterances 1 "${bias[@]}"
  done
  run python repro/report.py --audit "$audit" "--$arm" "$out" --snapshot "$snap"
fi
