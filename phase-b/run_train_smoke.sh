#!/usr/bin/env bash
set -euo pipefail

phase=$(cd "$(dirname "$0")" && pwd -P)
root=$(dirname "$phase")
repro=$(dirname "$(dirname "$root")")/tasu-reproduction
variant=()
case "${1:-}" in
    '') ;;
    --wait-eos) variant=(--wait-eos) ;;
    *) exit 2 ;;
esac
npus=${TASU_V31_SMOKE_NPUS:-1}
[[ "$npus" =~ ^[1-8]$ ]]
batch=2
if [[ "$npus" == 8 ]]; then batch=4; fi
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HCCL_CONNECT_TIMEOUT=1800
run=$(mktemp -d "$root/smoke/phase-b.XXXXXX")
printf 'Phase B training smoke %s\n' "$run"
head -n "$((npus * batch * 6))" "$repro/data/librispeech/train/multitask.jsonl" > "$run/train.jsonl"
head -n "$((npus * 4))" "$root/phase-a/data/dev-other/multitask.jsonl" > "$run/val.jsonl"
torchrun --standalone --nproc_per_node="$npus" "$phase/train_streaming_blank.py" \
    --train-manifest "$run/train.jsonl" --val-manifest "$run/val.jsonl" --out-dir "$run/train" \
    --epochs 1 --batch-size "$batch" --grad-accum 3 --max-steps 1 --warmup-steps 1 \
    --log-interval 1 --num-workers 1 "${variant[@]}"
grep -q 'Training Complete at step 1 ' "$run/train/STATUS.md"
test -s "$run/train/latest/projector.pt"
test -s "$run/train/latest/trainer_state.pt"
if [[ ${#variant[@]} -gt 0 ]]; then
    test -s "$run/train/latest/wait_control.json"
    test -s "$run/train/latest/wait_output_row.pt"
fi
cd "$root"
python - "$run/train/latest" "${#variant[@]}" <<'PY'
import sys
from pathlib import Path

import torch
import torch_npu

sys.path.insert(0, str(Path.cwd() / "phase-b"))
from eval_phase_b import load_phase_b_model

torch.npu.set_device(0)
model, projector, tokenizer = load_phase_b_model(Path(sys.argv[1]), torch.device("npu:0"))
if int(sys.argv[2]):
    assert tokenizer.convert_tokens_to_ids("<|wait|>") == tokenizer.tasu_wait_token_id
    assert tokenizer.tasu_wait_token_id != tokenizer.eos_token_id
else:
    assert getattr(tokenizer, "tasu_wait_token_id", None) is None
print("Phase B checkpoint reload passed")
PY
printf 'PHASE_B_TRAIN_SMOKE_DONE %s\n' "$run"
