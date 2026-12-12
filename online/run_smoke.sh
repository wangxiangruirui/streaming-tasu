#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd -P)
previous=$(dirname "$root")/Stream
repro=$(dirname "$(dirname "$root")")/tasu-reproduction
run=$(mktemp -d "$root/online/smoke.XXXXXX")
cd "$root"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1

python online/test_ctc_stream.py "$previous/phase-a/eval_streaming.py"
manifest="$repro/data/smoke/multitask.jsonl"
python online/streaming_tasu.py --manifest "$manifest" --output "$run/ctc11.jsonl" \
    --ctc-only --check-reference
python online/streaming_tasu.py --manifest "$manifest" --output "$run/ctc5.jsonl" \
    --ctc-only --check-reference --chunk 5 --limit 2
python online/streaming_tasu.py --manifest "$manifest" --output "$run/ctc-small-packets.jsonl" \
    --ctc-only --check-reference --packet-samples 137 --limit 1

if [ "${1:-}" = "check-final" ]; then
    legacy="$previous/phase-b/run_blank_lora_e2"
    python online/streaming_tasu.py --manifest "$manifest" --output "$run/final-probe.jsonl" \
        --limit 3 --ckpt-dir "$legacy/best" \
        --rescore-config "$legacy/eval_best/phase_b_dev_sweep.json" \
        --endpoint probe --minimum-blank-frames 3 --eos-threshold .5
fi

python - "$run" <<'PY'
import json
import math
import sys
from pathlib import Path

run = Path(sys.argv[1])
for name, count in (("ctc11", 16), ("ctc5", 2), ("ctc-small-packets", 1)):
    rows = [json.loads(line) for line in (run / (name + ".jsonl")).read_text().splitlines()]
    finals = [row for row in rows if row["type"] == "final"]
    parity = [row for row in rows if row["type"] == "parity"]
    assert len(finals) == len(parity) == count, (name, len(finals), len(parity))
    assert all(row["reason"] == "audio_eos" for row in finals)
    assert all(math.isfinite(row["max_posterior_delta"]) for row in parity)
    last_audio_sample = {row["id"]: row["audio_samples"] for row in finals}
    assert any(row["type"] == "partial" and row["text"] and
               row["audio_samples"] < last_audio_sample[row["id"]] for row in rows), name
    print(name, "utterances", count, "frames", sum(row["frames"] for row in parity),
          "max posterior delta", max(row["max_posterior_delta"] for row in parity),
          "argmax differences", sum(row["argmax_differences"] for row in parity))
probe_path = run / "final-probe.jsonl"
if probe_path.is_file():
    rows = [json.loads(line) for line in probe_path.read_text().splitlines()]
    finals = [row for row in rows if row["type"] == "final"]
    assert len(finals) == 3 and all("qwen_top" in row and row["reason"] == "audio_eos" for row in finals)
    print("final-probe", "utterances", len(finals), "probes", sum(row["type"] == "eos_probe" for row in rows))
print("ONLINE_SMOKE", run)
PY
