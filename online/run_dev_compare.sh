#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd -P)
repro=$(dirname "$(dirname "$root")")/tasu-reproduction
ckpt=${1:?Usage: run_dev_compare.sh CHECKPOINT RESCORE_CONFIG [LIMIT] [DEV_SPLIT] [CONFIGS]}
config=${2:?Missing rescore config}
limit=${3:-32}
split=${4:-dev-clean}
configs=${5:-beam4,beam2,beam1,guards,agreement}
case "$split" in dev-clean|dev-other) ;; *) exit 2 ;; esac
[[ "$limit" =~ ^[1-9][0-9]*$ ]]
if [[ "$configs" == ,* || "$configs" == *, || "$configs" == *,,* ]]; then
    printf 'Invalid comma-separated configurations: %s\n' "$configs" >&2
    exit 2
fi
IFS=, read -ra selected <<< "$configs"
seen=,
for tag in "${selected[@]}"; do
    case "$tag" in beam4|beam2|beam1|guards|agreement|audit-compact|audit-shared-prefix) ;; *)
        printf 'Unknown configuration: %s\n' "$tag" >&2
        exit 2
    esac
    if [[ "$seen" == *,"$tag",* ]]; then
        printf 'Repeated configuration: %s\n' "$tag" >&2
        exit 2
    fi
    seen+="$tag,"
done
run=$(mktemp -d "$root/online/dev-compare.XXXXXX")
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
printf 'Online comparison output %s\n' "$run"
head -n "$limit" "$root/phase-a/data/$split/multitask.jsonl" > "$run/manifest.jsonl"
cd "$root"

decode() {
    local tag=$1
    shift
    python online/streaming_tasu.py --manifest "$run/manifest.jsonl" --output "$run/$tag.jsonl" \
        --ckpt-dir "$ckpt" --rescore-config "$config" "$@"
    python online/eval_online_metrics.py --events "$run/$tag.jsonl" --output "$run/$tag.metrics.json"
    python - "$run/manifest.jsonl" "$run/$tag.jsonl" "$run/$tag.hyp.tsv" "$tag" <<'PY'
import json
import sys
from pathlib import Path

manifest, transcript, output = map(Path, sys.argv[1:4])
tag = sys.argv[4]
keys = [json.loads(line)["key"] for line in manifest.read_text().splitlines() if line.strip()]
final = {}
audits = []
for line in transcript.read_text().splitlines():
    event = json.loads(line)
    if event["type"] != "final":
        continue
    assert event["id"] not in final and event["reason"] == "audio_eos", event
    final[event["id"]] = " ".join(event["text"].split())
    if "scoring_audit" in event:
        audits.append(event["scoring_audit"])
assert len(set(keys)) == len(keys) and set(keys) == set(final), "Final transcript coverage changed"
output.write_text("".join(f"{key}\t{final[key]}\n" for key in keys), encoding="utf-8")
if tag.startswith("audit-"):
    sys.path.insert(0, str(Path.cwd() / "online"))
    from eval_online_metrics import quantiles

    terms = ("reference_ms", "alternate_ms", "llm_score_max_abs_delta")
    audit = {
        "backend": tag.removeprefix("audit-"),
        "finals": len(final),
        "audited_finals": len(audits),
        **{term: quantiles([item[term] for item in audits]) for term in terms},
        "largest_llm_score_abs_delta": max((item["llm_score_max_abs_delta"] for item in audits), default=None),
        "same_final_text": sum(item["same_final_text"] for item in audits),
        "same_final_source": sum(item["same_final_source"] for item in audits),
    }
    transcript.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
PY
    python "$repro/bench-tools/score.py" wer --manifest "$run/manifest.jsonl" \
        --pred "$run/$tag.hyp.tsv" --upstream "$root/full-test-clean/runtime/Multitask" \
        --wer-char 1 --out-dir "$run/$tag.wer"
}

for tag in "${selected[@]}"; do
    case "$tag" in
        beam4) decode "$tag" --qwen-beams 4 ;;
        beam2) decode "$tag" --qwen-beams 2 ;;
        beam1) decode "$tag" --qwen-beams 1 ;;
        guards) decode "$tag" --qwen-beams 4 --generation-guards ;;
        agreement) decode "$tag" --qwen-beams 4 --agree-fast-path ;;
        audit-compact|audit-shared-prefix) decode "$tag" --qwen-beams 4 --scoring-mode "$tag" ;;
    esac
done
printf 'DEV_COMPARE_DONE %s\n' "$run"
