#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd -P)
repro=$(dirname "$(dirname "$root")")/tasu-reproduction
ckpt=${1:?Usage: run_dev_compare.sh CHECKPOINT RESCORE_CONFIG [LIMIT] [DEV_SPLIT] [CONFIGS] [EXTRA_FLAGS]}
config=${2:?Missing rescore config}
limit=${3:-32}
split=${4:-dev-clean}
configs=${5:-hf-beam4,beam4,beam2,beam1,budget,loop-guard,guards,agreement,compact,shared-prefix,fast-beam2,fast-beam1,spec-beam1,ctc-rescore}
extra_flags=${6:-}
case "$split" in dev-clean|dev-other) ;; *) exit 2 ;; esac
[[ "$limit" =~ ^[1-9][0-9]*$ ]]
if [[ "$configs" == ,* || "$configs" == *, || "$configs" == *,,* ]]; then
    printf 'Invalid comma-separated configurations: %s\n' "$configs" >&2
    exit 2
fi
IFS=, read -ra selected <<< "$configs"
seen=,
for tag in "${selected[@]}"; do
    case "$tag" in
        hf-beam4|beam4|beam2|beam1|budget|loop-guard|guards|agreement|compact|shared-prefix|audit-compact|audit-shared-prefix|fast-beam4|fast-beam2|fast-beam1|spec-beam1|ctc-rescore|spec-vad12|stable-top2) ;;
        *)
            printf 'Unknown configuration: %s\n' "$tag" >&2
            exit 2
            ;;
    esac
    if [[ "$seen" == *,"$tag",* ]]; then
        printf 'Repeated configuration: %s\n' "$tag" >&2
        exit 2
    fi
    seen+="$tag,"
done

run=$(mktemp -d "$root/online/dev-compare.XXXXXX")
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
printf 'Online comparison output %s (split=%s limit=%s pace=%s)\n' "$run" "$split" "$limit" "${PACE:-0}"
head -n "$limit" "$root/phase-a/data/$split/multitask.jsonl" > "$run/manifest.jsonl"
cd "$root"

pace_args=()
if [[ "${PACE:-0}" == "1" ]]; then
    pace_args+=(--pace)
fi
annot_args=()
if [[ -n "${ANNOTATIONS:-}" ]]; then
    annot_args+=(--annotations "$ANNOTATIONS" --max-sample-diff "${MAX_SAMPLE_DIFF:-16}")
fi
extra_arr=()
if [[ -n "$extra_flags" ]]; then
    read -ra extra_arr <<< "$extra_flags"
fi

decode() {
    local tag=$1
    shift
    printf '\n=== [%s] running ===\n' "$tag"
    python online/streaming_tasu.py --manifest "$run/manifest.jsonl" --output "$run/$tag.jsonl" \
        --ckpt-dir "$ckpt" --rescore-config "$config" "${pace_args[@]}" "${extra_arr[@]}" "$@"
    python online/eval_online_metrics.py --events "$run/$tag.jsonl" "${annot_args[@]}" --output "$run/$tag.metrics.json"
    python - "$run/manifest.jsonl" "$run/$tag.jsonl" "$run/$tag.hyp.tsv" "$tag" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

manifest, transcript, output = map(Path, sys.argv[1:4])
tag = sys.argv[4]
keys = [json.loads(line)["key"] for line in manifest.read_text().splitlines() if line.strip()]
segments = defaultdict(list)
audits = []
allow_multi = tag in ("spec-vad12",)
for line in transcript.read_text().splitlines():
    event = json.loads(line)
    if event["type"] != "final":
        continue
    if not allow_multi:
        assert event["id"] not in segments and event["reason"] == "audio_eos", event
    segments[event["id"]].append((event.get("segment", 0), " ".join(event["text"].split())))
    if "scoring_audit" in event:
        audits.append(event["scoring_audit"])
assert len(set(keys)) == len(keys) and set(keys) == set(segments), "Final transcript coverage changed"
final = {}
for key in keys:
    parts = [text for _, text in sorted(segments[key]) if text]
    final[key] = " ".join(parts)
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
        hf-beam4) decode "$tag" --llm-engine hf --llm-attn eager --qwen-beams 4 --scoring-mode reference ;;
        beam4) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --scoring-mode reference ;;
        beam2) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 2 --scoring-mode reference ;;
        beam1) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 1 --scoring-mode reference ;;
        budget) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --dynamic-budget --scoring-mode reference ;;
        loop-guard) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --loop-guard --scoring-mode reference ;;
        guards) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --generation-guards --scoring-mode reference ;;
        agreement) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --agree-fast-path --scoring-mode reference ;;
        compact) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --scoring-mode compact ;;
        shared-prefix) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --scoring-mode shared-prefix ;;
        audit-compact|audit-shared-prefix) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --scoring-mode "$tag" ;;
        fast-beam4) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 4 --generation-guards --scoring-mode shared-prefix --agree-fast-path ;;
        fast-beam2) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 2 --generation-guards --scoring-mode shared-prefix --agree-fast-path ;;
        fast-beam1) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 1 --generation-guards --scoring-mode shared-prefix --agree-fast-path ;;
        spec-beam1) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 1 --ctc-speculative --generation-guards --scoring-mode shared-prefix --agree-fast-path ;;
        ctc-rescore) decode "$tag" --llm-engine fused-eager --llm-attn sdpa --ctc-rescore-only --scoring-mode shared-prefix ;;
        spec-vad12) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 1 --ctc-speculative --generation-guards --scoring-mode shared-prefix --agree-fast-path --segment-vad --segment-max-s 12 ;;
        stable-top2) decode "$tag" --llm-engine fused-ge --llm-attn sdpa --qwen-beams 1 --ctc-speculative --generation-guards --scoring-mode shared-prefix --agree-fast-path --stable-candidates 2 --stable-confirm-blocks 1 ;;
    esac
done

python - "$run" "${selected[@]}" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "online"))
from eval_online_metrics import quantiles

run = Path(sys.argv[1])
tags = sys.argv[2:]
rows = []
for tag in tags:
    wer = json.loads((run / f"{tag}.wer/summary.json").read_text(encoding="utf-8"))["wer"]["clean"]
    metrics = json.loads((run / f"{tag}.metrics.json").read_text(encoding="utf-8"))
    finals = [
        json.loads(line)
        for line in (run / f"{tag}.jsonl").read_text(encoding="utf-8").splitlines()
        if '"type": "final"' in line or '"type":"final"' in line
    ]
    finals = [e for e in finals if e.get("type") == "final"]
    # Official end-to-end finalization latency: audio_eof_received_to_final_ms (includes final acoustic block).
    eof_ms_all = [
        round(e["elapsed_ms"] - e["audio_eof_elapsed_ms"], 3)
        for e in finals
        if e.get("reason") == "audio_eos"
        and e.get("elapsed_ms") is not None
        and e.get("audio_eof_elapsed_ms") is not None
    ]
    eof_ms_steady = eof_ms_all[1:] if len(eof_ms_all) > 1 else eof_ms_all
    cold0_eof_ms = round(eof_ms_all[0], 1) if eof_ms_all else None

    # Stage breakdown timings (inside FinalDecoder).
    gen_ms = [e["generate_ms"] for e in finals if "generate_ms" in e]
    gen_ms_steady = gen_ms[1:] if len(gen_ms) > 1 else gen_ms
    rr_ms = [e["rerank_ms"] for e in finals if "rerank_ms" in e]
    fin_decode_ms = [e["final_decode_ms"] for e in finals if "final_decode_ms" in e]
    fin_decode_steady = fin_decode_ms[1:] if len(fin_decode_ms) > 1 else fin_decode_ms
    ms_per_step = [e["decode_ms_per_step"] for e in finals if e.get("decode_steps", 0) > 0 and "decode_ms_per_step" in e]
    steps = [e["decode_steps"] for e in finals if "decode_steps" in e]
    agree = [bool(e.get("qwen_ctc_top1_agree")) for e in finals]
    spec_full = [bool(e["spec_full_accept"]) for e in finals if "spec_full_accept" in e]
    spec_rate = [float(e["spec_accept_rate"]) for e in finals if "spec_accept_rate" in e]
    max_beam_lens = [max(e["qwen_beam_lengths"]) for e in finals if e.get("qwen_beam_lengths")]

    def q(vals, key):
        s = quantiles(vals)
        return s[key] if s else None

    eof_metric = metrics["finalization"].get("audio_eof_received_to_final_ms")
    clock_metric = metrics["finalization"].get("audio_clock_end_to_final_ms")
    wl = metrics.get("word_latency", {})

    row = {
        "tag": tag,
        "wer_clean": round(wer["wer_percent"], 4),
        "errors": wer["substitutions"] + wer["deletions"] + wer["insertions"],
        "ref_words": wer["reference_words"],
        "finals": len(finals),
        # Primary official finalization latency: audio_eof_received_to_final_ms (all + cold0 + steady [1:]).
        "cold0_eof_ms": cold0_eof_ms,
        "eof_to_final_p50_ms": eof_metric["p50"] if eof_metric else q(eof_ms_all, "p50"),
        "eof_to_final_p90_ms": eof_metric["p90"] if eof_metric else q(eof_ms_all, "p90"),
        "eof_to_final_p95_ms": eof_metric["p95"] if eof_metric else q(eof_ms_all, "p95"),
        "eof_to_final_max_ms": round(max(eof_ms_all), 1) if eof_ms_all else None,
        "steady_eof_to_final_p50_ms": q(eof_ms_steady, "p50"),
        "steady_eof_to_final_p95_ms": q(eof_ms_steady, "p95"),
        "steady_eof_to_final_max_ms": round(max(eof_ms_steady), 1) if eof_ms_steady else None,
        "audio_clock_end_to_final_p50_ms": clock_metric["p50"] if clock_metric else None,
        "audio_clock_end_to_final_p95_ms": clock_metric["p95"] if clock_metric else None,
        # Stage breakdown timings (excluding final acoustic block).
        "final_decode_p50_ms": q(fin_decode_ms, "p50"),
        "final_decode_p95_ms": q(fin_decode_ms, "p95"),
        "steady_final_decode_p50_ms": q(fin_decode_steady, "p50"),
        "gen_p50_ms": q(gen_ms, "p50"),
        "gen_p95_ms": q(gen_ms, "p95"),
        "steady_gen_p50_ms": q(gen_ms_steady, "p50"),
        "steady_gen_max_ms": round(max(gen_ms_steady), 1) if gen_ms_steady else None,
        "ms_per_step_p50": q(ms_per_step, "p50"),
        "avg_decode_steps": round(sum(steps) / len(steps), 2) if steps else None,
        "max_beam_len": max(max_beam_lens) if max_beam_lens else None,
        "rerank_p50_ms": q(rr_ms, "p50"),
        "rerank_p90_ms": q(rr_ms, "p90"),
        "agree_rate": round(sum(agree) / len(agree), 4) if agree else None,
        "spec_full_accept_rate": round(sum(spec_full) / len(spec_full), 4) if spec_full else None,
        "spec_avg_accept_rate": round(sum(spec_rate) / len(spec_rate), 4) if spec_rate else None,
        "normalized_erasure": round(metrics["stability"]["normalized_erasure"], 4)
        if metrics["stability"]["normalized_erasure"] is not None else None,
        "stable_revoked_words": metrics["stability"]["stable_revoked_words"],
        "stable_word_coverage": round(wl["stable_word_coverage"], 4)
        if wl.get("stable_word_coverage") is not None else None,
    }
    rows.append(row)

(run / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

header = (
    "| tag | WER% | err | cold0 eof | eof->fin P50 | eof->fin P95 | steady P50 | steady P95 | "
    "steady max | final_dec P50 | gen P50 | ms/tok | avg_st | rr P50 | spec_full |"
)
sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
lines = [header, sep]
def fmt(v, suffix=""):
    return "-" if v is None else f"{v}{suffix}"
for r in rows:
    lines.append(
        f"| {r['tag']} | {r['wer_clean']:.4f}% | {r['errors']} | "
        f"{fmt(r['cold0_eof_ms'])} | {fmt(r['eof_to_final_p50_ms'])} | {fmt(r['eof_to_final_p95_ms'])} | "
        f"{fmt(r['steady_eof_to_final_p50_ms'])} | {fmt(r['steady_eof_to_final_p95_ms'])} | "
        f"{fmt(r['steady_eof_to_final_max_ms'])} | {fmt(r['final_decode_p50_ms'])} | "
        f"{fmt(r['gen_p50_ms'])} | {fmt(r['ms_per_step_p50'])} | {fmt(r['avg_decode_steps'])} | "
        f"{fmt(r['rerank_p50_ms'])} | {fmt(r['spec_full_accept_rate'])} |"
    )
table = "\n".join(lines) + "\n"
(run / "summary.md").write_text(table, encoding="utf-8")
print("\n=== DEV COMPARE SUMMARY ===")
print(table)
PY

printf 'DEV_COMPARE_DONE %s\n' "$run"
