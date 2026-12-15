#!/usr/bin/env python3
"""Run full online LibriSpeech decoding and scoring with a finished Phase B run."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ONLINE = Path(__file__).resolve().parent
ROOT = ONLINE.parent
REPRO = ROOT.parents[1] / "tasu-reproduction"
FULL_CLEAN = ROOT / "full-test-clean"
TEST_OTHER = REPRO / "data/test-other-full/multitask.jsonl"
MULTITASK = FULL_CLEAN / "runtime/Multitask"
SCORER = REPRO / "bench-tools/score.py"
ACOUSTIC = FULL_CLEAN / "assets/best_streaming_ctc.pt"
TOKENS = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/SenseVoiceSmall/tokens.json")
SPLITS = {
    "test-clean": (FULL_CLEAN / "data/multitask.jsonl", FULL_CLEAN / "data/official_manifest.jsonl"),
    "test-other": (TEST_OTHER, TEST_OTHER),
}
HYPOTHESES = {"preview": "preview", "qwen_top": "qwen_top", "final": "text", "ctc_greedy": "ctc_greedy"}
GATES_WITH_NO_QWEN = {"ctc_blank_gate", "vad_silence_gate"}


def manifest_keys(path):
    keys = []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                row = json.loads(line)
                key = row["key"]
                if not isinstance(key, str) or not key or any(ch.isspace() for ch in key):
                    raise ValueError(f"Invalid recording ID in {path}: {key!r}")
                if row.get("endpoint_samples"):
                    raise ValueError(f"{key} has interior endpoints in the utterance-based benchmark")
                keys.append(key)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError(f"Empty manifest or duplicate recording IDs in {path}")
    return keys


def verify_coverage(expected, observed, label):
    missing = set(expected) - set(observed)
    unexpected = set(observed) - set(expected)
    if missing or unexpected:
        raise ValueError(
            f"{label}: expected {len(expected)} IDs, got {len(observed)}. "
            f"Missing {len(missing)} {sorted(missing)[:6]}; unexpected {len(unexpected)} {sorted(unexpected)[:6]}"
        )


def hypotheses(event):
    result = {}
    for name, field in HYPOTHESES.items():
        if field == "qwen_top" and field not in event and event.get("source") in GATES_WITH_NO_QWEN:
            result[name] = ""
            continue
        value = event.get(field)
        if not isinstance(value, str):
            raise ValueError(f"{event['id']} final event lacks text field {field!r}")
        result[name] = " ".join(value.splitlines())
    return result


def read_trace(path, keys, pace):
    """Validate shard completeness before allowing reuse, with or without merge."""
    expected = set(keys)
    entries = {}
    finals = {}
    revisions = {}
    frames = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            key = event["id"]
            if key not in expected or key in finals:
                raise ValueError(f"{path}: unexpected ID or event after its final: {key}")
            if event.get("segment") != 0 or event.get("type") not in ("partial", "final"):
                raise ValueError(f"{path}: expected single-segment audio-end replay for {key}")
            if event.get("replay_paced") is not pace:
                raise ValueError(f"{path}: pacing differs for {key}")
            revision = event.get("revision")
            if type(revision) is not int or revision <= revisions.get(key, 0):
                raise ValueError(f"{path}: non-increasing event revision for {key}")
            revisions[key] = revision
            entries.setdefault(key, []).append(line)
            if event["type"] == "partial":
                frame_tokens = event.get("ctc_frame_token_ids")
                if not isinstance(frame_tokens, list) or not frame_tokens or any(type(i) is not int for i in frame_tokens):
                    raise ValueError(f"{path}: missing or invalid CTC timing trace for {key}")
                frames[key] += len(frame_tokens)
            else:
                if event.get("reason") != "audio_eos" or not isinstance(event.get("source"), str):
                    raise ValueError(f"{path}: expected an audio end and a final-decoding source for {key}")
                if frames[key] != event.get("frames"):
                    raise ValueError(f"{path}: CTC timing trace length differs from the final frame count for {key}")
                values = hypotheses(event)
                finals[key] = (values, event.get("source"))
    verify_coverage(keys, finals, path)
    return entries, finals


def sha256(path):
    fingerprint = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            fingerprint.update(chunk)
    return fingerprint.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_worker_command(decode_manifest, output_path, checkpoint, rescore, shard, args):
    dynamic_budget = bool(args.dynamic_budget or args.generation_guards)
    loop_guard = bool(args.loop_guard or args.generation_guards)
    command = [
        sys.executable, str(ONLINE / "streaming_tasu.py"),
        "--manifest", str(decode_manifest), "--output", str(output_path),
        "--ckpt-dir", str(checkpoint), "--rescore-config", str(rescore),
        "--checkpoint", str(ACOUSTIC),
        "--device", f"npu:{shard}", "--num-shards", str(args.num_npus), "--shard-id", str(shard),
        "--chunk", str(args.chunk), "--right", str(args.right),
        "--qwen-beams", str(args.qwen_beams),
        "--llm-engine", args.llm_engine,
        "--llm-attn", args.llm_attn,
        "--static-cache-len", str(args.static_cache_len),
        "--scoring-mode", args.scoring_mode,
        "--ctc-rescore-topk", str(args.ctc_rescore_topk),
        "--stable-candidates", str(args.stable_candidates),
        "--stable-confirm-blocks", str(args.stable_confirm_blocks),
        "--endpoint", "audio-eos",
        "--ctc-timing-trace",
    ]
    if dynamic_budget:
        command.append("--dynamic-budget")
    if loop_guard:
        command.append("--loop-guard")
    if args.agree_fast_path:
        command.append("--agree-fast-path")
    if args.ctc_speculative:
        command.append("--ctc-speculative")
    if args.ctc_rescore_only:
        command.append("--ctc-rescore-only")
    if args.no_warmup:
        command.append("--no-warmup")
    if args.pace:
        command.append("--pace")
    return command


def record_config(out, checkpoint, rescore, args):
    # A reused best/ directory can be overwritten by another training run.
    checkpoint_files = sorted(path for path in checkpoint.rglob("*") if path.is_file())
    # The optimizer state is not an input to decoding.
    inputs = [path for path in checkpoint_files if path.name != "trainer_state.pt"]
    inputs += [rescore, ACOUSTIC, TOKENS]
    inputs += [
        ONLINE / name
        for name in ("streaming_tasu.py", "ctc_stream.py", "final_decoder.py", "npu_fast_qwen.py", "subtitles.py")
    ]
    inputs += [ROOT / "phase-b/eval_phase_b.py", ROOT / "phase-b/blank_psd.py",
               ROOT / "phase-a/eval_streaming.py", ROOT / "phase-a/sweep_rescore.py"]
    for decode, official in SPLITS.values():
        inputs.append(decode)
        if official != decode:
            inputs.append(official)
    config = {
        "schema": 2,
        "num_npus": args.num_npus,
        "paced": args.pace,
        "chunk": args.chunk,
        "right": args.right,
        "qwen_beams": args.qwen_beams,
        "llm_engine": args.llm_engine,
        "llm_attn": args.llm_attn,
        "static_cache_len": args.static_cache_len,
        "dynamic_budget": bool(args.dynamic_budget or args.generation_guards),
        "loop_guard": bool(args.loop_guard or args.generation_guards),
        "agree_fast_path": bool(args.agree_fast_path),
        "scoring_mode": args.scoring_mode,
        "ctc_speculative": bool(args.ctc_speculative),
        "ctc_rescore_only": bool(args.ctc_rescore_only),
        "ctc_rescore_topk": args.ctc_rescore_topk,
        "stable_candidates": args.stable_candidates,
        "stable_confirm_blocks": args.stable_confirm_blocks,
        "warmup": not bool(args.no_warmup),
        "endpoint": "audio_eos",
        "ctc_timing_trace": True,
        "input_sha256": {str(path): sha256(path) for path in inputs},
    }
    path = out / "decode_config.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError(
                f"Decode inputs or settings changed since {path} was created; "
                "pass a fresh --out-dir to preserve the existing baseline"
            )
    else:
        write_json(path, config)
    return config


def run_shards(decode_manifest, keys, out, checkpoint, rescore, args):
    npu_count = args.num_npus
    pace = args.pace
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    key_groups = [keys[shard::npu_count] for shard in range(npu_count)]
    stable_paths = [shards / f"trace-{shard:02d}.jsonl" for shard in range(npu_count)]
    pending = []
    for shard, (path, expected) in enumerate(zip(stable_paths, key_groups)):
        try:
            read_trace(path, expected, pace)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"{out.name} shard {shard}: running ({error})", flush=True)
            pending.append(shard)
        else:
            print(f"{out.name} shard {shard}: reuse {len(expected)} validated utterances", flush=True)

    with tempfile.TemporaryDirectory(prefix=".inference-", dir=shards) as work:
        processes = []
        failed = []
        env = dict(os.environ, OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                   PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        try:
            for shard in pending:
                temp = Path(work) / f"trace-{shard:02d}.jsonl"
                command = build_worker_command(decode_manifest, temp, checkpoint, rescore, shard, args)
                log_path = shards / f"worker-{shard:02d}.log"
                with log_path.open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                processes.append((shard, process, temp, log_path))

            for shard, process, temp, log_path in processes:
                if process.wait():
                    failed.append(f"shard {shard} exit {process.returncode}; inspect {log_path}")
                    continue
                try:
                    read_trace(temp, key_groups[shard], pace)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    failed.append(f"shard {shard} incomplete: {error}; inspect {log_path}")
                    continue
                temp.replace(stable_paths[shard])
                print(f"{out.name} shard {shard}: completed {len(key_groups[shard])}", flush=True)
        finally:
            for _, process, _, _ in processes:
                if process.poll() is None:
                    process.terminate()
            for _, process, _, _ in processes:
                process.wait()
        if failed:
            raise RuntimeError("; ".join(failed))

    all_entries = {}
    all_finals = {}
    for path, expected in zip(stable_paths, key_groups):
        entries, finals = read_trace(path, expected, pace)
        all_entries.update(entries)
        all_finals.update(finals)
    verify_coverage(keys, all_finals, out)
    trace = out / "events.jsonl"
    temporary = trace.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for key in keys:
            stream.writelines(all_entries[key])
    temporary.replace(trace)
    return trace, all_finals


def evaluate_split(split, checkpoint, rescore, folder, args):
    decode, official = SPLITS[split]
    keys = manifest_keys(decode)
    verify_coverage(keys, manifest_keys(official), split)
    if len(keys) < args.num_npus:
        raise ValueError(f"{split} has fewer recordings than assigned cards")
    folder.mkdir(parents=True, exist_ok=True)
    trace, finals = run_shards(decode, keys, folder, checkpoint, rescore, args)
    measurements = {}
    for name in HYPOTHESES:
        pred = folder / f"{name}.hyp.tsv"
        with pred.open("w", encoding="utf-8", newline="\n") as stream:
            for key in keys:
                stream.write(f"{key}\t{finals[key][0][name]}\n")
        report = folder / "wer" / name
        subprocess.run([
            sys.executable, str(SCORER), "wer", "--manifest", str(official), "--pred", str(pred),
            "--upstream", str(MULTITASK), "--wer-char", "1", "--out-dir", str(report),
        ], check=True)
        measurements[name] = json.loads((report / "summary.json").read_text(encoding="utf-8"))["wer"]["clean"]

    metrics = folder / "online_metrics.json"
    subprocess.run([
        sys.executable, str(ONLINE / "eval_online_metrics.py"),
        "--events", str(trace), "--annotations", str(args.annotations),
        "--max-sample-diff", str(args.max_sample_diff), "--output", str(metrics),
    ], check=True)
    online_metrics = json.loads(metrics.read_text(encoding="utf-8"))
    last_subword = folder / "last_subword_latency.json"
    latency = score_latency([trace], official, args, last_subword, len(keys))
    return {
        "utterances": len(keys), "wer": measurements,
        "final_sources": dict(Counter(source for _, source in finals.values())),
        "online_metrics": str(metrics),
        "online_metrics_summary": {
            "finalization": online_metrics.get("finalization"),
            "stability": online_metrics.get("stability"),
            "word_latency": online_metrics.get("word_latency"),
        },
        "last_subword_latency_json": str(last_subword),
        "last_subword_latency": latency,
    }


def score_latency(traces, official, args, output, expected):
    subprocess.run([
        sys.executable, str(args.latency_script), "--events", *map(str, traces),
        "--annotations", str(args.annotations), "--tokens", str(TOKENS),
        "--manifest", str(official), "--max-sample-diff", str(args.max_sample_diff),
        "--output", str(output),
    ], check=True)
    latency = json.loads(output.read_text(encoding="utf-8"))
    coverage = latency["coverage"]
    expected_coverage = {
        "utterances": expected, "traced_utterances": expected, "annotated_utterances": expected,
        "evaluated_utterances": expected, "audio_length_verified_utterances": expected,
        "paced_evaluated_utterances": expected if args.pace else 0,
        "empty_alignments": 0, "missing_alignments": 0, "segmented_utterances": 0,
        "unfinished_utterances": 0, "annotation_sample_mismatches": 0, "missing_token_traces": 0,
    }
    mismatches = {key: (coverage.get(key), value) for key, value in expected_coverage.items()
                  if coverage.get(key) != value}
    if mismatches or latency["unexpected_trace_ids"]:
        raise ValueError(f"Incomplete last-subword coverage in {output}: {mismatches}; "
                         f"unexpected IDs {latency['unexpected_trace_ids'][:6]}")
    words = coverage["matched_words"]
    audio = latency["last_piece_audio_ms"]
    visible = latency["last_piece_visible_ms"]
    if not words or not audio or audio["n"] != words or (args.pace and (not visible or visible["n"] != words)):
        raise ValueError(f"Missing word timing samples in {output}")
    return {name: latency[name] for name in (
        "coverage", "reference_word_match_rate", "last_piece_audio_ms",
        "last_piece_visible_ms", "last_piece_simulated_visible_ms",
    )}


def combined_wer(splits):
    results = {}
    for name in HYPOTHESES:
        arms = [item["wer"][name] for item in splits.values()]
        counts = {field: sum(metrics[field] for metrics in arms)
                  for field in ("reference_words", "substitutions", "deletions", "insertions")}
        errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
        results[name] = {**counts, "errors": errors, "wer_percent": 100 * errors / counts["reference_words"]}
    return results


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True, help="Phase B run containing best/ and eval_best/")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Independent output directory (defaults to <run-dir>/online_eval; pass a new path to preserve baselines)")
    ap.add_argument("--annotations", type=Path, required=True, help="LibriSpeech word alignments for both test splits")
    ap.add_argument("--num-npus", type=int, choices=range(1, 9), default=8)
    ap.add_argument("--latency-script", type=Path, default=ONLINE / "eval_last_subword.py")
    ap.add_argument("--pace", action="store_true", help="Replay on the audio clock for measured wall-clock latency")
    ap.add_argument("--max-sample-diff", type=int, default=16,
                    help="Allowed |trace_samples - alignment_samples| tolerance (16 samples = 1 ms at 16 kHz)")
    ap.add_argument("--chunk", type=int, default=11)
    ap.add_argument("--right", type=int, default=1)
    ap.add_argument("--qwen-beams", type=int, default=4)
    ap.add_argument("--llm-engine", choices=("fused-ge", "fused-eager", "hf"), default="fused-ge")
    ap.add_argument("--llm-attn", choices=("sdpa", "eager"), default="sdpa")
    ap.add_argument("--static-cache-len", type=int, default=1024)
    ap.add_argument("--generation-guards", action="store_true",
                    help="Enable both --dynamic-budget and --loop-guard")
    ap.add_argument("--dynamic-budget", action="store_true",
                    help="Cap Qwen max_new_tokens dynamically from CTC greedy token count")
    ap.add_argument("--loop-guard", action="store_true",
                    help="Prevent repetitive loops during Qwen generation")
    ap.add_argument("--agree-fast-path", action="store_true",
                    help="Skip rescoring when top Qwen and top CTC outputs agree")
    ap.add_argument("--scoring-mode",
                    choices=("reference", "compact", "shared-prefix", "audit-compact", "audit-shared-prefix"),
                    default="reference")
    ap.add_argument("--ctc-speculative", action="store_true",
                    help="Use CTC top-1 text as lossless speculative draft (requires --qwen-beams 1)")
    ap.add_argument("--ctc-rescore-only", action="store_true",
                    help="Skip Qwen autoregressive generation and rescore CTC N-best only")
    ap.add_argument("--ctc-rescore-topk", type=int, default=8)
    ap.add_argument("--stable-candidates", type=int, default=3)
    ap.add_argument("--stable-confirm-blocks", type=int, default=2)
    ap.add_argument("--no-warmup", action="store_true", help="Skip synthetic end-to-end NPU startup warmup")
    return ap


def main():
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.max_sample_diff < 0:
        ap.error("--max-sample-diff must be >= 0")
    if min(args.chunk, args.qwen_beams, args.static_cache_len, args.ctc_rescore_topk,
           args.stable_candidates, args.stable_confirm_blocks) < 1 or args.right < 0:
        ap.error("Invalid chunk/right/beam/cache/stability parameter")
    if args.ctc_speculative and args.ctc_rescore_only:
        ap.error("--ctc-speculative and --ctc-rescore-only are mutually exclusive")
    if args.ctc_speculative and args.qwen_beams != 1:
        ap.error("--ctc-speculative requires --qwen-beams 1")
    if args.ctc_speculative and args.llm_engine == "hf":
        ap.error("--ctc-speculative requires --llm-engine fused-ge or fused-eager")
    args.run_dir = args.run_dir.resolve()
    args.annotations = args.annotations.resolve()
    args.latency_script = args.latency_script.resolve()
    checkpoint = args.run_dir / "best"
    rescore = args.run_dir / "eval_best/phase_b_dev_sweep.json"
    if not checkpoint.is_dir() or not (checkpoint / "projector.pt").is_file() or not (checkpoint / "lora").is_dir():
        ap.error(f"Missing selected Phase B projector or adapter in {checkpoint}")
    for path in (rescore, args.annotations, args.latency_script, ACOUSTIC, TOKENS):
        if not path.is_file():
            ap.error(f"Missing required input: {path}")

    import fcntl

    out = args.out_dir.resolve() if args.out_dir is not None else (args.run_dir / "online_eval")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = record_config(out, checkpoint, rescore, args)
        result = {
            "decode_config": config,
            "annotations": {"path": str(args.annotations), "sha256": sha256(args.annotations), "max_sample_diff": args.max_sample_diff},
            "splits": {},
        }
        for split in SPLITS:
            result["splits"][split] = evaluate_split(split, checkpoint, rescore, out / split, args)
            result["combined_wer"] = combined_wer(result["splits"])
            write_json(out / "summary.json", result)
        combined_manifest = out / "official_test_manifest.jsonl"
        manifests = [official for _, official in SPLITS.values()]
        combined_manifest.write_text(
            "".join(path.read_text(encoding="utf-8").rstrip("\n") + "\n" for path in manifests),
            encoding="utf-8",
        )
        combined_count = sum(split["utterances"] for split in result["splits"].values())
        if len(manifest_keys(combined_manifest)) != combined_count:
            raise ValueError("Combined official evaluation manifest has inconsistent coverage")
        combined_latency = out / "last_subword_latency.json"
        result["combined_last_subword_latency"] = score_latency(
            [out / split / "events.jsonl" for split in SPLITS],
            combined_manifest, args, combined_latency, combined_count,
        )
        result["combined_last_subword_latency_json"] = str(combined_latency)
        write_json(out / "summary.json", result)
        print(f"ONLINE_EVAL_DONE {out}", flush=True)


if __name__ == "__main__":
    main()
