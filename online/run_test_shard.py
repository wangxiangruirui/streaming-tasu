#!/usr/bin/env python3
"""Run one shard of run_full_online_eval.py on local npu:0, auto-finalize when all shards complete, and auto-release held cards."""

import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ONLINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ONLINE))
import run_full_online_eval as full_eval


def all_shards_present(out: Path, num_shards: int) -> bool:
    for split in full_eval.SPLITS:
        for s in range(num_shards):
            if not (out / split / "shards" / f"trace-{s:02d}.jsonl").is_file():
                return False
    return True


def write_morning_summary(out: Path) -> None:
    root = full_eval.ROOT
    summary_path = out / "summary.json"
    if not summary_path.is_file():
        return
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = [
        f"# Morning Summary ({time.strftime('%Y-%m-%d %H:%M:%S')})",
        f"Output: {out}",
        "",
        "## Formal Test Evaluation (fast-beam4, --pace)",
    ]
    for sp, info in data.get("splits", {}).items():
        wer_f = info["wer"]["final"]["wer_percent"]
        wer_q = info["wer"]["qwen_top"]["wer_percent"]
        wer_p = info["wer"]["preview"]["wer_percent"]
        fin = (info.get("online_metrics_summary") or {}).get("finalization") or {}
        eof = fin.get("audio_eof_received_to_final_ms") or {}
        clk = fin.get("audio_clock_end_to_final_ms") or {}
        wl = (info.get("online_metrics_summary") or {}).get("word_latency") or {}
        sw = wl.get("stable_word_visible_minus_reference_end_ms") or {}
        lsw = (info.get("last_subword_latency") or {}).get("last_piece_visible_ms") or {}
        lines.append(
            f"- {sp} (n={info['utterances']}): "
            f"final WER={wer_f:.4f}% | qwen_top={wer_q:.4f}% | preview={wer_p:.4f}% | "
            f"eof->fin P50={eof.get('p50')}ms P95={eof.get('p95')}ms | "
            f"clock_end->fin P50={clk.get('p50')}ms P95={clk.get('p95')}ms | "
            f"last_subword_vis P50={lsw.get('p50')}ms P95={lsw.get('p95')}ms | "
            f"stable_cov={wl.get('stable_word_coverage')} stable_vis_P50={sw.get('p50')}ms"
        )
    comb = data.get("combined_wer", {}).get("final", {})
    if comb:
        lines.append(f"- combined final WER={comb.get('wer_percent', 0.0):.4f}% (errors={comb.get('errors')}/{comb.get('reference_words')})")
    for label, p in (
        ("Full dev-clean (dev-compare.PwHQO9)", root / "online/dev-compare.PwHQO9/summary.md"),
        ("Full dev-other (dev-compare.9Us9t1)", root / "online/dev-compare.9Us9t1/summary.md"),
    ):
        if p.is_file():
            lines.extend(["", f"## {label}", p.read_text(encoding="utf-8").strip()])
    out_md = root / "online/MORNING_SUMMARY.md"
    tmp_md = out_md.with_suffix(".md.tmp")
    tmp_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_md.replace(out_md)


def auto_release_cards_if_done(out: Path) -> None:
    root = full_eval.ROOT
    if not (out / "summary.json").is_file():
        return
    queue_dir = root / "online/shared_queue"
    pending_dir = queue_dir / "pending"
    remaining = list(pending_dir.glob("*.sh")) if pending_dir.is_dir() else []
    if remaining:
        print(f"[SHARD] Keeping cards alive: {len(remaining)} pending task(s) remain.", flush=True)
        return
    # Restore clean eval_online_metrics.py if backup exists (dev-clean-fast / dev-other-fast already done hours ago)
    orig = ONLINE / "eval_online_metrics.py.orig"
    target = ONLINE / "eval_online_metrics.py"
    if orig.is_file():
        tmp = ONLINE / "eval_online_metrics.py.restore.tmp"
        shutil.copy2(orig, tmp)
        tmp.replace(target)
        print("[SHARD] Restored clean online/eval_online_metrics.py from .orig backup.", flush=True)
    release_file = queue_dir / "RELEASE_ALL"
    release_file.write_text(
        f"Auto-released after formal evaluation completed ({out / 'summary.json'}) at {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        encoding="utf-8",
    )
    print(f"[SHARD] Created {release_file}; all held cards will exit cleanly.", flush=True)


def main():
    ap = full_eval.build_arg_parser()
    ap.add_argument("--split", choices=tuple(full_eval.SPLITS.keys()), required=True)
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--auto-release", action="store_true", default=True,
                    help="Touch online/shared_queue/RELEASE_ALL once formal summary.json completes and queue is empty")
    ap.add_argument("--no-auto-release", dest="auto_release", action="store_false")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not 0 <= args.shard_id < args.num_npus:
        ap.error(f"--shard-id must be in [0, {args.num_npus})")

    args.run_dir = args.run_dir.resolve()
    args.annotations = args.annotations.resolve()
    args.latency_script = args.latency_script.resolve()
    checkpoint = args.run_dir / "best"
    rescore = args.run_dir / "eval_best/phase_b_dev_sweep.json"
    out = args.out_dir.resolve() if args.out_dir is not None else (args.run_dir / "online_eval")

    decode_manifest, official_manifest = full_eval.SPLITS[args.split]
    keys = full_eval.manifest_keys(decode_manifest)
    full_eval.verify_coverage(keys, full_eval.manifest_keys(official_manifest), args.split)
    expected = keys[args.shard_id::args.num_npus]

    shards_dir = out / args.split / "shards"
    stable = shards_dir / f"trace-{args.shard_id:02d}.jsonl"
    temp = shards_dir / f".tmp-trace-{args.shard_id:02d}-{os.getpid()}.jsonl"

    command = full_eval.build_worker_command(decode_manifest, temp, checkpoint, rescore, args.shard_id, args)
    dev_idx = command.index("--device") + 1
    command[dev_idx] = args.device

    if args.dry_run:
        print(
            f"DRY_RUN_OK split={args.split} shard={args.shard_id}/{args.num_npus} "
            f"expected_utts={len(expected)} auto_release={args.auto_release} stable={stable}"
        )
        return

    shards_dir.mkdir(parents=True, exist_ok=True)
    already_done = False
    if stable.is_file():
        try:
            full_eval.read_trace(stable, expected, args.pace)
            already_done = True
            print(f"{args.split} shard {args.shard_id}/{args.num_npus}: reuse {len(expected)} validated utterances", flush=True)
        except Exception as err:
            print(f"{args.split} shard {args.shard_id}/{args.num_npus}: re-running ({err})", flush=True)

    if not already_done:
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        last_err = None
        for attempt in (1, 2):
            if temp.exists():
                temp.unlink()
            print(
                f"[SHARD] Running {args.split} shard {args.shard_id}/{args.num_npus} "
                f"({len(expected)} utts, attempt {attempt}/2) on {args.device} -> {stable}",
                flush=True,
            )
            try:
                subprocess.run(command, cwd=full_eval.ROOT, env=env, check=True)
                full_eval.read_trace(temp, expected, args.pace)
                temp.replace(stable)
                print(
                    f"[SHARD] Completed & validated {args.split} shard {args.shard_id}/{args.num_npus} "
                    f"({len(expected)} utts)",
                    flush=True,
                )
                last_err = None
                break
            except Exception as err:
                last_err = err
                print(f"[SHARD] Attempt {attempt}/2 failed: {err}", flush=True)
                if temp.exists():
                    temp.unlink()
                if attempt == 1:
                    time.sleep(5)
        if last_err is not None:
            raise last_err

    if all_shards_present(out, args.num_npus) and not (out / "summary.json").is_file():
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".finalize.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("[SHARD] Another card is already finalizing summary.json; exiting cleanly.", flush=True)
                return
            if not (out / "summary.json").is_file():
                finalize_cmd = [
                    sys.executable, str(ONLINE / "run_full_online_eval.py"),
                    "--run-dir", str(args.run_dir),
                    "--out-dir", str(out),
                    "--annotations", str(args.annotations),
                    "--num-npus", str(args.num_npus),
                    "--latency-script", str(args.latency_script),
                    "--max-sample-diff", str(args.max_sample_diff),
                    "--chunk", str(args.chunk),
                    "--right", str(args.right),
                    "--qwen-beams", str(args.qwen_beams),
                    "--llm-engine", args.llm_engine,
                    "--llm-attn", args.llm_attn,
                    "--static-cache-len", str(args.static_cache_len),
                    "--scoring-mode", args.scoring_mode,
                    "--ctc-rescore-topk", str(args.ctc_rescore_topk),
                    "--stable-candidates", str(args.stable_candidates),
                    "--stable-confirm-blocks", str(args.stable_confirm_blocks),
                ]
                if args.pace:
                    finalize_cmd.append("--pace")
                if args.generation_guards:
                    finalize_cmd.append("--generation-guards")
                if args.dynamic_budget:
                    finalize_cmd.append("--dynamic-budget")
                if args.loop_guard:
                    finalize_cmd.append("--loop-guard")
                if args.agree_fast_path:
                    finalize_cmd.append("--agree-fast-path")
                if args.ctc_speculative:
                    finalize_cmd.append("--ctc-speculative")
                if args.ctc_rescore_only:
                    finalize_cmd.append("--ctc-rescore-only")
                if args.no_warmup:
                    finalize_cmd.append("--no-warmup")
                print("[SHARD] All 12 shards complete! Launching official finalizer:", " ".join(finalize_cmd), flush=True)
                subprocess.run(finalize_cmd, cwd=full_eval.ROOT, check=True)
            write_morning_summary(out)
            if args.auto_release:
                auto_release_cards_if_done(out)


if __name__ == "__main__":
    main()
