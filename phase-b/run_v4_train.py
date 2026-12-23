#!/usr/bin/env python3
"""TASU-Stream v4 (interleave-v1) training, Step 0 manifest freeze, and Step 2/3/4 checks CLI.

Supports both single-device execution and multi-NPU DDP via ``torchrun --standalone``.
Never loads Phase B checkpoints or modifies existing Phase B directories.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

PHASE_B = Path(__file__).resolve().parent
STREAM_ROOT = PHASE_B.parent
FULL_TC = STREAM_ROOT / "full-test-clean"
ONLINE = STREAM_ROOT / "online"

for p in (PHASE_B, FULL_TC / "driver", FULL_TC / "assets", FULL_TC / "runtime/Multitask", ONLINE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import torch_npu
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch_npu.npu.config.allow_internal_format = False
except ImportError:
    torch_npu = None

from tasu_v31_acoustic import (
    AcousticStream,
    EXPECTED_ACOUSTIC_SHA256,
    StreamingFeatureExtractor,
    load_acoustic,
    read_pcm,
)
from v4_checks import DEFAULT_CACHE_THRESHOLDS, check_real
from v4_data import IndexedManifest
from v4_manifest import (
    ACOUSTIC_CKPT,
    INIT_PROJECTOR,
    MULTITASK,
    QWEN_DIR,
    SV_DIR,
    compute_identity,
    write_run_manifest,
)
from v4_model import FULL, V4, build_model
from v4_train import DEFAULT_LR, load_snapshot, train


def seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "npu" and torch_npu is not None:
        torch.npu.manual_seed_all(seed)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def init_device_and_dist(requested_device: str | None) -> tuple[torch.device, int, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if requested_device:
        device = torch.device(requested_device)
    elif torch_npu is not None and torch.npu.is_available():
        device = torch.device(f"npu:{local_rank}")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if device.type == "npu":
        torch.npu.set_device(device)
    elif device.type == "cuda":
        torch.cuda.set_device(device)

    if world > 1:
        backend = "hccl" if device.type == "npu" else ("nccl" if device.type == "cuda" else "gloo")
        dist.init_process_group(backend=backend)
    return device, rank, local_rank, world


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", choices=(V4, FULL), default=V4)
    ap.add_argument("--run-id", required=True, help="Unique run identifier (writes strictly under runs/<run_id>)")
    ap.add_argument("--run-root", type=Path, default=STREAM_ROOT / "runs")
    ap.add_argument("--manifest", type=Path, required=True, help="Audited training JSONL produced by v4_data.py")
    ap.add_argument("--mfa-delay-ms", type=int, default=0,
                    help="V4-MFA only: delay training word targets before assigning blocks")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accum", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--interval", type=int, default=750)
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--check-reload", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr-projector", type=float, default=DEFAULT_LR["projector"])
    ap.add_argument("--lr-lora", type=float, default=DEFAULT_LR["lora"])
    ap.add_argument("--lr-control", type=float, default=DEFAULT_LR["control"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--check-only", action="store_true", help="Freeze manifest and run Step 2 check_real only")
    ap.add_argument("--check-snapshot", type=Path, default=None,
                    help="Optional trained v4 snapshot dir to load before --check-only")
    ap.add_argument("--pre-check", action="store_true", help="Run check_real on utterance 0 before step 0")
    ap.add_argument("--check-count", type=int, default=1, help="Utterances to verify in --check-only mode")
    ap.add_argument("--check-fast", action="store_true",
                    help="In --check-only mode, merge LoRA and verify FastQwenEngine eager cache parity")
    ap.add_argument("--check-fast-ge", action="store_true",
                    help="In --check-only mode, merge LoRA and verify compiled torchair GE FastQwenEngine parity")
    ap.add_argument("--max-logit-delta", type=float, default=DEFAULT_CACHE_THRESHOLDS["max_native_logit_delta"])
    ap.add_argument("--max-fast-logit-delta", type=float, default=DEFAULT_CACHE_THRESHOLDS["max_fast_logit_delta"])
    ap.add_argument("--max-masked-top1-rate", type=float, default=DEFAULT_CACHE_THRESHOLDS["max_masked_top1_rate"])
    ap.add_argument("--tie-margin", type=float, default=DEFAULT_CACHE_THRESHOLDS["tie_margin"])
    ap.add_argument("--max-confident-wait-disagreements", type=int,
                    default=DEFAULT_CACHE_THRESHOLDS["max_confident_wait_disagreements"])
    ap.add_argument("--max-eos-disagreements", type=int, default=DEFAULT_CACHE_THRESHOLDS["max_eos_disagreements"])
    ap.add_argument("--max-free-run-block-mismatch-rate", type=float,
                    default=DEFAULT_CACHE_THRESHOLDS["max_free_run_block_mismatch_rate"])
    ap.add_argument("--max-free-run-mismatches", type=int, default=None)
    ap.add_argument("--post-replay", type=int, default=0,
                    help="After training, run model-history chunk replay on first N manifest rows (rank 0)")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--acoustic-ckpt", type=Path, default=ACOUSTIC_CKPT)
    ap.add_argument("--sv-dir", type=Path, default=SV_DIR)
    ap.add_argument("--qwen-dir", type=Path, default=QWEN_DIR)
    ap.add_argument("--projector-file", type=Path, default=INIT_PROJECTOR)
    ap.add_argument("--multitask", type=Path, default=MULTITASK)
    args = ap.parse_args(argv)
    if args.mfa_delay_ms < 0 or (args.mfa_delay_ms and args.experiment != V4):
        ap.error("--mfa-delay-ms must be non-negative and only applies to V4-MFA")
    if args.check_count < 1:
        ap.error("--check-count must be positive")
    if args.check_only and args.resume:
        ap.error("Use --check-snapshot and a new --run-id for a check-only run")
    return args


def _thresholds(args):
    return {
        "max_recompute_logit_delta": float(args.max_logit_delta),
        "max_native_logit_delta": float(args.max_logit_delta),
        "max_fast_logit_delta": float(args.max_fast_logit_delta),
        "tie_margin": float(args.tie_margin),
        "max_masked_top1_rate": float(args.max_masked_top1_rate),
        "max_confident_wait_disagreements": int(args.max_confident_wait_disagreements),
        "max_eos_disagreements": int(args.max_eos_disagreements),
        "max_free_run_block_mismatch_rate": float(args.max_free_run_block_mismatch_rate),
        "max_free_run_block_mismatches": args.max_free_run_mismatches,
    }


def _pre_check(args, work, raw, frontend, encoder, thresholds):
    data = IndexedManifest(args.manifest)
    try:
        report = check_real(data[0], raw, frontend, encoder, thresholds=thresholds, run_free_run=False,
                            mfa_delay_ms=args.mfa_delay_ms)
    finally:
        data.close()
    (work / "checks/pre_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    gate = report["gate"]
    if not gate["passed"]:
        print("PRE_CHECK_FAILED", report["id"], gate["failures"], flush=True)
        return False
    print("PRE_CHECK_OK", report["id"], json.dumps(report["cache"]), flush=True)
    return True


def _run_post_replay(raw, frontend, encoder, data, count: int, run_id: str, out_dir: Path, max_tokens: int):
    from v4_session import replay

    raw.eval()
    events_path = out_dir / "post_replay.jsonl"
    summaries = []
    with events_path.open("w", encoding="utf-8") as f:
        for idx in range(min(count, len(data))):
            row = data[idx]
            wave = read_pcm(row["path"])
            stream = AcousticStream(row["key"], frontend, encoder, raw.device)
            evts = list(replay(raw, stream, wave, row["key"], run_id, pace=False, max_tokens=max_tokens))
            for e in evts:
                f.write(json.dumps(e, ensure_ascii=False, allow_nan=False) + "\n")
            final = evts[-1]
            deltas = evts[:-1]
            nonempty_before_flush = sum(1 for d in deltas if d["text_ids"] and not d["is_flush"])
            summaries.append({
                "key": row["key"],
                "ref": row.get("normalized_text", row.get("target", "")),
                "hyp": final["text"],
                "status": final["status"],
                "stop": final["stop"],
                "raw_eos_hit": final.get("raw_eos_hit"),
                "chunks": len(deltas),
                "nonempty_chunks": sum(1 for d in deltas if d["text_ids"]),
                "nonempty_before_flush": nonempty_before_flush,
                "error": final.get("error"),
            })
    summary_path = out_dir / "post_replay_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"POST_REPLAY saved {len(summaries)} utterances to {events_path}", flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    device, rank, _, world = init_device_and_dist(args.device)
    try:
        work = (args.run_root / args.run_id).resolve()
        if args.run_root.resolve() not in work.parents:
            raise ValueError(f"Invalid run_id {args.run_id!r}")

        identity, sources = compute_identity(
            acoustic_ckpt=args.acoustic_ckpt,
            sv_dir=args.sv_dir,
            qwen_dir=args.qwen_dir,
            projector_file=args.projector_file,
            experiment=args.experiment,
            verify_acoustic_sha256=EXPECTED_ACOUSTIC_SHA256,
        )
        # Seed identically across ranks before LoRA construction so initial weights match.
        seed_all(args.seed, device)
        frontend = StreamingFeatureExtractor(str(args.sv_dir / "am.mvn"), dither=0.0)
        encoder = load_acoustic(
            str(args.sv_dir),
            device,
            checkpoint=args.acoustic_ckpt,
            freeze=True,
            verify_sha256=EXPECTED_ACOUSTIC_SHA256,
        )
        raw = build_model(
            args.qwen_dir,
            args.projector_file,
            args.multitask,
            args.experiment,
            device,
            seed=args.seed,
        )
        argv_full = [sys.executable, __file__, *(sys.argv[1:] if argv is None else argv)]
        if rank == 0 and not args.resume:
            manifest_path = write_run_manifest(
                work, args.run_id, args.experiment, args, identity, sources, raw, world, argv_full,
            )
            print(f"MANIFEST {manifest_path}", flush=True)
            print("INIT_SOURCES", json.dumps(sources, ensure_ascii=False), flush=True)
            print("CONTROL_MAPPING", json.dumps(raw.mapping, ensure_ascii=False), flush=True)
            print("CONTROL_DIAGNOSTICS", json.dumps(raw.control_diagnostics(), ensure_ascii=False), flush=True)
        if world > 1:
            dist.barrier()

        thresholds = _thresholds(args)
        if args.check_only:
            if rank == 0:
                if args.check_snapshot is not None:
                    snap_meta = load_snapshot(args.check_snapshot, raw, identity)
                    print("CHECK_SNAPSHOT_LOADED", args.check_snapshot, snap_meta["progress"], flush=True)
                data = IndexedManifest(args.manifest)
                fast_engine = None
                fast_eager_engine = None
                if args.check_fast or args.check_fast_ge:
                    from npu_fast_qwen import FastQwenEngine
                    raw.merge_lora()
                    fast_engine = FastQwenEngine(
                        raw.llm, raw.tokenizer, max_batch_size=1, max_cache_len=4096,
                        compile_graph=bool(args.check_fast_ge),
                    )
                    if args.check_fast_ge:
                        fast_engine.warmup(warmup_rescore=False)
                        if fast_engine.compiled_step_fn is None:
                            raise RuntimeError("--check-fast-ge requires an active compiled decoder")
                        fast_eager_engine = FastQwenEngine(
                            raw.llm, raw.tokenizer, max_batch_size=1, max_cache_len=4096,
                            compile_graph=False,
                        )
                if not len(data):
                    data.close()
                    raise ValueError("No utterances for cache verification")
                reports = []
                for idx in range(min(args.check_count, len(data))):
                    reports.append(
                        check_real(data[idx], raw, frontend, encoder,
                                   fast_engine=fast_engine, fast_eager_engine=fast_eager_engine,
                                   thresholds=thresholds, run_free_run=True, max_tokens=args.max_tokens,
                                   mfa_delay_ms=args.mfa_delay_ms)
                    )
                data.close()
                out_path = work / "checks/real_check.json"
                out_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
                compact = [
                    {
                        "id": r["id"],
                        "blocks": len(r["plan"]),
                        "sequence_len": r["sequence_len"],
                        "target_counts": r["target_counts"],
                        "packets": r["packets"],
                        "future_audio": r.get("future_audio"),
                        "future_sequence": r.get("future_sequence"),
                        "initial_stop_logits": r.get("initial_stop_logits"),
                        "cache": {
                            k: {kk: vv for kk, vv in v.items() if kk != "disagreement_details"}
                            for k, v in r["cache"].items()
                        },
                        "free_run": r.get("free_run"),
                        "gate": r["gate"],
                    }
                    for r in reports
                ]
                all_failures = [
                    f"{r['id']}: {msg}"
                    for r in reports
                    for msg in r["gate"]["failures"]
                ]
                if args.check_fast_ge and not any(r["cache"]["fast"]["append_token_steps"] for r in reports):
                    all_failures.append("No compiled text decoding steps verified")
                if all_failures:
                    print("REAL_CHECK_FAILED", json.dumps({"failures": all_failures, "reports": compact},
                                                          ensure_ascii=False), flush=True)
                    return 1
                print("REAL_CHECK_OK", json.dumps(compact, ensure_ascii=False), flush=True)
            return 0

        if args.pre_check and args.experiment == V4:
            # No rank may enter train() after a failed numerical check.
            passed = torch.zeros(1, dtype=torch.int32, device=device)
            if rank == 0:
                passed.fill_(int(_pre_check(args, work, raw, frontend, encoder, thresholds)))
                raw.train()
            if world > 1:
                dist.broadcast(passed, src=0)
            if not passed.item():
                return 1

        def _record_verified_resume(_meta):
            attempt_path = write_run_manifest(
                work, args.run_id, args.experiment, args, identity, sources, raw, world, argv_full,
            )
            print(f"RESUME_VERIFIED {attempt_path}", flush=True)

        # Re-seed right before training loop so pre_check never shifts training RNG.
        seed_all(args.seed + rank, device)
        final_snap = train(
            args, raw, frontend, encoder, work, identity, rank, world,
            on_resume_verified=_record_verified_resume if args.resume else None,
        )
        if rank == 0:
            print(f"TRAIN_DONE {final_snap}", flush=True)
            if args.post_replay > 0 and args.experiment == V4:
                data = IndexedManifest(args.manifest)
                _run_post_replay(raw, frontend, encoder, data, args.post_replay, args.run_id,
                                 work / "checks", args.max_tokens)
                data.close()
        return 0
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
