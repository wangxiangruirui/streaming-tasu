#!/usr/bin/env python3
"""Spawn N parallel Ascend NPU shard workers for eval_streaming.py, merge outputs, and run official score.py."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

STREAM_ROOT = Path(__file__).resolve().parents[1]
PHASE_A = STREAM_ROOT / "phase-a"
MULTITASK = STREAM_ROOT / "full-test-clean/runtime/Multitask"
SCORE_PY = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/bench-tools/score.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--official-manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-npus", type=int, default=4)
    ap.add_argument("--skip-score", action="store_true")
    args, extra = ap.parse_known_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    official_manifest = args.official_manifest or args.manifest

    procs = []
    log_files = []
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
    for s in range(args.num_npus):
        log_path = args.out_dir / f"worker_shard{s}.log"
        lf = log_path.open("w", encoding="utf-8")
        log_files.append(lf)
        cmd = [
            sys.executable,
            str(PHASE_A / "eval_streaming.py"),
            "--manifest", str(args.manifest),
            "--out-dir", str(args.out_dir),
            "--device", f"npu:{s}",
            "--shard-id", str(s),
            "--num-shards", str(args.num_npus),
            *extra,
        ]
        procs.append(subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env))

    rc = 0
    try:
        for s, p in enumerate(procs):
            ret = p.wait()
            if ret != 0:
                print(f"[ERROR] shard {s} exited with code {ret}", file=sys.stderr, flush=True)
                rc = ret
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for lf in log_files:
            lf.close()

    if rc != 0:
        sys.exit(rc)

    # Merge shard outputs in exact manifest key order
    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Respect --limit if passed in extra
    if "--limit" in extra:
        lim = int(extra[extra.index("--limit") + 1])
        if lim > 0:
            rows = rows[:lim]
    expected_keys = [r["key"] for r in rows]

    def merge_tsv(prefix: str):
        merged = {}
        for s in range(args.num_npus):
            suf = f".shard{s}" if args.num_npus > 1 else ""
            p = args.out_dir / f"{prefix}{suf}"
            for line in p.read_text(encoding="utf-8").splitlines():
                if "\t" not in line:
                    continue
                k, v = line.split("\t", 1)
                merged[k] = v
        assert len(merged) == len(expected_keys), f"{prefix}: got {len(merged)} vs expected {len(expected_keys)}"
        with (args.out_dir / prefix).open("w", encoding="utf-8", newline="\n") as out:
            for k in expected_keys:
                out.write(f"{k}\t{merged[k]}\n")

    merge_tsv("hyp_pred")
    merge_tsv("hyp_ctc")

    if "--dump-candidates" in extra:
        cmerged = {}
        for s in range(args.num_npus):
            suf = f".shard{s}" if args.num_npus > 1 else ""
            p = args.out_dir / f"candidates{suf}.jsonl"
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                cmerged[obj["key"]] = obj
        assert len(cmerged) == len(expected_keys)
        with (args.out_dir / "candidates.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for k in expected_keys:
                out.write(json.dumps(cmerged[k], ensure_ascii=False) + "\n")

    # Aggregate stats
    agg = {"utterances": 0, "pure_blank_gated": 0, "budget_hits": 0, "loop_hits": 0, "shards": []}
    for s in range(args.num_npus):
        suf = f".shard{s}" if args.num_npus > 1 else ""
        st = json.loads((args.out_dir / f"stats{suf}.json").read_text(encoding="utf-8"))
        agg["shards"].append(st)
        for k in ("utterances", "pure_blank_gated", "budget_hits", "loop_hits"):
            agg[k] += st[k]
    agg["wall_sec"] = round(time.time() - t0, 2)
    (args.out_dir / "stats.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"[run_sharded] Merged {agg['utterances']} utts in {agg['wall_sec']}s (budget_hits={agg['budget_hits']}, loop_hits={agg['loop_hits']}, blank_gated={agg['pure_blank_gated']})", flush=True)

    if not args.skip_score and "--limit" not in extra:
        for name, pred_file in (("official-tasu", "hyp_pred"), ("official-ctc", "hyp_ctc")):
            od = args.out_dir / name
            subprocess.run(
                [
                    sys.executable, str(SCORE_PY), "wer",
                    "--manifest", str(official_manifest),
                    "--pred", str(args.out_dir / pred_file),
                    "--upstream", str(MULTITASK),
                    "--wer-char", "1",
                    "--out-dir", str(od),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
