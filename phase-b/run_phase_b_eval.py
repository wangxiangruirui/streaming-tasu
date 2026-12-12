#!/usr/bin/env python3
"""Run 4-NPU sharded Phase B evaluation on dev-clean, dev-other, test-clean, test-other (both raw & CTC-LLM rescored)."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

STREAM_ROOT = Path(__file__).resolve().parents[1]
PHASE_A = STREAM_ROOT / "phase-a"
PHASE_B = STREAM_ROOT / "phase-b"
FULL_TC = STREAM_ROOT / "full-test-clean"
MULTITASK = FULL_TC / "runtime/Multitask"
SCORE_PY = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/bench-tools/score.py")
TEST_OTHER = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/data/test-other-full/multitask.jsonl")


def run_split(ckpt_dir: Path, manifest: Path, official_manifest: Path, out_dir: Path, extra: list[str], num_npus: int = 4):
    out_dir.mkdir(parents=True, exist_ok=True)
    procs, logs = [], []
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
    for s in range(num_npus):
        lf = (out_dir / f"worker_shard{s}.log").open("w", encoding="utf-8")
        logs.append(lf)
        cmd = [
            sys.executable, str(PHASE_B / "eval_phase_b.py"),
            "--ckpt-dir", str(ckpt_dir),
            "--manifest", str(manifest),
            "--out-dir", str(out_dir),
            "--device", f"npu:{s}", "--shard-id", str(s), "--num-shards", str(num_npus),
            *extra,
        ]
        procs.append(subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env))
    rc = 0
    for p in procs:
        if p.wait() != 0:
            rc = 1
    for lf in logs:
        lf.close()
    if rc != 0:
        raise RuntimeError(f"Eval failed for {out_dir}")

    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = [r["key"] for r in rows]
    for pref in ("hyp_pred", "hyp_ctc"):
        merged = {}
        for s in range(num_npus):
            suffix = f".shard{s}" if num_npus > 1 else ""
            for l in (out_dir / f"{pref}{suffix}").read_text(encoding="utf-8").splitlines():
                if "\t" in l:
                    k, v = l.split("\t", 1)
                    merged[k] = v
        with (out_dir / pref).open("w", encoding="utf-8", newline="\n") as out:
            for k in keys:
                out.write(f"{k}\t{merged[k]}\n")
    if "--dump-candidates" in extra:
        cm = {}
        for s in range(num_npus):
            suffix = f".shard{s}" if num_npus > 1 else ""
            for l in (out_dir / f"candidates{suffix}.jsonl").read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    cm[obj["key"]] = obj
        with (out_dir / "candidates.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for k in keys:
                out.write(json.dumps(cm[k], ensure_ascii=False) + "\n")

    od = out_dir / "official-tasu"
    subprocess.run(
        [sys.executable, str(SCORE_PY), "wer", "--manifest", str(official_manifest), "--pred", str(out_dir / "hyp_pred"), "--upstream", str(MULTITASK), "--wer-char", "1", "--out-dir", str(od)],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--num-npus", type=int, default=4)
    args = ap.parse_args()

    extra = ["--batch-size", "8", "--num-beams", "4", "--num-return-sequences", "4", "--length-penalty", "1.0", "--dump-candidates"]
    splits = [
        ("dev-clean", PHASE_A / "data/dev-clean/multitask.jsonl", PHASE_A / "data/dev-clean/multitask.jsonl"),
        ("dev-other", PHASE_A / "data/dev-other/multitask.jsonl", PHASE_A / "data/dev-other/multitask.jsonl"),
        ("test-clean", FULL_TC / "data/multitask.jsonl", FULL_TC / "data/official_manifest.jsonl"),
        ("test-other", TEST_OTHER, TEST_OTHER),
    ]
    for name, man, oman in splits:
        print(f"=== Evaluating Phase B on {name} ===", flush=True)
        run_split(args.ckpt_dir, man, oman, args.eval_root / name, extra, num_npus=args.num_npus)

    # Fit rescore weights strictly on dev-clean + dev-other, then apply to all 4 splits!
    sw_json = args.eval_root / "phase_b_dev_sweep.json"
    subprocess.run(
        [
            sys.executable, str(PHASE_A / "sweep_rescore.py"), "sweep",
            "--splits",
            f"dev-clean:{args.eval_root / 'dev-clean/candidates.jsonl'}:{PHASE_A / 'data/dev-clean/multitask.jsonl'}",
            f"dev-other:{args.eval_root / 'dev-other/candidates.jsonl'}:{PHASE_A / 'data/dev-other/multitask.jsonl'}",
            "--out-json", str(sw_json),
        ],
        check=True,
    )
    for name, _, oman in splits:
        subprocess.run(
            [
                sys.executable, str(PHASE_A / "sweep_rescore.py"), "apply",
                "--candidates", str(args.eval_root / f"{name}/candidates.jsonl"),
                "--manifest", str(oman),
                "--config", str(sw_json),
                "--out-dir", str(args.eval_root / f"{name}/rescored"),
            ],
            check=True,
        )

    # Summary
    summary = {}
    for name, _, _ in splits:
        raw_s = json.loads((args.eval_root / f"{name}/official-tasu/summary.json").read_text())["wer"]["clean"]
        res_s = json.loads((args.eval_root / f"{name}/rescored/official-rescored/summary.json").read_text())["wer"]["clean"]
        summary[name] = {"phase_b_raw": raw_s, "phase_b_rescored": res_s}
    (args.eval_root / "phase_b_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("=== PHASE B FULL EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
