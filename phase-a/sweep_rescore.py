#!/usr/bin/env python3
"""Fast CPU grid sweep & application for exact streaming CTC-LLM N-best joint rescoring."""

import argparse
import json
import math
import re
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

STREAM_ROOT = Path(__file__).resolve().parents[1]
MULTITASK = STREAM_ROOT / "full-test-clean/runtime/Multitask"
SCORE_PY = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/bench-tools/score.py")
VALID_CHAR = runpy.run_path(str(MULTITASK / "clean_marks.py"))["is_valid_char"]


def clean_words(text: str) -> list[str]:
    cleaned = "".join(ch for ch in text if VALID_CHAR(ch)).upper()
    return cleaned.split()


def levenshtein_sdi(ref: list[str], hyp: list[str]):
    """Exact word-level (S, D, I) matching WeNet English word WER."""
    n, m = len(ref), len(hyp)
    # dp[j] = (err, S, D, I)
    dp = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = (i, 0, i, 0)
        r_w = ref[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            if r_w == hyp[j - 1]:
                best = prev
            else:
                # sub, del, ins
                sub = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])
                dele = (cur[0] + 1, cur[1], cur[2] + 1, cur[3])
                ins = (dp[j - 1][0] + 1, dp[j - 1][1], dp[j - 1][2], dp[j - 1][3] + 1)
                best = min(sub, dele, ins)
            prev = cur
            dp[j] = best
    return dp[m]  # (err, S, D, I)


def score_candidate(c: dict, frames: int, cfg: dict) -> float:
    ctc_lp = c["ctc_logp"]
    llm_lp = c["llm_logp"]
    if not math.isfinite(ctc_lp):
        return -1e18
    mode = cfg["mode"]
    lam = cfg["lambda"]
    gamma = cfg.get("gamma", 0.0)
    words = c.get("words", len(c["text"].split()))
    if mode == "sum":
        return (1.0 - lam) * ctc_lp + lam * llm_lp + gamma * words
    elif mode == "norm":
        c_norm = ctc_lp / max(1, frames)
        l_norm = llm_lp / max(1, c["llm_len"])
        return (1.0 - lam) * c_norm + lam * l_norm + gamma * (words / max(1, frames))
    else:
        raise ValueError(mode)


def pick_candidate(rec: dict, cfg: dict) -> dict:
    cands = rec["candidates"]
    if len(cands) == 1:
        return cands[0]

    margin_gate = cfg.get("margin_gate", None)
    if margin_gate is not None:
        # Keep qwen_beam_0 unless its ctc_logp trails best ctc_logp by > margin_gate
        q0 = cands[0]
        best_ctc = max(c["ctc_logp"] for c in cands)
        if math.isfinite(q0["ctc_logp"]) and (best_ctc - q0["ctc_logp"]) <= margin_gate:
            return q0

    best = max(cands, key=lambda c: score_candidate(c, rec["frames"], cfg))
    return best


def has_repetition_fast(text: str) -> bool:
    # Fast linear check: any substring of len 2..40 repeated >=4x consecutively
    n = len(text)
    if n < 8:
        return False
    for p in range(2, min(41, n // 4 + 1)):
        run = 0
        for i in range(p, n):
            if text[i] == text[i - p]:
                run += 1
                if run >= 3 * p:
                    return True
            else:
                run = 0
    return False

def detect_rep_and_tail(rec: dict, text: str):
    has_rep = has_repetition_fast(text)
    ctc_w = rec.get("ctc_w_len")
    if ctc_w is None:
        ctc_w = len(clean_words(rec["ctc_greedy"]))
    hyp_w = len(clean_words(text))
    tail_excess = max(0, hyp_w - ctc_w - 3)
    return has_rep, tail_excess


def load_split(cands_path: Path, manifest_path: Path):
    ref_map = {}
    keys = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ref_map[r["key"]] = clean_words(r["target"])
        keys.append(r["key"])
    recs = []
    rec_map = {}
    for line in cands_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rec["ref_words"] = ref_map[rec["key"]]
        # Precompute per-candidate (err, S, D, I) once!
        rec["ctc_w_len"] = len(clean_words(rec["ctc_greedy"]))
        for c in rec["candidates"]:
            cw = clean_words(c["text"])
            c["sdi"] = levenshtein_sdi(rec["ref_words"], cw)
            c["has_rep"] = has_repetition_fast(c["text"])
            c["tail_excess"] = max(0, len(cw) - rec["ctc_w_len"] - 3)
        rec_map[rec["key"]] = rec
    for k in keys:
        recs.append(rec_map[k])
    return recs


def eval_cfg_on_recs(recs: list[dict], cfg: dict):
    N = S = D = I = 0
    src_counts = Counter()
    rep_cnt = 0
    tail_excess_sum = 0
    for rec in recs:
        chosen = pick_candidate(rec, cfg)
        err, s, d, ins = chosen["sdi"]
        N += len(rec["ref_words"])
        S += s
        D += d
        I += ins
        src_counts[chosen["source"]] += 1
        hr, te = chosen["has_rep"], chosen["tail_excess"]
        if hr:
            rep_cnt += 1
        tail_excess_sum += te
    tot = S + D + I
    return {
        "wer_percent": tot * 100.0 / N,
        "errors": tot,
        "N": N,
        "S": S,
        "D": D,
        "I": I,
        "rep_utts": rep_cnt,
        "tail_excess_words": tail_excess_sum,
        "sources": dict(src_counts),
    }


def apply_and_score(cands_path: Path, manifest_path: Path, cfg: dict, out_dir: Path, official_score: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = load_split(cands_path, manifest_path)
    pred_path = out_dir / "hyp_rescored"
    src_counts = Counter()
    rep_cnt = 0
    tail_excess = 0
    with pred_path.open("w", encoding="utf-8", newline="\n") as fp:
        for rec in recs:
            chosen = pick_candidate(rec, cfg)
            fp.write(f"{rec['key']}\t{chosen['text']}\n")
            src_counts[chosen["source"]] += 1
            hr, te = detect_rep_and_tail(rec, chosen["text"])
            if hr:
                rep_cnt += 1
            tail_excess += te

    fast_metrics = eval_cfg_on_recs(recs, cfg)
    res = {"config": cfg, "fast_metrics": fast_metrics}

    if official_score:
        score_dir = out_dir / "official-rescored"
        subprocess.run(
            [
                sys.executable, str(SCORE_PY), "wer",
                "--manifest", str(manifest_path),
                "--pred", str(pred_path),
                "--upstream", str(MULTITASK),
                "--wer-char", "1",
                "--out-dir", str(score_dir),
            ],
            check=True,
        )
        res["official_summary"] = json.loads((score_dir / "summary.json").read_text(encoding="utf-8"))

    (out_dir / "rescore_report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sw = sub.add_parser("sweep")
    p_sw.add_argument("--splits", nargs="+", required=True, help="Pairs of name:candidates.jsonl:manifest.jsonl")
    p_sw.add_argument("--out-json", type=Path, required=True)

    p_ap = sub.add_parser("apply")
    p_ap.add_argument("--candidates", type=Path, required=True)
    p_ap.add_argument("--manifest", type=Path, required=True)
    p_ap.add_argument("--config", type=Path, required=True)
    p_ap.add_argument("--out-dir", type=Path, required=True)
    p_ap.add_argument("--no-official-score", action="store_true")

    args = ap.parse_args()
    if args.cmd == "sweep":
        splits = {}
        for spec in args.splits:
            name, cp, mp = spec.split(":")
            splits[name] = load_split(Path(cp), Path(mp))
            # Also compute candidate-pool oracle!
            o_err = sum(min(c["sdi"][0] for c in r["candidates"]) for r in splits[name])
            o_N = sum(len(r["ref_words"]) for r in splits[name])
            q0_m = eval_cfg_on_recs(splits[name], {"mode": "sum", "lambda": 1.0, "margin_gate": 1e9})
            ctc_only = eval_cfg_on_recs(splits[name], {"mode": "sum", "lambda": 0.0})
            print(f"[{name}] N={o_N} | pool_oracle={o_err*100/o_N:.4f}% | qwen_top1={q0_m['wer_percent']:.4f}% | ctc_only_pick={ctc_only['wer_percent']:.4f}%", flush=True)

        grid = []
        # Family 1: sum log-prob + word bonus
        for lam in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            for gamma in [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
                grid.append({"mode": "sum", "lambda": lam, "gamma": gamma, "margin_gate": None})
        # Family 2: length-normalized
        for lam in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            grid.append({"mode": "norm", "lambda": lam, "gamma": 0.0, "margin_gate": None})
        # Family 3: margin-gated safe fallback (keep Qwen top1 unless CTC margin > gate)
        for gate in [3.0, 5.0, 8.0, 12.0, 20.0]:
            for lam in [0.15, 0.25, 0.35, 0.5]:
                grid.append({"mode": "sum", "lambda": lam, "gamma": 0.0, "margin_gate": gate})

        best_row = None
        top_rows = []
        for cfg in grid:
            per_split = {}
            tot_err = 0
            tot_N = 0
            tot_rep = 0
            for name, recs in splits.items():
                m = eval_cfg_on_recs(recs, cfg)
                per_split[name] = m
                tot_err += m["errors"]
                tot_N += m["N"]
                tot_rep += m["rep_utts"]
            comb_wer = tot_err * 100.0 / tot_N
            row = {
                "combined_wer_percent": comb_wer,
                "combined_errors": tot_err,
                "combined_N": tot_N,
                "combined_rep_utts": tot_rep,
                "config": cfg,
                "splits": per_split,
            }
            top_rows.append(row)

        top_rows.sort(key=lambda r: (r["combined_rep_utts"] > 0, r["combined_errors"]))
        best_row = top_rows[0]
        summary = {"best": best_row, "top15": top_rows[:15]}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nBEST CONFIG: {best_row['config']} -> combined WER={best_row['combined_wer_percent']:.4f}% (rep={best_row['combined_rep_utts']})", flush=True)
        for name, m in best_row["splits"].items():
            print(f"  {name}: WER={m['wer_percent']:.4f}% (S={m['S']}, D={m['D']}, I={m['I']}, rep={m['rep_utts']}, tail_ex={m['tail_excess_words']})", flush=True)

    elif args.cmd == "apply":
        cfg_data = json.loads(args.config.read_text(encoding="utf-8"))
        cfg = cfg_data["best"]["config"] if "best" in cfg_data else cfg_data
        res = apply_and_score(args.candidates, args.manifest, cfg, args.out_dir, official_score=not args.no_official_score)
        m = res["fast_metrics"]
        print(f"Applied config {cfg}: fast WER={m['wer_percent']:.4f}% (S={m['S']}, D={m['D']}, I={m['I']}, rep={m['rep_utts']})", flush=True)


if __name__ == "__main__":
    main()
