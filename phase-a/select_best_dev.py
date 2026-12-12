#!/usr/bin/env python3
"""Sweep CTC-LLM rescoring across all dev decoding variants and select the single best (decoding, rescore) pair."""
import json
import subprocess
import sys
from pathlib import Path

PHASE_A = Path(__file__).resolve().parent
DEV_CLEAN_MAN = PHASE_A / "data/dev-clean/multitask.jsonl"
DEV_OTHER_MAN = PHASE_A / "data/dev-other/multitask.jsonl"

VARIANTS = {
    "base": {
        "flags": ["--num-beams", "4", "--num-return-sequences", "4", "--length-penalty", "1.0", "--max-new-tokens", "200", "--psd-blank-threshold", "0.90"],
    },
    "hyg-lp05": {
        "flags": ["--num-beams", "4", "--num-return-sequences", "4", "--length-penalty", "0.5", "--max-new-tokens", "200", "--budget-alpha", "1.4", "--budget-beta", "12", "--loop-guard", "--pure-blank-gate", "--psd-blank-threshold", "0.90"],
    },
    "hyg-lp00": {
        "flags": ["--num-beams", "4", "--num-return-sequences", "4", "--length-penalty", "0.0", "--max-new-tokens", "200", "--budget-alpha", "1.4", "--budget-beta", "12", "--loop-guard", "--pure-blank-gate", "--psd-blank-threshold", "0.90"],
    },
    "hyg-greedy": {
        "flags": ["--num-beams", "1", "--num-return-sequences", "1", "--length-penalty", "1.0", "--max-new-tokens", "200", "--budget-alpha", "1.4", "--budget-beta", "12", "--loop-guard", "--pure-blank-gate", "--psd-blank-threshold", "0.90"],
    },
}

def main():
    runs = PHASE_A / "runs"
    candidates_table = []
    for vname, vinfo in VARIANTS.items():
        dc = runs / f"dev-clean-{vname}/candidates.jsonl"
        do = runs / f"dev-other-{vname}/candidates.jsonl"
        if not (dc.is_file() and do.is_file()):
            continue
        out_json = PHASE_A / f"sweep_{vname}.json"
        subprocess.run(
            [
                sys.executable, str(PHASE_A / "sweep_rescore.py"), "sweep",
                "--splits",
                f"dev-clean:{dc}:{DEV_CLEAN_MAN}",
                f"dev-other:{do}:{DEV_OTHER_MAN}",
                "--out-json", str(out_json),
            ],
            check=True,
        )
        sw = json.loads(out_json.read_text(encoding="utf-8"))
        best = sw["best"]
        candidates_table.append({
            "variant": vname,
            "flags": vinfo["flags"],
            "combined_wer_percent": best["combined_wer_percent"],
            "combined_errors": best["combined_errors"],
            "combined_rep_utts": best["combined_rep_utts"],
            "rescore_config": best["config"],
            "splits": best["splits"],
        })
        for sp_name, cp, mp in (("dev-clean", dc, DEV_CLEAN_MAN), ("dev-other", do, DEV_OTHER_MAN)):
            subprocess.run(
                [
                    sys.executable, str(PHASE_A / "sweep_rescore.py"), "apply",
                    "--candidates", str(cp),
                    "--manifest", str(mp),
                    "--config", str(out_json),
                    "--out-dir", str(runs / f"{sp_name}-{vname}/rescored"),
                ],
                check=True,
            )

    for psd_name in ("psd080", "psd070"):
        dc = runs / f"dev-clean-{psd_name}/candidates.jsonl"
        if dc.is_file():
            out_json = PHASE_A / f"sweep_{psd_name}.json"
            subprocess.run(
                [
                    sys.executable, str(PHASE_A / "sweep_rescore.py"), "sweep",
                    "--splits", f"dev-clean:{dc}:{DEV_CLEAN_MAN}",
                    "--out-json", str(out_json),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable, str(PHASE_A / "sweep_rescore.py"), "apply",
                    "--candidates", str(dc),
                    "--manifest", str(DEV_CLEAN_MAN),
                    "--config", str(out_json),
                    "--out-dir", str(runs / f"dev-clean-{psd_name}/rescored"),
                ],
                check=True,
            )

    candidates_table.sort(key=lambda x: (x["combined_rep_utts"] > 0, x["combined_errors"]))
    winner = candidates_table[0]
    selection = {
        "winner_variant": winner["variant"],
        "winner_flags": winner["flags"],
        "winner_rescore_config": winner["rescore_config"],
        "winner_dev_combined_wer": winner["combined_wer_percent"],
        "winner_dev_splits": winner["splits"],
        "all_variants": candidates_table,
    }
    (PHASE_A / "best_selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    (PHASE_A / "best_rescore_config.json").write_text(json.dumps(winner["rescore_config"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== LOCKED WINNER: {winner['variant']} | dev combined WER={winner['combined_wer_percent']:.4f}% ===", flush=True)
    print("Flags:", " ".join(winner["flags"]), flush=True)
    print("Rescore config:", winner["rescore_config"], flush=True)

if __name__ == "__main__":
    main()
