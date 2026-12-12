#!/usr/bin/env python3
"""Aggregate Phase A dev ablations and locked test-clean/test-other results into SUMMARY.md and results.json."""
import json
import re
from pathlib import Path

PHASE_A = Path(__file__).resolve().parent
FULL_TC = PHASE_A.parent / "full-test-clean"
PROBE_KEYS = [
    "1221-135767-0014",
    "7176-92135-0024",
    "7176-92135-0022",
    "2300-131720-0031",
    "6829-68769-0029",
]

def load_summary(path: Path):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("wer", {}).get("clean")

def load_tsv(path: Path):
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            out[k] = v
    return out

def has_rep(text: str) -> bool:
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

def count_loops(tsv: dict):
    return sum(1 for v in tsv.values() if has_rep(v))

def main():
    runs = PHASE_A / "runs"
    results = {"dev_ablations": {}, "locked_selection": None, "test_results": {}, "probe5_comparison": {}}

    best_sel_path = PHASE_A / "best_selection.json"
    if best_sel_path.is_file():
        results["locked_selection"] = json.loads(best_sel_path.read_text(encoding="utf-8"))

    for run_dir in sorted(runs.glob("dev-*")):
        name = run_dir.name
        entry = {
            "tasu_raw": load_summary(run_dir / "official-tasu/summary.json"),
            "ctc": load_summary(run_dir / "official-ctc/summary.json"),
            "rescored": load_summary(run_dir / "rescored/official-rescored/summary.json"),
            "stats": json.loads((run_dir / "stats.json").read_text()) if (run_dir / "stats.json").is_file() else None,
            "raw_rep_utts": count_loops(load_tsv(run_dir / "hyp_pred")),
            "rescored_rep_utts": count_loops(load_tsv(run_dir / "rescored/hyp_rescored")),
        }
        results["dev_ablations"][name] = entry

    for split in ("test-clean", "test-other"):
        sdict = {}
        for variant in ("base", "locked"):
            d = runs / f"{split}-{variant}"
            if d.exists():
                sdict[variant] = {
                    "ctc": load_summary(d / "official-ctc/summary.json"),
                    "tasu_raw": load_summary(d / "official-tasu/summary.json"),
                    "rescored": load_summary(d / "rescored/official-rescored/summary.json"),
                    "stats": json.loads((d / "stats.json").read_text()) if (d / "stats.json").is_file() else None,
                    "rescore_report": json.loads((d / "rescored/rescore_report.json").read_text())
                    if (d / "rescored/rescore_report.json").is_file()
                    else None,
                    "raw_rep_utts": count_loops(load_tsv(d / "hyp_pred")),
                    "rescored_rep_utts": count_loops(load_tsv(d / "rescored/hyp_rescored")),
                }
        results["test_results"][split] = sdict

    gt_map = {
        json.loads(l)["key"]: json.loads(l)["target"]
        for l in (FULL_TC / "data/official_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    base_pred = load_tsv(runs / "test-clean-base/hyp_pred")
    base_ctc = load_tsv(runs / "test-clean-base/hyp_ctc")
    off_pred = load_tsv(FULL_TC / "offline-archived/hyp_pred")
    locked_hyg = load_tsv(runs / "test-clean-locked/hyp_pred")
    locked_res = load_tsv(runs / "test-clean-locked/rescored/hyp_rescored")

    for k in PROBE_KEYS:
        results["probe5_comparison"][k] = {
            "gt": gt_map.get(k, ""),
            "offline_tasu": off_pred.get(k, ""),
            "stream_ctc": base_ctc.get(k, ""),
            "stream_tasu_baseline": base_pred.get(k, ""),
            "phase_a_hygiene": locked_hyg.get(k, ""),
            "phase_a_rescored": locked_res.get(k, ""),
        }

    (PHASE_A / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# SenseVoice v3.1 non-distilled Phase A", ""]
    if results["locked_selection"]:
        lines.append("## Locked Configuration (Selected Strictly on dev-clean + dev-other)")
        lines.append("```json")
        lines.append(json.dumps(results["locked_selection"], indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")

    def fmt_m(m):
        if not m:
            return "—"
        return f"{m['wer_percent']:.4f}% ({m['substitutions']}/{m['deletions']}/{m['insertions']})"

    lines.append("## Dev Ablations")
    lines.append("| Run | Direct CTC WER (S/D/I) | TASU Raw WER (S/D/I) | Rescored WER (S/D/I) | Raw Loops | Rescored Loops |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, e in results["dev_ablations"].items():
        lines.append(
            f"| `{name}` | {fmt_m(e['ctc'])} | {fmt_m(e['tasu_raw'])} | {fmt_m(e['rescored'])} | {e['raw_rep_utts']} | {e['rescored_rep_utts']} |"
        )
    lines.append("")

    lines.append("## Test Results (Official Scorer `--wer-char 1`)")
    lines.append("| Split & Variant | Direct CTC WER (S/D/I) | TASU Raw WER (S/D/I) | Phase A Rescored WER (S/D/I) | Raw Loops | Rescored Loops |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split, sdict in results["test_results"].items():
        for var, e in sdict.items():
            lines.append(
                f"| `{split}-{var}` | {fmt_m(e['ctc'])} | {fmt_m(e['tasu_raw'])} | {fmt_m(e['rescored'])} | {e['raw_rep_utts']} | {e['rescored_rep_utts']} |"
            )
    lines.append("")

    lines.append("## 5 Probe Utterances on Full `test-clean`")
    for k, d in results["probe5_comparison"].items():
        lines.append(f"### `{k}`")
        for label in ("gt", "offline_tasu", "stream_ctc", "stream_tasu_baseline", "phase_a_hygiene", "phase_a_rescored"):
            lines.append(f"- **{label}**: {d[label]}")
        lines.append("")

    (PHASE_A / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote SUMMARY.md and results.json")

if __name__ == "__main__":
    main()
