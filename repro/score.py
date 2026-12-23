"""WER subset of tasu-reproduction/bench-tools/score.py (original hash in lock.json)."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def read_rows(path, key_field="key"):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                key = row[key_field]
                if not isinstance(key, str) or not key or any(c.isspace() for c in key):
                    raise ValueError("invalid key")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: malformed manifest row: {exc}") from exc
            if key in rows:
                raise ValueError(f"{path}:{line_number}: duplicate key {key!r}")
            rows[key] = row
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def read_transcripts(path):
    rows = {}
    with path.open(encoding="utf-8", newline="\n") as source:
        for line_number, line in enumerate(source, 1):
            key, separator, text = line.rstrip("\r\n").partition("\t")
            if not separator or not key or any(c.isspace() for c in key):
                raise ValueError(f"{path}:{line_number}: expected key<TAB>text")
            if key in rows:
                raise ValueError(f"{path}:{line_number}: duplicate key {key!r}")
            rows[key] = " ".join(text.splitlines())
    return rows


def coverage(manifest, transcript):
    missing = manifest.keys() - transcript.keys()
    unexpected = transcript.keys() - manifest.keys()
    return {
        "observed": len(transcript),
        "matched": len(manifest) - len(missing),
        "missing": len(missing),
        "unexpected": len(unexpected),
        "missing_examples": sorted(missing)[:10],
        "unexpected_examples": sorted(unexpected)[:10],
        "empty_transcripts": sum(not text.strip() for text in transcript.values()),
    }


def run_command(*command):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, *map(str, command)], env=env,
        check=True, capture_output=True, encoding="utf-8",
    ).stdout


def write_transcripts(path, keys, transcripts):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for key in keys:
            output.write(f"{key}\t{transcripts[key]}\n")


def score_wer(out_dir, upstream, keys, references, predictions, wenet_char):
    for filename in ("clean_marks.py", "utils/wenet_compute_cer.py"):
        path = upstream / filename
        if not path.is_file():
            raise ValueError(f"Expected upstream file at {path}")

    results = {}
    with tempfile.TemporaryDirectory(prefix=".wer-", dir=out_dir) as tmp:
        work = Path(tmp)
        raw_ref, raw_pred = work / "raw_ref", work / "raw_pred"
        clean_ref, clean_pred = work / "clean_ref", work / "clean_pred"
        write_transcripts(raw_ref, keys, references)
        write_transcripts(raw_pred, keys, predictions)
        for source, cleaned in ((raw_ref, clean_ref), (raw_pred, clean_pred)):
            shutil.copyfile(source, cleaned)
            run_command(upstream / "clean_marks.py", cleaned)

        for kind, ref, pred in (
            ("clean", clean_ref, clean_pred), ("raw", raw_ref, raw_pred),
        ):
            try:
                report = run_command(
                    upstream / "utils/wenet_compute_cer.py", f"--char={wenet_char}", "--v=1", ref, pred,
                )
            except subprocess.CalledProcessError as exc:
                if kind != "raw" or "ValueError: no such name" not in (exc.stderr or ""):
                    raise
                (out_dir / "wer_raw.error.txt").write_text(exc.stderr, encoding="utf-8")
                results[kind] = {"error": "WeNet encountered a character without a Unicode name"}
                continue
            (out_dir / f"wer_{kind}.txt").write_text(report, encoding="utf-8")
            match = re.search(
                r"Overall ->\s*([\d.]+)\s*%\s+N=(\d+) C=(\d+) S=(\d+) D=(\d+) I=(\d+)", report,
            )
            if match is None:
                raise ValueError("Could not parse overall word error rate from WeNet")
            count, correct, sub, delete, insert = map(int, match.groups()[1:])
            if count == 0:
                raise ValueError(f"Word error rate undefined for {kind} references without words")
            results[kind] = {
                "wer_percent": (sub + delete + insert) * 100 / count,
                "reference_words": count,
                "correct": correct,
                "substitutions": sub,
                "deletions": delete,
                "insertions": insert,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=("wer",))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--wer-char", type=int, choices=(0, 1), default=1)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_rows(args.manifest)
    refs = {key: row["target"] for key, row in manifest.items()}
    predictions = read_transcripts(args.pred)
    if predictions.keys() != manifest.keys():
        raise ValueError(f"Prediction coverage mismatch: {coverage(manifest, predictions)}")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "coverage": {"references": coverage(manifest, refs), "predictions": coverage(manifest, predictions)},
        "wer": score_wer(args.out_dir, args.upstream, manifest, refs, predictions, args.wer_char),
    }
    with (args.out_dir / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
