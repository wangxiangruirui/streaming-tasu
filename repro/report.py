"""Rebuild the README dev comparisons from score/ files. No audio, test data or model loading."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

from verify import LOCK, ROOT, check, snapshot as check_snapshot
from eval_v4 import SPLITS, errors, paired_wer, read_rows

DEV = ("dev-clean", "dev-other")
ARCHIVE = {
    "raw": "v4-step6-4n-20261216-1757/mfa-{}-paced",
    "d0": "v4-step6-4n-20261216-1757/wait-bias-05-dev/{}",
    "dynamic": "ctx4-20261218-devcheck/eval/dynamic/{}",
    "d60": "mfa-delay-20261218-d60/mfa-{}-paced",
    "d120": "mfa-delay-20261218-d120/mfa-{}-paced",
    "full": "ctx4-20261218-a/eval/full960/{}",
    "mfa10k": "v4-review-eval-10k-20261215/v4-mfa-{}-paced",
    "full10k": "v4-review-eval-10k-20261215/full-{}-paced",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dev_sets(audit):
    # Original ctx4/bin/pipeline.py::prepare uses ONE RNG, including the intervening shuffle.
    rng = random.Random(42)
    ids, screen = {}, {}
    for split in DEV:
        path = audit / (split + ".jsonl")
        check(path, LOCK["manifests"][path.name])
        rows = sorted((r["num_samples"], r["key"]) for r in read_rows(path))
        n = len(rows)
        ids[split] = {key for _, key in rows}
        if len(ids[split]) != n or n != SPLITS[split][0]:
            raise ValueError(f"{path}: invalid dev IDs")
        selected = []
        for j in range(8):
            selected += rng.sample(rows[j*n//8:(j+1)*n//8], 32)
        rng.shuffle(selected)
        screen[split] = {key for _, key in selected}
        payload = "".join(k + "\n" for k in sorted(screen[split])).encode()
        if hashlib.sha256(payload).hexdigest() != LOCK["screen_ids"][split]:
            raise ValueError(f"{split}: original 256-utterance screen not recovered")
    return ids, screen


def totals(rows):
    counts = Counter()
    n = sentences = failures = 0
    for r in rows:
        counts.update(r["counts"])
        n += r["N"]
        sentences += 1
        failures += bool(r["errors"])
    return dict(sentences=sentences, failures=failures, **errors(counts, n))


def read_split(path, arm, split, ids, expected_sha):
    s = read(path / "summary.json")
    n, words = SPLITS[split]
    whole = arm.startswith("full")
    if not (s["subset"] == split and s["full_split"] and not s["diagnostic"]
            and s["utterances"] == s["paced_utterances"] == n and not s["backend_fallbacks"]
            and s["mode"] == ("FULL" if whole else "V4-MFA")
            and (whole or s["token_decode_checked"])
            and s["checkpoint_sha256"] == expected_sha
            and s["aligned_manifest_sha256"] == LOCK["manifests"][split + ".jsonl"]
            and s["wer"] == s["official_wer"] and s["wer"]["reference_words"] == words):
        raise ValueError(f"{path}: incompatible replay or official score")
    rows = list(read_rows(path / "utterances.jsonl"))
    if len(rows) != n or {r["id"] for r in rows} != ids:
        raise ValueError(f"{path}: duplicate or missing utterances")
    if any(not r["paced"] or r["config_sha256"] != s["config_sha256"]
           or r["run_id"] != s["run_id"] for r in rows):
        raise ValueError(f"{path}: mixed replay configurations")
    t = totals(rows)
    if t["failures"] != s["decode_failures"] or any(t[k] != v for k, v in s["wer"].items()):
        raise ValueError(f"{path}: inconsistent utterance counts")
    # Check policy on the actual events. A directory name alone cannot identify a bias.
    finals = Counter()
    for e in read_rows(path / "events.jsonl"):
        if (e["actual_backend"] != "fused-ge" or e["config_sha256"] != s["config_sha256"]
                or e["run_id"] != s["run_id"]
                or e["checkpoint_sha256"] != expected_sha or e["id"] not in ids
                or e.get("policy") != ("dynamic" if arm == "dynamic" else None)
                or e.get("wait_bias", 0) != (0.5 if arm in ("d0", "d60", "d120") else 0)):
            raise ValueError(f"{path}: inconsistent {arm} event for {e['id']}")
        if e["type"] == "final":
            finals[e["id"]] += 1
    if finals != Counter(ids):
        raise ValueError(f"{path}: missing or duplicated final event")
    return rows, s


def word_stats(path, rows, keep):
    aligned, seen = {}, Counter()
    prefix = 0
    for w in read_rows(path / "words.jsonl"):
        op, uid = w["op"], w["id"]
        seen[uid, op] += 1
        if op == "S" and 2 <= len(w["hyp"]) < len(w["ref"]) and w["ref"].startswith(w["hyp"]):
            prefix += 1
        if keep and op == "C" and "visible_ms" in w:
            key = (uid, w["ref_index"])
            if key in aligned:
                raise ValueError(f"{path}: duplicate reference index {key}")
            aligned[key] = (w["ref"], w["end_ms"], w["last_chunk"], w["visible_ms"])
    expected = Counter({(r["id"], op): r["counts"].get(op, 0) for r in rows for op in "CSDI"})
    if seen != expected:
        raise ValueError(f"{path}: word operations differ from utterance counts")
    return prefix, aligned


def paired_words(current, baseline):
    shifts, delays = Counter(), []
    for key in current.keys() & baseline.keys():
        a, b = current[key], baseline[key]
        if a[:2] != b[:2]:
            raise ValueError(f"Different references or endpoints for {key}")
        shifts[a[2] - b[2]] += 1
        delays.append(a[3] - b[3])
    return {"n": len(delays), "chunk_delta": dict(sorted(shifts.items())),
            "mean_visible_delta_ms": math.fsum(delays) / len(delays) if delays else None}


def build(paths, audit, archived=False, snapshot=None):
    ids, screen = dev_sets(audit)
    results, pairs, checkpoints = {}, {}, {}
    for arm, dirs in paths.items():
        model = "d0" if arm in ("raw", "dynamic") else arm
        if archived:
            sha = LOCK["snapshots"][model]["weights.pt"]
        elif snapshot:
            sha = check_snapshot(model, snapshot)
        else:
            sha = read(dirs[DEV[0]] / "summary.json")["checkpoint_sha256"]
            for name, entry in LOCK["snapshots"].items():
                if sha == entry["weights.pt"] and name != model:
                    raise ValueError(f"{arm}: received archived {name} weights")
        if not sha or checkpoints.setdefault(model, sha) != sha:
            raise ValueError(f"{arm}: mismatched checkpoint for {model}")
        report = results[arm] = {"checkpoint_sha256": sha}
        all_rows, remaining = [], []
        prefix = 0
        config = None
        for split, path in dirs.items():
            rows, s = read_split(path, arm, split, ids[split], sha)
            if config is not None and config != (s["run_id"], s["config_sha256"]):
                raise ValueError(f"{arm}: dev splits use different runs or configurations")
            config = s["run_id"], s["config_sha256"]
            n, aligned = word_stats(path, rows, arm in ("d0", "d60"))
            prefix += n
            report[split] = dict(**totals(rows), strict_prefix=n, coverage=s["coverage"],
                                 visible_ms=s["word_ms"]["visible_ms"], queue_ms=s["block_ms"]["queue"],
                                 eof_ms=s["utterance_ms"]["eof_to_final"], wait_chunks=s["model_wait_chunks"])
            all_rows.extend(rows)
            if arm in ("d0", "dynamic"):
                left = [r for r in rows if r["id"] not in screen[split]]
                report[split]["excluding_screen"] = totals(left)
                remaining.extend(left)
            if arm in ("d0", "d60"):
                pairs.setdefault(arm, {}).update({(split, *k): v for k, v in aligned.items()})
        report["pooled"] = dict(**totals(all_rows), strict_prefix=prefix)
        if remaining:
            report["excluding_screen"] = totals(remaining)

    comparisons = {}
    for current, base in (("d60", "d0"), ("d120", "d0"), ("d120", "d60"), ("mfa10k", "full10k")):
        if current not in paths or base not in paths:
            continue
        pair = comparisons[f"{current}_minus_{base}"] = {}
        for split in DEV:
            pair[split] = paired_wer(read_rows(paths[current][split] / "utterances.jsonl"),
                                     paths[base][split] / "utterances.jsonl",
                                     1000 if current == "mfa10k" else 2000, 42)
        if current == "d60":
            pair["common_words"] = paired_words(pairs[current], pairs[base])
    return {"models": results, "paired": comparisons}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", type=Path, default=ROOT / "runs/v4-mfa-audit-20261215-full")
    ap.add_argument("--archive", action="store_true", help="use all original score paths and pinned weights")
    ap.add_argument("--snapshot", type=Path, help="bind a single new evaluation to this snapshot")
    for arm in ARCHIVE:
        ap.add_argument("--" + arm, type=Path, help="root with dev-{clean,other}/score/")
    args = ap.parse_args()
    paths = {arm: {s: root / s / "score" for s in DEV}
             for arm in ARCHIVE if (root := getattr(args, arm))}
    if args.archive:
        if paths or args.snapshot:
            ap.error("--archive cannot be mixed with new results")
        paths = {a: {s: ROOT / "runs" / tmpl.format(s) / "score" for s in DEV}
                 for a, tmpl in ARCHIVE.items()}
    if not paths or (args.snapshot and len(paths) != 1):
        ap.error("select --archive or result directories (--snapshot is for one model)")
    result = build(paths, args.audit, args.archive, args.snapshot)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
