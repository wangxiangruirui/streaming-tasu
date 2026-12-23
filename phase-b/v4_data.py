"""LibriSpeech MFA supervision for interleave-v1.

Use --pilot to join the four reviewed examples to *actual* Ascend audio,
or --mfa-dir to audit all seven pinned files. No labels enter online decoding.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT.parent.parent / "tasu-reproduction"
QWEN = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/Qwen2.5-1.5B-Instruct")
PILOT = Path(__file__).with_name("v4_pilot.json")
RATE, CHUNK, STRIDE, RIGHT = 16000, 11, 960, 1
# Observed Kaldi .ark trailing-trim sample differences (<= 1 ms, verified bit-exact at shift=0).
PROVEN_TRIM_DIFFS = frozenset((1, 15, 16))
# librispeech-word-timestamps-v1/json, FULL_RUN_REPORT.md
EXPECTED = {
    "train-clean-100": (28539, 990101, "53d99d6af899742daeaaa3ff9b2cb8749d8e07e38d525ed4a1852f6c2ae8bb40"),
    "train-clean-360": (104014, 3595494, "66e90db291fc6040f41c040169894727354a472b71aeb37c01fbb5cd1cf2c374"),
    "train-other-500": (148688, 4817960, "cc4b5d223d9d67c5377dade7a7d8b367a16f54294f05aa9f14880686f9cfa2d5"),
    "dev-clean": (2703, 54402, "8fcd594bb09cdc6724d841f372cd531866540274beab38f4f1bd6cf79deefcf2"),
    "dev-other": (2864, 50948, "6914a22be97efb1e3ad56d087bff1689d4933b255a66fec590637244df41a423"),
    "test-clean": (2620, 52576, "fd1aaed5e0e7d67ba587f0c117fe23e8e59f3ff023f694d3677bee050b357393"),
    "test-other": (2939, 52343, "c9cb50c57223a2120f053d9155bc504ac203ea183213aa0c2dd6452e538be32e"),
}
TRAIN_SPLITS = frozenset(s for s in EXPECTED if s.startswith("train-"))


class IndexedManifest:
    """Random training access with one independent file handle per data worker."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.keys, self.offsets = [], []
        self._stream = self._pid = None
        seen = set()
        with self.path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["key"]
                if row["subset"] not in TRAIN_SPLITS or row.get("timing_valid") is not True:
                    raise ValueError(f"{key}: expected an audited training subset with reliable timing")
                if key in seen or key != canonical_id(key):
                    raise ValueError(f"{key}: duplicate or non-canonical training key")
                seen.add(key)
                self.keys.append(key)
                self.offsets.append(offset)
        if not self.keys:
            raise ValueError(f"empty training manifest {path}")

    def __len__(self):
        return len(self.keys)

    def __getstate__(self):
        return dict(vars(self), _stream=None, _pid=None)

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        offset = self.offsets[i]
        if self._stream is None or self._pid != os.getpid():
            self.close()
            self._stream, self._pid = self.path.open("rb"), os.getpid()
        self._stream.seek(offset)
        row = json.loads(self._stream.readline())
        if (row["key"] != self.keys[i] or row["subset"] not in TRAIN_SPLITS
                or row.get("timing_valid") is not True):
            raise ValueError(f"training manifest changed at index {i}")
        return row


@dataclass(frozen=True)
class BlockPlan:
    chunk: int
    frame_start: int
    frame_count: int
    core_end_sample: int
    ready_sample: int
    word_span: tuple[int, int]
    delta_ids: list[int]


@dataclass(frozen=True)
class UtterancePlan:
    id: str
    subset: str
    audio_ref: str
    sample_rate: int
    num_samples: int
    normalized_text: str
    words: list[dict]
    block_plans: list[BlockPlan]
    cross_word_tokens: list[int]


def normalize(text: str) -> str:
    """English Phase B punctuation, canonical apostrophes and word separators."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.sub(r"[^a-z.,!?']+", " ", text).split())


def canonical_id(key: str) -> str:
    """Accept archive keys without treating a suffix or row number as identity."""
    matches = re.findall(r"(?<![0-9])(\d+-\d+-\d{4})(?![0-9])", key)
    if len(matches) != 1:
        raise ValueError(f"ambiguous LibriSpeech key {key!r}")
    return matches[0]


def planned_lengths(samples: int) -> list[int]:
    """For manifest audit only. Training passes actual committed lengths."""
    mel = max(0, 1 + (samples - 400) // 160)
    frames = (mel + 5) // 6
    return [min(CHUNK, frames - i) for i in range(0, frames, CHUNK)]


def boundaries(commit_lengths, num_samples):
    lengths = list(commit_lengths)
    if (not lengths or any(type(c) is not int or c != CHUNK for c in lengths[:-1])
            or type(lengths[-1]) is not int or not 1 <= lengths[-1] <= CHUNK):
        raise ValueError("empty or invalid acoustic commit plan")
    ends = [k * CHUNK * STRIDE for k in range(1, len(lengths))] + [num_samples]
    if any(a >= b for a, b in zip([0] + ends, ends)):
        raise ValueError("non-increasing block boundaries")
    return ends


def assign_words(commit_lengths, num_samples, words):
    """The core ending at E owns a word with end_sample == E, never its lookahead."""
    ends = boundaries(commit_lengths, num_samples)
    groups = [[] for _ in ends]
    prev = 0
    for w in words:
        end = w["end_sample"]
        start = w.get("start_sample", prev)
        if not (type(end) is int and type(start) is int and prev <= start < end <= num_samples):
            raise ValueError(f"invalid or overlapping word interval {start}..{end}")
        groups[bisect_left(ends, end)].append(w)
        prev = end
    return groups


def _map_words(words, text):
    # Use the entire non-space character stream as an unambiguous correspondence.
    # Each source word retains its original index even when a hyphen expands it.
    positions = [i for i, c in enumerate(text) if c != " "]
    chars = text.replace(" ", "")
    p, mapped = 0, []
    for i, w in enumerate(words):
        key = normalize(w["word"]).replace(" ", "")
        stripped = False
        if not key or not chars.startswith(key, p):
            key_no_apo = key.replace("'", "")
            if key_no_apo and key_no_apo != key and chars.startswith(key_no_apo, p):
                key = key_no_apo
                stripped = True
            else:
                raise ValueError(f"transcript diverges at MFA word {i}")
        item = dict(w, index=i, text_start=positions[p], text_end=positions[p + len(key) - 1] + 1)
        if stripped:
            item["apostrophe_stripped"] = True
        for name in ("start", "end"):
            ms = w[f"{name}_ms"]
            if type(ms) is not int or w.get(f"{name}_sample", ms * 16) != ms * 16:
                raise ValueError("expected integral milliseconds on the original timeline")
            item[f"{name}_sample"] = ms * 16
        p += len(key)
        mapped.append(item)
    if p != len(chars):
        raise ValueError("unmapped transcript suffix")
    return mapped


def _tokens(text, words, tokenizer):
    """Encode once, moving entire connected words to the latest owner if necessary."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
        raise ValueError("whole transcript tokenizer round trip failed")
    if set(ids).intersection(getattr(tokenizer, "all_special_ids", ())):
        raise ValueError("control token in target")
    # [end_i, start_{i+1}) spaces belong to i+1. A standalone space token
    # therefore follows the word it introduces across a WAIT boundary.
    ends = [w["text_end"] for w in words]
    linked = [i > 0 and w["text_start"] == ends[i - 1] for i, w in enumerate(words)]
    owners, spanning, pos = [], [], 0
    for i, (a, b) in enumerate(offsets):
        if a != pos or not a < b <= len(text):
            raise ValueError("non-contiguous tokenizer offsets")
        left, right = bisect_left(ends, a + 1), bisect_left(ends, b)
        if left != right:
            spanning.append(i)
            for j in range(left + 1, right + 1):
                linked[j] = True
        owners.append(right)
        pos = b
    if pos != len(text) or len(owners) != len(ids):
        raise ValueError("incomplete tokenizer offsets")
    for i in range(len(words) - 1, 0, -1):
        if linked[i]:
            words[i - 1]["emit_chunk"] = words[i]["emit_chunk"]
    return ids, owners, spanning


def make_plan(row, tokenizer, commit_lengths, num_samples, *, mfa_delay_ms: int = 0) -> UtterancePlan:
    if type(mfa_delay_ms) is not int or mfa_delay_ms < 0:
        raise ValueError("mfa_delay_ms must be a non-negative integer")
    delay_samples = mfa_delay_ms * (RATE // 1000)
    if row.get("timing_valid") is False or row["num_samples"] != num_samples:
        raise ValueError(f"untrusted audio length: MFA={row['num_samples']}, decoded={num_samples}")
    if row.get("sample_rate", RATE) != RATE or row.get("channels", 1) != 1:
        raise ValueError("expected mono 16 kHz speech")
    text = normalize(row["target"])
    if row["target"].strip() and not text:
        raise ValueError("target removed during normalization")
    lengths = list(commit_lengths)
    ends = boundaries(lengths, num_samples)
    words = _map_words(row["words"], text)
    for chunk, group in enumerate(assign_words(lengths, num_samples, words), 1):
        for w in group:
            # Shift only supervision, before resolving tokens that span multiple words.
            target = min(num_samples, w["end_sample"] + delay_samples)
            w.update(mfa_chunk=chunk, emit_chunk=bisect_left(ends, target) + 1)
    ids, owners, spanning = _tokens(text, words, tokenizer)
    per_chunk = [[] for _ in lengths]
    for token, index in zip(ids, owners, strict=True):
        per_chunk[words[index]["emit_chunk"] - 1].append(token)
    if [x for group in per_chunk for x in group] != ids:
        raise ValueError("token order changed across blocks")
    blocks, p, frame = [], 0, 0
    for k, (n, end, delta) in enumerate(zip(lengths, ends, per_chunk, strict=True), 1):
        start = p
        while p < len(words) and words[p]["emit_chunk"] == k:
            p += 1
        ready = min(num_samples, 880 + (frame + CHUNK + RIGHT - 1) * STRIDE)
        blocks.append(BlockPlan(k, frame, n, end, ready, (start, p), delta))
        frame += n
    return UtterancePlan(row["key"], row["subset"], row["path"], RATE,
                         num_samples, text, words, blocks, spanning)


def stratified_sample(rows, count, seed=42, strata=8):
    """Deterministic duration-stratified sampling for controlled short-run pilots."""
    items = sorted(rows, key=lambda r: (r["num_samples"], r["key"]))
    if count <= 0 or count > len(items):
        raise ValueError(f"Invalid stratified sample count {count} for {len(items)} rows")
    k = min(max(1, strata), len(items), count)
    rng = random.Random(seed)
    base, rem = divmod(count, k)
    picked = []
    for s in range(k):
        lo = (s * len(items)) // k
        hi = ((s + 1) * len(items)) // k
        bucket = items[lo:hi]
        take = base + (1 if s < rem else 0)
        picked.extend(rng.sample(bucket, take))
    rng.shuffle(picked)
    return picked


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _aligned(path, subset):
    # Pinned full_align.py export puts one utterance per line. Keep memory
    # bounded instead of expanding the 295 MB subset into millions of objects.
    with path.open(encoding="utf-8") as f:
        header = json.loads(f.readline() + "]}")
        if (header["subset"], header["time_unit"], header["time_origin"],
                header["interval_convention"]) != (subset, "ms", "start_of_audio_file", "[start_ms,end_ms)"):
            raise ValueError(f"alignment header mismatch: {path}")
        for line in f:
            line = line.strip()
            if line == "]}":
                return
            row = json.loads(line.rstrip(","))
            if row["subset"] != subset:
                raise ValueError(f"wrong split: {row['utterance_id']}")
            yield row
        raise ValueError(f"unterminated MFA file {path}")


def _manifest(path, seen, select=None):
    index = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = canonical_id(row["key"])
            if key in seen:
                raise ValueError(f"duplicate or overlapping manifest key {key} in {path}")
            seen.add(key)
            if select is None or key in select:
                index[key] = dict(key=key, source_key=row["key"], path=row["path"], target=row["target"])
    return index


def _line(file, row):
    file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _verified_prefix(wave, n, proof):
    """Compare read_pcm's lossless normalized samples to a trusted FLAC prefix digest."""
    import numpy as np

    digest = proof.get("prefix_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("missing or malformed prefix_sha256")
    pcm = np.asarray(wave)
    if pcm.shape != (n,):
        raise ValueError("audio shape changed during trim verification")
    if pcm.dtype != np.int16:
        if not np.issubdtype(pcm.dtype, np.floating):
            raise ValueError("expected int16 or normalized PCM")
        scaled = pcm * 32768.0
        if not (np.isfinite(scaled).all() and scaled.min() >= -32768 and scaled.max() <= 32767
                and np.array_equal(scaled, np.rint(scaled))):
            raise ValueError("invalid normalized int16 PCM")
        pcm = scaled
    actual = hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
    if actual != digest.lower():
        raise ValueError("trim prefix_sha256 mismatch")
    return actual


def _check_row(row, alignment, tokenizer, read_pcm, decoded_samples=None, trim_proofs=None):
    t_man = normalize(row["target"])
    t_mfa = normalize(alignment["transcript"])
    if t_man != t_mfa:
        if " ".join(t_man.replace("'", "").split()) == " ".join(t_mfa.replace("'", "").split()):
            row["apostrophe_normalized"] = True
        else:
            raise ValueError("manifest/MFA transcript disagreement")
    mfa_n = alignment["num_samples"]
    words = alignment["words"]
    wave = read_pcm(row["path"]) if decoded_samples is None else None
    n = len(wave) if decoded_samples is None else decoded_samples
    row["decoded_num_samples"] = n
    diff = mfa_n - n
    proof = None if trim_proofs is None else trim_proofs.get(row["key"])
    proof_ok = (
        diff in PROVEN_TRIM_DIFFS and n > 0 and n % 16 == 0
        and (
            trim_proofs is None
            or (
                proof is not None
                and proof.get("mfa_num_samples") == mfa_n
                and proof.get("decoded_num_samples") == n
                and proof.get("start_shift_samples") == 0
            )
        )
    )
    if proof_ok:
        # Parallel audits normally only return lengths. Re-read only the shortfall rows.
        if proof is not None:
            digest = _verified_prefix(wave if wave is not None else read_pcm(row["path"]), n, proof)
        clamped = False
        if words and words[-1]["end_ms"] * 16 > n:
            if words[-1]["end_ms"] * 16 - n <= 16 and words[-1]["start_ms"] * 16 < n:
                words = [dict(w) for w in words]
                words[-1]["orig_end_ms"] = words[-1]["end_ms"]
                words[-1]["end_ms"] = n // 16
                clamped = True
        row["mfa_num_samples"] = mfa_n
        transform = {
            "type": "proven_trailing_trim",
            "start_shift_samples": 0,
            "mfa_num_samples": mfa_n,
            "decoded_num_samples": n,
            "trimmed_tail_samples": diff,
            "last_word_end_clamped_ms": 1 if clamped else 0,
        }
        transform["verification"] = "observed_length_rule" if proof is None else "pcm_prefix_sha256"
        if proof is not None:
            transform["prefix_sha256"] = digest
        row["audio_transform"] = transform
        effective_n = n
    else:
        effective_n = mfa_n
    row.update(words=words, num_samples=effective_n,
               sample_rate=alignment["sample_rate"], channels=alignment["channels"])
    plan = make_plan(row, tokenizer, planned_lengths(n), n)
    row.update(normalized_text=plan.normalized_text, timing_valid=True,
               words=plan.words, cross_word_tokens=plan.cross_word_tokens)
    return plan


def _decode_length_safe(read_pcm, path):
    try:
        return len(read_pcm(path)), None
    except (ValueError, KeyError, OSError, RuntimeError, UnicodeError) as exc:
        return None, exc


def _pilot_rows():
    for r in json.loads(PILOT.read_text(encoding="utf-8"))["utterances"]:
        yield dict(r, utterance_id=r["key"], transcript=r["target"], channels=1)


def _length_stats(stats, plan, header_rows):
    counts = [len(b.delta_ids) for b in plan.block_plans]
    frames = sum(b.frame_count for b in plan.block_plans)
    stats["blocks"] += len(counts)
    stats["empty_blocks"] += counts.count(0)
    stats["max_frames"] = max(stats["max_frames"], frames)
    stats["max_delta_tokens"] = max(stats["max_delta_tokens"], max(counts))
    stats["text_tokens"] += sum(counts)
    stats.setdefault("delta_token_histogram", Counter()).update(counts)
    # Worst case: every effective frame survives compression. Include both
    # closing positions for interleaved training, one EOS for the FULL arm.
    for arm, prefix in header_rows.items():
        extra = 2 * len(counts) + 2 if arm == "V4-MFA" else 1
        upper = prefix + frames + sum(counts) + extra
        key = f"{arm}_max_train_rows_upper_bound"
        if upper > stats[key]:
            stats[key] = upper
            stats[f"{arm}_longest_upper_bound_id"] = plan.id


def audit(args, report, tokenizer, read_pcm):
    pilot = list(_pilot_rows()) if args.pilot else []
    splits = ["pilot"] if pilot else list(EXPECTED)
    manifests = {"train": args.train_manifest}
    if not pilot:
        manifests.update({s: ROOT / "phase-a/data" / s / "multitask.jsonl" for s in ("dev-clean", "dev-other")})
        manifests.update({"test-clean": ROOT / "full-test-clean/data/multitask.jsonl",
                          "test-other": REP / "data/test-other-full/multitask.jsonl"})
    report["manifests"] = {s: {"path": str(p.resolve()), "sha256": sha256(p)} for s, p in manifests.items()}
    manifest_seen, aligned_seen = set(), set()
    indexes = {}
    for s, path in manifests.items():
        before = len(manifest_seen)
        indexes[s] = _manifest(path, manifest_seen, {r["key"] for r in pilot} if pilot else None)
        report["manifests"][s]["count"] = len(manifest_seen) - before
    report["splits"] = {}
    rng = random.Random(args.seed)
    shortlist, eligible, defects = [], 0, Counter()
    shortrun_count = getattr(args, "shortrun_count", 0) or 0
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    allow_missing = int(getattr(args, "allow_missing_train_manifest", 0) or 0)
    trim_proof_path = getattr(args, "trim_proof_manifest", None)
    trim_proofs = None
    if trim_proof_path is not None:
        trim_proofs = {}
        for line in Path(trim_proof_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item["key"] in trim_proofs:
                    raise ValueError(f"duplicate trim proof for {item['key']}")
                trim_proofs[item["key"]] = item
        report["trim_proof_manifest"] = {"path": str(Path(trim_proof_path).resolve()),
                                         "sha256": sha256(Path(trim_proof_path)),
                                         "count": len(trim_proofs)}
    clean100_rows = []
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        with (args.out / "issues.jsonl").open("x", encoding="utf-8") as issues, \
                (args.out / "train.jsonl").open("x", encoding="utf-8") as train:
            for split in splits:
                training = split.startswith("train") or split == "pilot"
                index = indexes["train" if training else split]
                rows = pilot if pilot else _aligned(args.mfa_dir / f"{split}.json", split)
                stats = Counter()
                report["splits"][split] = stats
                out = train if training else (args.out / f"{split}.jsonl").open("x", encoding="utf-8")
                try:
                    rows_iter = iter(rows)
                    chunk_size = 512 if pool is not None else 1
                    while True:
                        batch = list(itertools.islice(rows_iter, chunk_size))
                        if not batch:
                            break
                        items = []
                        decode_paths = []
                        for a in batch:
                            key = a["utterance_id"]
                            if key in aligned_seen:
                                raise ValueError(f"duplicate or overlapping alignment key {key}")
                            aligned_seen.add(key)
                            stats["mfa_rows"] += 1
                            stats["mfa_words"] += len(a["words"])
                            row = index.pop(key, None)
                            items.append((key, a, row))
                            if row is not None and pool is not None:
                                decode_paths.append(row["path"])
                        decoded_iter = (
                            iter(pool.map(lambda p: _decode_length_safe(read_pcm, p), decode_paths))
                            if pool is not None else None
                        )
                        for key, a, row in items:
                            if row is None:
                                _line(issues, dict(key=key, subset=split, reason="no_manifest_entry",
                                                   excluded_from_training=training))
                                stats["no_manifest_entry"] += 1
                                defects["train_no_manifest_entry" if training else "eval_no_manifest_entry"] += 1
                                continue
                            row["subset"] = a["subset"]
                            n, err = next(decoded_iter) if decoded_iter is not None else (None, None)
                            try:
                                if err is not None:
                                    raise err
                                plan = _check_row(row, a, tokenizer, read_pcm,
                                                  decoded_samples=n, trim_proofs=trim_proofs)
                            except (ValueError, KeyError, OSError, RuntimeError, UnicodeError) as exc:
                                row.update(timing_valid=False, timing_error=str(exc))
                                stats["invalid_timing_or_text"] += 1
                                _line(issues, dict(key=key, subset=row["subset"], path=row["path"],
                                                   reason=str(exc), excluded_from_training=training))
                                if training:
                                    continue
                            else:
                                stats["valid"] += 1
                                stats["samples"] += plan.num_samples
                                stats["cross_word_tokens"] += len(plan.cross_word_tokens)
                                stats["phone_split"] += sum(w.get("timing_method") == "phone_split" for w in plan.words)
                                stats["apostrophe_normalized"] += int(bool(row.get("apostrophe_normalized")))
                                tr = row.get("audio_transform")
                                if tr and tr.get("type") == "proven_trailing_trim":
                                    stats["proven_trailing_trim"] += 1
                                    stats[tr["verification"]] += 1
                                    stats["last_word_end_clamped"] += int(bool(tr.get("last_word_end_clamped_ms")))
                                _length_stats(stats, plan, report["header_rows"])
                                if row["subset"] == "train-clean-100":
                                    eligible += 1
                                    if eligible <= 32:
                                        shortlist.append(row)
                                    else:
                                        j = rng.randrange(eligible)
                                        if j < 32:
                                            shortlist[j] = row
                                    if shortrun_count:
                                        clean100_rows.append(row)
                            _line(out, row)
                            stats["written"] += 1
                    if not pilot and (stats["mfa_rows"], stats["mfa_words"]) != EXPECTED[split][:2]:
                        raise ValueError(f"unexpected row/word count for {split}")
                    if not training:
                        # Untrusted timestamps can only remove latency observations,
                        # never utterances from text scoring.
                        for row in index.values():
                            row.update(subset=split, timing_valid=False, timing_error="missing_alignment")
                            _line(out, row)
                            _line(issues, dict(key=row["key"], subset=split, reason="missing_alignment"))
                            stats["missing_alignment"] += 1
                            stats["written"] += 1
                        defects["missing_alignment"] += len(index)
                        index.clear()
                finally:
                    if not training:
                        out.close()
                stats["timing_coverage"] = stats["valid"] / max(1, stats["mfa_rows"] + stats["missing_alignment"])
                matched_total = stats["mfa_rows"] - stats["no_manifest_entry"] + stats["missing_alignment"]
                stats["manifest_coverage"] = stats["valid"] / max(1, matched_total)
                print(split, dict(stats), flush=True)
            for key in indexes["train"]:
                _line(issues, dict(key=key, subset="train", reason="missing_alignment"))
                defects["missing_alignment"] += 1
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    if not pilot:
        with (args.out / "pilot32.jsonl").open("x", encoding="utf-8") as f:
            for row in shortlist:
                _line(f, row)
        report["pilot32_keys"] = [r["key"] for r in shortlist]
        if shortrun_count:
            chosen = stratified_sample(clean100_rows, shortrun_count, seed=args.seed)
            out_name = f"shortrun_{shortrun_count}.jsonl"
            with (args.out / out_name).open("x", encoding="utf-8") as f:
                for row in chosen:
                    _line(f, row)
            report["shortrun"] = dict(file=out_name, count=len(chosen), seed=args.seed,
                                      keys=[r["key"] for r in chosen])
    report["training_rows"] = sum(v["valid"] for k, v in report["splits"].items()
                                  if k.startswith("train") or k == "pilot")
    report["key_defects"] = dict(defects)
    report["allow_missing_train_manifest"] = allow_missing
    fatal_defects = {
        k: v for k, v in defects.items()
        if v > (allow_missing if k == "train_no_manifest_entry" else 0)
    }
    if fatal_defects or not report["training_rows"]:
        raise ValueError(f"manifest coverage failure or no trainable audio: {dict(defects)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--pilot", action="store_true")
    source.add_argument("--mfa-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inspect", action="store_true", help="only verify timestamp files and fingerprints")
    ap.add_argument("--train-manifest", type=Path, default=REP / "data/librispeech/train/multitask.jsonl")
    ap.add_argument("--tokenizer", type=Path, default=QWEN)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shortrun-count", type=int, default=0,
                    help="Optional stratified sample count from train-clean-100 for Step 5 short runs")
    ap.add_argument("--allow-missing-train-manifest", type=int, default=0,
                    help="Max training-split MFA rows allowed to be absent from --train-manifest")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel audio decode threads (bit-identical output to 1)")
    ap.add_argument("--trim-proof-manifest", type=Path, default=None,
                    help="Optional JSONL pinning verified per-utterance trailing trims and prefix hashes")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(protocol="interleave-v1", status="failed", seed=args.seed, files={})
    try:
        if args.pilot:
            report["files"]["pilot"] = dict(path=str(PILOT), sha256=sha256(PILOT))
        else:
            for s, (_, _, expected) in EXPECTED.items():
                path = args.mfa_dir / f"{s}.json"
                digest = sha256(path) if path.is_file() else None
                report["files"][s] = dict(path=str(path.resolve()), expected=expected, sha256=digest,
                                          verified=expected == digest)
            failed = [s for s, row in report["files"].items() if not row["verified"]]
            if failed:
                raise ValueError(f"missing or unverified MFA files: {failed}")
        if args.inspect:
            report["status"] = "files_only"
            return
        from transformers import AutoTokenizer

        sys.path.insert(0, str(ROOT / "full-test-clean/driver"))
        from tasu_v31_acoustic import read_pcm
        from v4_model import HEADER, BEFORE, AFTER, encode

        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), use_fast=True, local_files_only=True)
        report["header_rows"] = {"V4-MFA": len(encode(tokenizer, HEADER)),
                                 "FULL": len(encode(tokenizer, BEFORE)) + len(encode(tokenizer, AFTER))}
        report["tokenizer"] = dict(path=str(args.tokenizer.resolve()), tokenizer_class=type(tokenizer).__name__,
                                   files={p.name: sha256(p) for p in args.tokenizer.glob("tokenizer*.json")})
        audit(args, report, tokenizer, read_pcm)
        has_exclusions = any(
            s["invalid_timing_or_text"] or s["no_manifest_entry"]
            for s in report["splits"].values()
        )
        report["status"] = "with_exclusions" if has_exclusions else "ok"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["outputs"] = {p.name: sha256(p) for p in args.out.glob("*.jsonl")}
        (args.out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
