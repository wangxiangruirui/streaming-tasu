#!/usr/bin/env python3
"""Score irreversible interleave-v1 commits or a whole-sentence publication.

The manifest is the denominator, even for missing or failed decodes. Only the
scorer sees references. Timing keys refer to cleaned reference word indices.
All wall clocks are milliseconds from the start of one utterance.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import runpy
import string
import subprocess
import sys
import unicodedata


SPLITS = {"dev-clean": (2703, 54402), "dev-other": (2864, 50948),
          "test-clean": (2620, 52576), "test-other": (2939, 52343)}
MARKS = set(string.punctuation + "，。！？：；、（）“”‘’【】《》…「」︰『』")
CONTROL = re.compile(r"<\|(?:wait|chunk_end|audio_end|im_end|im_start|endoftext)\|>|<speech>")
WORD_METRICS = ("audio_ms", "visible_ms", "owner_audio_ms", "model_wait_ms", "wait_chunks")
CHUNK_FRAMES = 11
FRAME_STRIDE = 960
FIRST_PACKET_SAMPLES = 880 + (CHUNK_FRAMES + 1 - 1) * FRAME_STRIDE


def planned_lengths(samples: int) -> list[int]:
    """Independent acoustic commit plan for mono 16 kHz audio (C=11, R=1)."""
    mel = max(0, 1 + (samples - 400) // 160)
    frames = (mel + 5) // 6
    return [min(CHUNK_FRAMES, frames - i) for i in range(0, frames, CHUNK_FRAMES)]


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def manifest(path):
    rows = {}
    for row in read_rows(path):
        key = row["key"]
        if not isinstance(key, str) or not key or key in rows or any(c.isspace() for c in key):
            raise ValueError(f"{path}: invalid or duplicated key {key!r}")
        if not isinstance(row.get("target"), str):
            raise ValueError(f"{key}: missing reference text")
        rows[key] = row
    if not rows:
        raise ValueError(f"{path}: empty reference manifest")
    return rows


def merge(paths, expected):
    traces = {}
    identity, checkpoints = set(), set()
    for path in paths:
        shard = defaultdict(list)
        for event in read_rows(path):
            uid = event["id"]
            if uid not in expected or uid in traces:
                raise ValueError(f"{path}: unexpected or cross-shard duplicate ID {uid}")
            identity.add((event.get("run_id"), event.get("protocol"), event.get("config_sha256"),
                          event.get("replay_paced", event.get("paced", False))))
            if event.get("checkpoint_sha256"):
                checkpoints.add(event["checkpoint_sha256"])
            shard[uid].append(event)
        traces.update(shard)
    if len(identity) > 1 or len(checkpoints) > 1:
        raise ValueError("Mixed runs, checkpoints, protocols, configurations or replay clocks")
    return traces


def ratio(n, d):
    return n / d if d else None


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}

    def quantile(q):
        i = (len(values) - 1) * q
        lo, hi = math.floor(i), math.ceil(i)
        return round(values[lo] + (values[hi] - values[lo]) * (i - lo), 4)

    return {"n": len(values), **{f"p{q}": quantile(q / 100) for q in (50, 90, 95, 99)},
            "max": round(values[-1], 4)}


def valid_char(c):
    return c.isprintable() and c not in MARKS and unicodedata.name(c, None) is not None


def spans(text, valid=valid_char):
    """Equivalent to clean_marks + WeNet English tokenization, retaining source offsets."""
    chars = [(i, c) for i, c in enumerate(text) if valid(c) and c not in "「」︰『』"]
    pos = 0
    while pos < len(chars):
        index, c = chars[pos]
        pos += 1
        if c.isspace():
            continue
        start = pos - 1
        if unicodedata.category(c) != "Lo":
            while pos < len(chars) and chars[pos][1].isascii() and not chars[pos][1].isspace():
                pos += 1
        yield "".join(x[1] for x in chars[start:pos]).upper(), index, chars[pos - 1][0] + 1


def align(ref, hyp, *, free_suffix=False):
    """WeNet minimum edits, ties prefer deletion, insertion, then diagonal."""
    previous = list(range(len(hyp) + 1))
    ends = [previous[-1]]
    path = [["I"] * (len(hyp) + 1)]
    for i, r in enumerate(ref, 1):
        curr, ops = [i], ["D"]
        for j, h in enumerate(hyp, 1):
            choices = (previous[j] + 1, curr[-1] + 1, previous[j - 1] + (r != h))
            cost = min(choices)
            curr.append(cost)
            ops.append(("D", "I", "C" if r == h else "S")[choices.index(cost)])
        previous = curr
        ends.append(curr[-1])
        path.append(ops)
    # A live preview can end at any reference prefix. Ties use the earliest end.
    i = min(range(len(ends)), key=ends.__getitem__) if free_suffix else len(ref)
    j = len(hyp)
    pairs = []
    while i or j:
        op = path[i][j]
        i -= op != "I"
        j -= op != "D"
        pairs.append((op, i if op != "I" else None, j if op != "D" else None))
    return pairs[::-1]


def word_times(row, ref, samples, valid):
    if row.get("timing_valid") is False:
        return [], row.get("timing_error") or "invalid_alignment"
    if not row.get("words"):
        return [], "no_alignment"
    if (row.get("sample_rate", 16000) != 16000 or row.get("channels", 1) != 1
            or type(samples) is not int or samples != row.get("num_samples")):
        return [], "audio_mismatch"
    last = 0
    times = []
    for word in row["words"]:
        a, b = word.get("start_ms"), word.get("end_ms")
        if type(a) is not int or type(b) is not int or not last <= a < b or b * 16 > samples:
            return [], "invalid_word_interval"
        last = b
        times.append((a, b))
    actual = [[v[0] for v in spans(w["word"], valid)] for w in row["words"]]
    if actual != [[r] for r in ref]:
        return [], "ambiguous_reference_mapping"
    return times, None


def clock(event, key):
    x = event[key]
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError(f"{event['id']}: invalid {key}")
    return x


def validate(events, streaming, tokenizer=None):
    final = events[-1]
    uid = final["id"]
    if final["type"] != "final" or any(d["type"] != "delta" for d in events[:-1]):
        raise ValueError(f"{uid}: expected a single terminal final")
    if len({e.get("trace_id") for e in events}) != 1:
        raise ValueError(f"{uid}: inconsistent trace IDs")
    if type(final.get("replay_paced", final.get("paced", False))) is not bool:
        raise ValueError(f"{uid}: invalid replay clock")
    if not streaming and len(events) != 1:
        raise ValueError(f"{uid}: sentence-only mode does not accept deltas")
    if not streaming and "final_ms" not in final and "eof_received_ms" not in final:
        if final.get("replay_paced", final.get("paced", False)):
            raise ValueError(f"{uid}: paced result lacks wall clocks")
        return  # Historical transcript without measurement.
    samples = final["audio_samples"]
    if type(samples) is not int or samples < 0:
        raise ValueError(f"{uid}: invalid audio length")
    if clock(final, "final_ms") < clock(final, "eof_received_ms"):
        raise ValueError(f"{uid}: final before EOF")
    if not streaming:
        return
    if final.get("protocol", "interleave-v1") != "interleave-v1":
        raise ValueError(f"{uid}: unsupported protocol")
    text, ids = "", []
    previous, ready, core, frames, kv = 0, 0, 0, 0, None
    for i, d in enumerate(events[:-1], 1):
        if (d["chunk"] != i or not core < d["core_end_sample"] <= samples
                or not ready <= d["ready_sample"] <= samples or not frames < d["frames"] <= frames + 11
                or d.get("frame_start", frames) != frames or d.get("frame_count", d["frames"] - frames)
                != d["frames"] - frames):
            raise ValueError(f"{uid}: invalid chunk {i} or acoustic coverage")
        core, ready, frames = d["core_end_sample"], d["ready_sample"], d["frames"]
        if not (clock(d, "received_ms") <= clock(d, "start_ms") <= clock(d, "visible_ms")
                and previous <= d["visible_ms"] <= final["final_ms"]):
            raise ValueError(f"{uid}: inconsistent clocks at {i}")
        if "committed_ms" in d:
            if not (clock(d, "start_ms") <= clock(d, "committed_ms") <= clock(d, "visible_ms")):
                raise ValueError(f"{uid}: inconsistent committed/visible clocks at {i}")
        previous = d["visible_ms"]
        if d.get("status", "ok") == "ok" and d["stop"] != "wait":
            raise ValueError(f"{uid}: successful block missing WAIT")
        if not isinstance(d["text_ids"], list) or any(type(t) is not int or t < 0 for t in d["text_ids"]):
            raise ValueError(f"{uid}: invalid text IDs")
        if d.get("status", "ok") == "ok" and "audio_rows" in d:
            if ((kv is not None and kv != d["kv_before"])
                    or d["kv_after"] - d["kv_before"] != d["audio_rows"] + len(d["text_ids"]) + 2):
                raise ValueError(f"{uid}: cache offset or append length mismatch at block {i}")
            kv = d["kv_after"]
        ids.extend(d["text_ids"])
        text += d["delta_text"]
        if text != d["text"] or (d["delta_text"] and not d["text_ids"]):
            raise ValueError(f"{uid}: prefix rewritten at {i}")
        if tokenizer is not None and tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"{uid}: token and display mismatch at {i}")
    if text != final["text"] or final.get("text_ids", ids) != ids:
        raise ValueError(f"{uid}: final differs from committed deltas")
    if final.get("status", "ok") == "ok":
        if final["stop"] != "eos" or (samples >= 400 and not frames):
            raise ValueError(f"{uid}: missing blocks or normal closure")
        expected_lengths = planned_lengths(samples)
        actual_lengths = [
            d.get("frame_count", d["frames"] - (events[i - 1]["frames"] if i > 0 else 0))
            for i, d in enumerate(events[:-1])
        ]
        if actual_lengths != expected_lengths or final.get("frames", frames) != sum(expected_lengths):
            raise ValueError(
                f"{uid}: acoustic block plan mismatch: got {actual_lengths} (total={final.get('frames', frames)}), "
                f"expected {expected_lengths} (total={sum(expected_lengths)}) for {samples} samples"
            )
        n_chunks = len(expected_lengths)
        for k, d in enumerate(events[:-1], 1):
            exp_core = samples if k == n_chunks else k * CHUNK_FRAMES * FRAME_STRIDE
            exp_ready = min(samples, FIRST_PACKET_SAMPLES + (k - 1) * CHUNK_FRAMES * FRAME_STRIDE)
            if d["core_end_sample"] != exp_core or d["ready_sample"] != exp_ready:
                raise ValueError(
                    f"{uid}: chunk {k} boundary mismatch: core={d['core_end_sample']} (exp {exp_core}), "
                    f"ready={d['ready_sample']} (exp {exp_ready})"
                )
        if kv is not None and (final.get("kv_before") != kv or final.get("kv_after") != kv + 1):
            raise ValueError(f"{uid}: AUDIO_END did not append exactly once")


def hypothesis_chunks(deltas, final, valid):
    """Map each word's last retained character to its publishing block."""
    parts = [e["delta_text"] for e in deltas] if deltas else [final["text"]]
    pieces = [CONTROL.sub("", p).replace("\t", " ").replace("\n", " ").replace("\r", " ")
              for p in parts]
    text = "".join(pieces)
    ends = []
    offset = 0
    for piece in pieces:
        offset += len(piece)
        ends.append(offset)
    positions = [(word, bisect_right(ends, start), bisect_left(ends, end))
                 for word, start, end in spans(text, valid)]
    return text, positions


def baseline_final(event, field):
    """Adapt v3.1 endpoint names without using a rescored string for preview quality."""
    return dict(event, text=event[field], final_ms=event["elapsed_ms"],
                eof_received_ms=event["audio_eof_elapsed_ms"])


def score_preview(row, events, valid):
    """Preview timestamps are first sightings and can be revoked later."""
    final, partials = events[-1], events[:-1]
    if (final["type"] != "final" or final.get("segment", 0) or final.get("reason") != "audio_eos"
            or any(e["type"] != "partial" or e.get("segment", 0) for e in partials)):
        raise ValueError(f"{row['key']}: expected one unsegmented CTC replay")
    if partials and partials[-1]["text"] != final["preview"]:
        raise ValueError(f"{row['key']}: preview differs from last partial")
    # Only use the terminal event for text, never for CTC word timing.
    stats, words = score_one(row, [baseline_final(final, "preview")], "FULL", valid)
    refs = [w["ref"] for w in words if w["ref_index"] is not None]
    greedy = [w for w, _, _ in spans(final["ctc_greedy"], valid)]
    stats["greedy_counts"] = dict(Counter(op for op, _, _ in align(refs, greedy)))
    stats["ctc_greedy"] = final["ctc_greedy"]
    stats["utterance_ms"] = {}
    first = {"preview_first_ms": {}, "preview_stable_ms": {}}
    if stats["paced"] and not stats["timing_error"]:
        for event in partials:
            for field, label in (("text", "preview_first_ms"), ("stable_text", "preview_stable_ms")):
                snapshot = [w for w, _, _ in spans(event.get(field, ""), valid)]
                for op, i, _ in align(refs, snapshot, free_suffix=True):
                    if op == "C":
                        first[label].setdefault(i, clock(event, "elapsed_ms"))
    for w in words:
        for name in ("visible_ms", "before_eof", "audio_ms", "published_ms"):
            w.pop(name, None)
        for label, observed in first.items():
            if w["ref_index"] in observed:
                w[label] = observed[w["ref_index"]] - w["end_ms"]
    return stats, words


def score_one(row, events, mode="V4-MFA", valid=valid_char, tokenizer=None):
    if events and mode == "CTC":
        return score_preview(row, events, valid)
    if events and mode == "B-REF" and "audio_eof_elapsed_ms" in events[-1]:
        if any(e.get("segment", 0) or e["type"] != "partial" for e in events[:-1]):
            raise ValueError(f"{row['key']}: expected a single-segment B-REF replay")
        events = [baseline_final(events[-1], "text")]
    streaming = mode == "V4-MFA"
    uid = row["key"]
    ref = [w for w, _, _ in spans(row["target"], valid)]
    if events:
        if any(e["id"] != uid for e in events):
            raise ValueError(f"{uid}: different recording ID in trace")
        validate(events, streaming, tokenizer)
    final = events[-1] if events else {"text": "", "audio_samples": row.get("num_samples"),
                                      "status": "missing", "error": "missing_final"}
    deltas = events[:-1]
    paced = final.get("replay_paced", final.get("paced", False))
    samples = final.get("audio_samples", row.get("num_samples"))
    eof, end = final.get("eof_received_ms"), final.get("final_ms")
    times, reason = word_times(row, ref, samples, valid)
    hypothesis, positions = hypothesis_chunks(deltas, final, valid)
    hyp = [p[0] for p in positions]
    cores = [d["core_end_sample"] for d in deltas]
    counts = Counter()
    words = []
    occupied = set()
    for op, i, j in align(ref, hyp):
        counts[op] += 1
        w = {"id": uid, "op": op, "ref_index": i, "hyp_index": j,
             "ref": ref[i] if i is not None else None,
             "hyp": hyp[j] if j is not None else None}
        if j is not None:
            _, first, last = positions[j]
            if deltas:
                w.update(first_chunk=first + 1, last_chunk=last + 1)
                counts["split_words"] += first != last
                counts["last_chunk_words"] += last == len(deltas) - 1
            if op == "I" and j and hyp[j] == hyp[j - 1]:
                counts["repeated_insertions"] += 1
        if i is not None and times:
            a, b = times[i]
            w.update(start_ms=a, end_ms=b)
            # A final full block may have arrived before the EOF notification.
            owner = min(bisect_left(cores, b * 16), len(cores) - 1)
            if owner >= 0:
                d = deltas[owner]
                occupied.add(owner)
                owner_ready = d["ready_sample"] / 16
                w.update(owner_chunk=owner + 1, owner_audio_ms=owner_ready - b,
                         can_commit_before_eof=not d.get("is_flush", False)
                         and d["ready_sample"] < samples)
            if op == "C" and end is not None:
                if deltas:
                    event = deltas[last]
                    ready = event["ready_sample"] / 16
                    visible = event["visible_ms"]
                    w.update(model_wait_ms=ready - owner_ready, wait_chunks=last - owner)
                else:
                    ready, visible = samples / 16, end
                w["audio_ms"] = ready - b
                if paced:
                    w.update(visible_ms=visible - b, published_ms=visible, before_eof=visible < eof)
        words.append(w)
    errors = [d.get("error") or d.get("stop") or "decode_error"
              for d in (events or [final]) if d.get("status", "ok") != "ok"]
    if events and row.get("timing_valid") is True and samples != row.get("num_samples"):
        # The trace can be internally consistent even if its input was truncated.
        # Keep the full reference denominator and explicitly flag the decode.
        errors.append("audio_mismatch")
    if CONTROL.search(final["text"]):
        errors.append("unexpected_control_token")
    stats = {"id": uid, "text": final["text"], "hypothesis": hypothesis,
             "ref_sha256": hashlib.sha256(" ".join(ref).encode()).hexdigest(),
             "N": len(ref), "hyp_words": len(hyp), "counts": dict(counts),
             "timing_error": reason, "errors": sorted(set(errors)), "samples": samples, "paced": paced,
             "raw_eos_hit": final.get("raw_eos_hit"), "run_id": final.get("run_id"),
             "config_sha256": final.get("config_sha256"),
             "requested_backend": final.get("requested_backend", final.get("backend")),
             "actual_backend": final.get("actual_backend", final.get("backend")),
             "backend_fallback": bool(final.get("backend_fallback", False)),
             "utterance_ms": {}, "blocks": []}
    if not events or end is None:
        return stats, words
    if not paced:
        stats["unpaced_ms"] = end
    else:
        u = stats["utterance_ms"]
        u.update(eof_to_final=end - eof, audio_end_to_final=end - samples / 16)
        if times:
            u["last_reference_word_to_final"] = end - times[-1][1]
        if deltas:
            nonempty = [d["visible_ms"] for d in deltas if d["delta_text"].strip()]
            if nonempty:
                u.update(first_nonempty=nonempty[0], last_nonempty=nonempty[-1])
                counts["only_after_eof"] = int(nonempty[0] >= eof)
            else:
                counts["no_nonempty_delta"] = 1
            counts["pending_at_eof"] = sum(d["visible_ms"] >= eof for d in deltas)
            u["drain_after_eof"] = max(0, deltas[-1]["visible_ms"] - eof)
            u["close"] = final.get("close_ms", end - max(eof, deltas[-1]["visible_ms"]))
            u["flush"] = final.get("flush_ms")
    stage_names = ("encode_ms", "frontend_ms", "encoder_ms", "project_ms", "prefill_ms",
                   "decode_ms", "wait_ms", "consumer_ms")
    stats["compute_ms"] = {}
    for name in stage_names:
        if any(name in d for d in deltas) or f"tail_{name}" in final:
            total_stage = sum(d.get(name, 0.0) for d in deltas)
            if name in ("encode_ms", "frontend_ms", "encoder_ms"):
                total_stage += float(final.get(f"tail_{name}", 0.0) or 0.0)
            elif name == "consumer_ms":
                total_stage += float(final.get("consumer_ms", 0.0) or 0.0)
            stats["compute_ms"][name] = total_stage
        elif not deltas and name in final and final.get(name) is not None:
            stats["compute_ms"][name] = float(final[name])
    for k, d in enumerate(deltas):
        empty = not d["text_ids"]
        counts["empty_blocks"] += empty
        counts["masked"] += d.get("masked_count", 0)
        counts["repeat_boundaries"] += int(bool(d.get("boundary_repeat")))
        if times:
            kind = "speech" if k in occupied else "empty"
            counts[f"ref_{kind}"] += 1
            counts[f"empty_on_{kind}"] += empty
        if paced:
            blk = {
                "chunk": k + 1, "packet_id": d.get("packet_id"),
                "transport": d["received_ms"] - d["ready_sample"] / 16,
                "queue": d["start_ms"] - d["received_ms"],
                "compute_to_visible": d["visible_ms"] - d["start_ms"],
            }
            if "committed_ms" in d:
                blk["compute_to_committed"] = d["committed_ms"] - d["start_ms"]
                blk["consumer_publish"] = d["visible_ms"] - d["committed_ms"]
            stats["blocks"].append(blk)
    counts["blocks"] = len(deltas)
    stats["counts"] = dict(counts)
    return stats, words


def word_distributions(words):
    return {k: distribution(w.get(k) for w in words) for k in WORD_METRICS}


def compare(words, other_paths):
    def usable(rows):
        result = {}
        for w in rows:
            if w["op"] != "C" or "visible_ms" not in w:
                continue
            key = (w["id"], w["ref_index"])
            if key in result:
                raise ValueError(f"Duplicate reference index {key}")
            result[key] = w
        return result

    sets = {"current": usable(words), **{str(p): usable(read_rows(p)) for p in other_paths}}
    own = sets["current"]
    keys = set.intersection(*(set(group) for group in sets.values()))
    for k in keys:
        if len({(group[k]["ref"], group[k]["end_ms"]) for group in sets.values()}) > 1:
            raise ValueError(f"Different references or endpoints for {k}")
        own[k]["common_correct"] = True
    return {"n": len(keys), "systems": {name: word_distributions([group[k] for k in keys])
                                         for name, group in sets.items()}}


def paired_wer(utterances, path, repeats, seed):
    """Paired utterance resampling with a fresh pooled reference denominator per draw."""
    if repeats < 1:
        raise ValueError("Expected positive bootstrap repeats")
    utterances = list(utterances)
    current_ids = {u["id"] for u in utterances}
    if len(current_ids) != len(utterances):
        raise ValueError("Duplicate paired utterance ID in current run")
    if not utterances:
        raise ValueError("Paired comparison requires nonempty utterances")
    other = {}
    for item in read_rows(path):
        if item["id"] in other:
            raise ValueError(f"{path}: duplicate paired utterance {item['id']}")
        other[item["id"]] = item
    if set(other) != current_ids:
        raise ValueError("Paired comparison requires identical utterance coverage")
    pairs = []
    for u in utterances:
        v = other[u["id"]]
        if (u["N"], u["ref_sha256"]) != (v["N"], v["ref_sha256"]):
            raise ValueError(f"Paired reference mismatch {u['id']}")
        delta = sum(u["counts"].get(k, 0) - v["counts"].get(k, 0) for k in "SDI")
        pairs.append((delta, u["N"]))
        u["paired_error_delta"] = delta
    rng, draws = random.Random(seed), []
    for _ in range(repeats):
        sample = rng.choices(pairs, k=len(pairs))
        delta, n = map(sum, zip(*sample))
        if n:
            draws.append(100 * delta / n)
    draws.sort()
    delta, n = map(sum, zip(*pairs))
    return {"direction": "current minus comparator, percentage points", "utterances": len(pairs),
            "seed": seed, "valid_draws": len(draws), "requested_draws": repeats,
            "delta": ratio(100 * delta, n),
            "ci95": [draws[round((len(draws) - 1) * q)] for q in (.025, .975)] if draws else None}


def errors(counts, n):
    return {"wer_percent": ratio(100 * sum(counts[k] for k in "SDI"), n), "reference_words": n,
            "correct": counts["C"], "substitutions": counts["S"], "deletions": counts["D"],
            "insertions": counts["I"]}


def summarize(utterances, words):
    counts = Counter()
    for u in utterances:
        counts.update(u["counts"])
    n = sum(u["N"] for u in utterances)
    reliable = [w for w in words if "end_ms" in w]
    measured = [w for w in reliable if "visible_ms" in w]
    opportunities = [w for w in reliable if w.get("can_commit_before_eof")]
    pre = sum(w["before_eof"] for w in measured)
    n_paced = sum(u["paced"] for u in utterances)
    blocks = [b for u in utterances for b in u["blocks"]]
    unpaced = [u for u in utterances if "unpaced_ms" in u]
    eos = [u["raw_eos_hit"] for u in utterances if u["raw_eos_hit"] is not None]
    latency = {}
    if n_paced:
        latency = {
            "correct_commit_coverage": ratio(len(measured), n),
            "correct_before_eof_rate": ratio(pre, n),
            "opportunity_words": len(opportunities),
            "correct_before_eof_opportunity_rate": ratio(
                sum(w.get("before_eof", False) for w in opportunities), len(opportunities)),
            "early_rate": ratio(sum(w["visible_ms"] < 0 for w in measured), len(measured)),
            "only_after_eof_utterance_rate": ratio(counts["only_after_eof"], n_paced),
            **{f"within_{budget}ms": ratio(
                sum(0 <= w["visible_ms"] <= budget for w in measured), len(reliable))
               for budget in (500, 1000)},
        }
    wait_chunks_vals = [w["wait_chunks"] for w in words if w["op"] == "C" and "wait_chunks" in w]
    n_wc = len(wait_chunks_vals)
    wait_chunk_hist = {
        "n": n_wc,
        "early_lt0": sum(x < 0 for x in wait_chunks_vals),
        "exact_0": sum(x == 0 for x in wait_chunks_vals),
        "wait_1": sum(x == 1 for x in wait_chunks_vals),
        "wait_2": sum(x == 2 for x in wait_chunks_vals),
        "wait_ge3": sum(x >= 3 for x in wait_chunks_vals),
        "rates": {
            "early_lt0": ratio(sum(x < 0 for x in wait_chunks_vals), n_wc),
            "exact_0": ratio(sum(x == 0 for x in wait_chunks_vals), n_wc),
            "wait_1": ratio(sum(x == 1 for x in wait_chunks_vals), n_wc),
            "wait_2": ratio(sum(x == 2 for x in wait_chunks_vals), n_wc),
            "wait_ge3": ratio(sum(x >= 3 for x in wait_chunks_vals), n_wc),
        },
    }
    block_metric_keys = ("transport", "queue", "compute_to_visible", "compute_to_committed", "consumer_publish")
    report = {
        "utterances": len(utterances), "paced_utterances": n_paced,
        "wer": errors(counts, n),
        "word_counts": {"reliable": len(reliable), "unmapped": n - len(reliable),
                        "measured_correct": len(measured), "untimed_correct": counts["C"] - len(measured)},
        "coverage": latency,
        "counts": dict(counts),
        "audio_early_rate": ratio(sum(w.get("audio_ms", 0) < 0 for w in reliable),
                                  sum("audio_ms" in w for w in reliable)),
        "last_chunk_word_rate": ratio(counts["last_chunk_words"], sum(u["hyp_words"] for u in utterances))
        if counts["blocks"] else None,
        "empty_block_rate": {kind: ratio(counts[f"empty_on_{kind}"], counts[f"ref_{kind}"])
                             for kind in ("speech", "empty")},
        "decode_failures": sum(bool(u["errors"]) for u in utterances),
        "decode_failure_reasons": dict(Counter(e for u in utterances for e in set(u["errors"]))),
        "backend_fallbacks": sum(bool(u.get("backend_fallback")) for u in utterances),
        "config_sha256": next((u.get("config_sha256") for u in utterances if u.get("config_sha256")), None),
        "alignment_failures": dict(Counter(u["timing_error"] for u in utterances if u["timing_error"])),
        "raw_eos_hit_rate": ratio(sum(eos), len(eos)),
        "raw_eos_predictions": len(eos),
        "unmeasured_utterances": len(utterances) - n_paced - len(unpaced),
        "word_ms": word_distributions([w for w in words if w["op"] == "C"]),
        "model_wait_chunks": wait_chunk_hist,
        "block_ms": {k: distribution(b.get(k) for b in blocks) for k in block_metric_keys},
        "utterance_ms": {k: distribution(u["utterance_ms"].get(k) for u in utterances)
                         for k in ("eof_to_final", "audio_end_to_final", "last_reference_word_to_final",
                                   "first_nonempty", "last_nonempty", "drain_after_eof", "close", "flush")},
        "stage_totals_per_sentence_ms": {k: distribution(u.get("compute_ms", {}).get(k) for u in utterances)
                                         for k in sorted({k for u in utterances for k in u.get("compute_ms", {})})},
        "pending_blocks_at_eof": distribution(u["counts"].get("pending_at_eof") for u in utterances),
        "unpaced_rtf": ratio(sum(u["unpaced_ms"] for u in unpaced), sum(u["samples"] for u in unpaced) / 16),
    }
    if any("greedy_counts" in u for u in utterances):
        greedy = Counter()
        for u in utterances:
            greedy.update(u.get("greedy_counts", {"D": u["N"]}))
        report.update(coverage={}, greedy_wer=errors(greedy, n),
                      preview_times={k: distribution(w.get(k) for w in words)
                                     for k in ("preview_first_ms", "preview_stable_ms")})
        # A trace may include B-REF work after the last preview. It is not CTC timing.
        report["unpaced_rtf"] = None
    return report


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_dev(argv):
    """Select only after freezing all thresholds. Non-passing checkpoints stay in the report."""
    ap = argparse.ArgumentParser(
        prog="eval_v4.py select-dev",
        description="Only paired complete, paced, officially scored V4-MFA dev splits are eligible. "
                    "Apply each threshold to BOTH splits. Lower pooled WER wins. "
                    "Exact ties prefer lower worst-split P95 visible delay, then candidate name.")
    ap.add_argument("--candidate", action="append", nargs=3, required=True,
                    metavar=("NAME", "CLEAN_JSON", "OTHER_JSON"), help="Repeat per checkpoint")
    ap.add_argument("--max-queue-p95-ms", type=float, required=True)
    ap.add_argument("--max-last-chunk-rate", type=float, required=True, help="Fraction of hypothesis words")
    ap.add_argument("--min-before-eof-rate", type=float, required=True, help="Fraction of ALL reference words")
    ap.add_argument("--max-failure-rate", type=float, required=True, help="Fraction of utterances")
    ap.add_argument("--output", type=Path, required=True, help="New JSON path, including rejected candidates")
    args = ap.parse_args(argv)
    limits = dict(max_queue_p95_ms=args.max_queue_p95_ms, max_last_chunk_rate=args.max_last_chunk_rate,
                  min_before_eof_rate=args.min_before_eof_rate, max_failure_rate=args.max_failure_rate)
    for key, value in limits.items():
        if not math.isfinite(value) or value < 0 or (key.endswith("rate") and value > 1):
            ap.error(f"Invalid {key} {value}")
    reports, eligible, fingerprints = {}, [], {}
    for name, clean, other in args.candidate:
        if name in reports:
            ap.error(f"Duplicate candidate {name}")
        reasons, splits, total, errors_total = [], {}, 0, 0
        for split, path in (("dev-clean", Path(clean)), ("dev-other", Path(other))):
            s = json.loads(path.read_text(encoding="utf-8"))
            if s.get("subset") != split:
                ap.error(f"{path}: expected {split}, got {s.get('subset')}. No test data allowed")
            m, n = SPLITS[split]
            official = s.get("official_wer", {})
            if (s["mode"] != "V4-MFA" or s.get("diagnostic") or not s.get("full_split")
                    or s.get("utterances") != m or s.get("paced_utterances") != m
                    or official.get("reference_words") != n):
                reasons.append(f"{split}: incomplete, unofficial, unpaced or wrong protocol")
                continue
            fp = s["aligned_manifest_sha256"]
            if fingerprints.setdefault(split, fp) != fp:
                ap.error(f"{path}: {split} manifest changed between candidates")
            n_err = sum(official[k] for k in ("substitutions", "deletions", "insertions"))
            total += n
            errors_total += n_err
            values = dict(max_queue_p95_ms=s["block_ms"]["queue"]["p95"],
                          max_last_chunk_rate=s["last_chunk_word_rate"],
                          min_before_eof_rate=s["coverage"].get("correct_before_eof_rate"),
                          max_failure_rate=s["decode_failures"] / m)
            for key, v in values.items():
                if (v is None or not math.isfinite(v) or
                        (v < limits[key] if key.startswith("min") else v > limits[key])):
                    reasons.append(f"{split}: {key} measured {v}")
            delay = s["word_ms"]["visible_ms"]["p95"]
            if delay is None or not math.isfinite(delay):
                reasons.append(f"{split}: missing confirmed-word timing")
            if s.get("backend_fallbacks", 0):
                reasons.append(f"{split}: backend_fallbacks measured {s.get('backend_fallbacks')}")
            splits[split] = {"official": official, "threshold_measurements": values, "visible_p95_ms": delay,
                             "run_id": s["run_id"], "checkpoint_sha256": s.get("checkpoint_sha256"),
                             "config_sha256": s.get("config_sha256"),
                             "source": str(path), "sha256": sha256(path)}
        paired = len(splits) == 2
        for key in ("run_id", "checkpoint_sha256"):
            values = {part[key] for part in splits.values()}
            if paired and (len(values) != 1 or not all(values)):
                reasons.append(f"{key} missing or differs between splits")
        if paired:
            cfgs = {part.get("config_sha256") for part in splits.values()}
            if any(cfgs) and (len(cfgs) != 1 or None in cfgs):
                reasons.append("config_sha256 differs between splits")
        reports[name] = {"splits": splits, "rejected": reasons,
                         "combined_errors": errors_total if paired else None,
                         "combined_N": total if paired else None,
                         "combined_wer_percent": 100 * errors_total / total if paired else None}
        if not reasons:
            eligible.append((errors_total, max(part["visible_p95_ms"] for part in splits.values()), name))
    result = {"thresholds": limits, "candidates": reports,
              "selected": min(eligible)[2] if eligible else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    if not eligible:
        raise SystemExit(f"No eligible development checkpoint. See {args.output}")
    print(f"Selected {result['selected']}. See {args.output}")
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["select-dev"]:
        return select_dev(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, epilog=(
        "For checkpoint selection run 'python online/eval_v4.py select-dev --help'. "
        "A missing replay_paced flag means no wall-clock latency will be claimed."))
    ap.add_argument("--manifest", type=Path, required=True, help="Aligned rows with original target text")
    ap.add_argument("--events", type=Path, nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("V4-MFA", "FULL", "OFF", "B-REF", "CTC"), default="V4-MFA",
                    help="V4-MFA uses deltas. FULL and OFF use only final. CTC and B-REF read v3.1 replays.")
    ap.add_argument("--common-with", type=Path, nargs="+", default=[],
                    help="Other words.jsonl files to intersect by reference key, index and aligned word end")
    ap.add_argument("--paired-with", type=Path, help="Paired WER difference against another utterances.jsonl")
    ap.add_argument("--bootstrap-repeats", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    ap.add_argument("--tokenizer", type=Path, help="Optional local Qwen model for cumulative ID verification")
    ap.add_argument("--diagnostic", action="store_true", help="Count missing recordings as empty hypotheses")
    ap.add_argument("--official-manifest", type=Path)
    ap.add_argument("--score-py", type=Path, help="Original bench-tools/score.py for a verified official WER")
    ap.add_argument("--upstream", type=Path, default=Path(__file__).resolve().parents[1] / "full-test-clean/runtime/Multitask")
    args = ap.parse_args(argv)
    rows = manifest(args.manifest)
    official = args.official_manifest or args.manifest
    inputs = [args.manifest, official, *args.events, *args.common_with]
    official_keys = {uid: uid for uid in rows}
    if args.official_manifest:
        refs = manifest(official)
        if rows.keys() != refs.keys():
            official_keys = {uid: r.get("source_key", uid) for uid, r in rows.items()}
            if len(refs) != len(rows) or set(official_keys.values()) != refs.keys():
                raise ValueError("Official scoring keys differ from evaluation manifest")
        for uid, row in rows.items():
            row["target"] = refs[official_keys[uid]]["target"]
    valid = valid_char
    cleaner = args.upstream / "clean_marks.py"
    if cleaner.is_file():
        valid = runpy.run_path(str(cleaner))["is_valid_char"]
        inputs.append(cleaner)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    traces = merge(args.events, rows)
    utterances, words = [], []
    for uid, row in rows.items():
        trace = traces.get(uid, [])
        if not any(d["type"] == "final" for d in trace):
            if not args.diagnostic:
                raise ValueError(f"{uid}: missing final, use --diagnostic for incomplete scoring")
            trace = []
        u, records = score_one(row, trace, args.mode, valid, tokenizer)
        utterances.append(u)
        words.extend(records)
    report = summarize(utterances, words)
    report.update(mode=args.mode, run_id=next((u["run_id"] for u in utterances if u["run_id"]), None),
                  checkpoint_sha256=next((e["checkpoint_sha256"] for trace in traces.values()
                                          for e in trace if e.get("checkpoint_sha256")), None),
                  diagnostic=args.diagnostic, token_decode_checked=bool(tokenizer and args.mode == "V4-MFA"),
                  aligned_manifest_sha256=sha256(args.manifest),
                  publication={"V4-MFA": "committed delta", "CTC": "revisable preview"}.get(
                      args.mode, "whole sentence at final"),
                  tie_order=["D", "I", "diagonal"])
    subsets = {row.get("subset") for row in rows.values()}
    if len(subsets) == 1:
        subset = subsets.pop()
        report["subset"] = subset
        if subset in SPLITS:
            m, n = SPLITS[subset]
            report["full_split"] = len(rows) == m
            if len(rows) == m and report["wer"]["reference_words"] != n:
                raise ValueError(f"{subset}: cleaned reference count differs from {n}")
    if args.common_with:
        report["common_correct"] = compare(words, args.common_with)
    if args.paired_with:
        inputs.append(args.paired_with)
        report["paired_wer"] = paired_wer(utterances, args.paired_with,
                                         args.bootstrap_repeats, args.bootstrap_seed)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    write_rows(dest / "events.jsonl", (e for uid in rows for e in traces.get(uid, [])))
    write_rows(dest / "words.jsonl", words)
    write_rows(dest / "utterances.jsonl", utterances)
    write_rows(dest / "failures.jsonl", (u for u in utterances if u["errors"] or u["timing_error"]))
    with (dest / "hyp.tsv").open("x", encoding="utf-8", newline="\n") as out:
        for u in utterances:
            out.write(official_keys[u["id"]] + "\t" + " ".join(u["hypothesis"].splitlines()) + "\n")
    if args.mode == "CTC":
        with (dest / "greedy.tsv").open("x", encoding="utf-8", newline="\n") as out:
            for u in utterances:
                out.write(official_keys[u["id"]] + "\t" + " ".join(u.get("ctc_greedy", "").splitlines()) + "\n")
    if args.score_py:
        inputs.extend((args.score_py, args.upstream / "utils/wenet_compute_cer.py"))
        subprocess.run([sys.executable, str(args.score_py), "wer", "--manifest", str(official),
                        "--pred", str(dest / "hyp.tsv"), "--upstream", str(args.upstream),
                        "--wer-char", "1", "--out-dir", str(dest / "official")], check=True)
        clean = json.loads((dest / "official/summary.json").read_text(encoding="utf-8"))["wer"]["clean"]
        for key in ("reference_words", "correct", "substitutions", "deletions", "insertions"):
            if report["wer"][key] != clean[key]:
                raise ValueError(f"Word alignment differs from official {key}, check normalization")
        report["official_wer"] = clean
    report["input_sha256"] = {str(p): sha256(p) for p in set(inputs)}
    with (dest / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output": str(dest), "wer": report["wer"], "decode_failures": report["decode_failures"]}))
    return report


if __name__ == "__main__":
    main()
