#!/usr/bin/env python3
"""Measure online last-subword latency with the frozen v3 CTC scoring convention."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

from eval_online_metrics import event_paced, quantiles, read_jsonl


SAMPLES_PER_MS = 16
REMOVED = re.compile(r"[^A-Z ]")
TIMINGS = ("last_piece_audio_ms", "last_piece_visible_ms", "last_piece_simulated_visible_ms")


def normalize(text):
    return REMOVED.sub("", text.upper().replace("-", " ").replace("/", " ")).split()


def match_pairs(reference, hypothesis):
    """Align the full utterance; ties prefer diagonal, deletion, then insertion."""
    if reference == hypothesis:
        return [(i, i) for i in range(len(reference))]
    costs = [list(range(len(hypothesis) + 1))]
    operations = [[2] * (len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        previous = costs[-1]
        current = [i]
        row = [1]
        for j, hyp in enumerate(hypothesis, 1):
            cost, op = min((previous[j - 1] + (ref != hyp), 0),
                           (previous[j] + 1, 1), (current[j - 1] + 1, 2))
            current.append(cost)
            row.append(op)
        costs.append(current)
        operations.append(row)

    i, j = len(reference), len(hypothesis)
    pairs = []
    while i or j:
        op = operations[i][j]
        if op == 0:
            if reference[i - 1] == hypothesis[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def greedy_words(blocks, tokens, paced, uid):
    """Remove repeated frame IDs and split pieces at the SentencePiece boundary."""
    previous = None
    current = ""
    words = []
    times = []
    word_time = None
    frames = 0
    for event in blocks:
        ids = event["ctc_frame_token_ids"]
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < len(tokens) for i in ids):
            raise ValueError(f"{uid}: invalid committed CTC frame IDs")
        frames += len(ids)
        if event.get("frames", frames) != frames:
            raise ValueError(f"{uid}: incremental IDs do not cover the committed frames")
        ready = event.get("ready_audio_samples")
        if ready is not None and (type(ready) is not int or ready < 0):
            raise ValueError(f"{uid}: invalid ready_audio_samples")
        timestamp = (None if ready is None else ready / SAMPLES_PER_MS,
                     event.get("elapsed_ms") if paced else None,
                     event.get("simulated_visible_elapsed_ms"))
        for token in ids:
            if token != previous and token not in (0, 1, 2):
                piece = tokens[token]
                if piece.startswith("▁"):
                    if current:
                        normalized = normalize(current)
                        words.extend(normalized)
                        times.extend([word_time] * len(normalized))
                    current = piece[1:]
                else:
                    current += piece
                word_time = timestamp
            previous = token
    if current:
        normalized = normalize(current)
        words.extend(normalized)
        times.extend([word_time] * len(normalized))
    return words, times, frames


def index_records(path, field_names):
    index = {}
    for record in read_jsonl(path):
        uid = next((record.get(key) for key in field_names if record.get(key)), None)
        if not uid or uid in index:
            raise ValueError(f"{path}: missing or duplicate utterance ID {uid!r}")
        index[uid] = record
    return index


def score(events, annotations, tokens, expected=None, replay="auto", max_sample_diff=0):
    sessions = defaultdict(list)
    for event in events:
        if event.get("type") in ("partial", "final"):
            sessions[event["id"]].append(event)
    ids = tuple(sessions) if expected is None else tuple(expected)
    counters = defaultdict(Counter)
    values = defaultdict(lambda: defaultdict(list))
    for uid in ids:
        annotation = annotations.get(uid, {})
        subtitle_events = sessions.get(uid, [])
        subset = annotation.get("subset", "unknown")
        groups = ("all", subset)
        counts = Counter(utterances=1, traced_utterances=int(bool(subtitle_events)))
        word_intervals = annotation.get("words", [])
        if word_intervals:
            counts["annotated_utterances"] += 1
        elif annotation:
            counts["empty_alignments"] += 1
        else:
            counts["missing_alignments"] += 1
        if word_intervals and subtitle_events:
            score_utterance(uid, subtitle_events, annotation, tokens, replay, counts, values, groups,
                            max_sample_diff=max_sample_diff)
        for group in groups:
            counters[group].update(counts)

    fields = ("utterances", "traced_utterances", "annotated_utterances", "empty_alignments",
              "missing_alignments", "segmented_utterances", "unfinished_utterances",
              "annotation_sample_mismatches", "annotation_sample_tolerance_matches", "missing_token_traces", "evaluated_utterances",
              "audio_length_verified_utterances", "paced_evaluated_utterances", "reference_words",
              "matched_words", "ctc_frames")
    def summary(group):
        totals = counters[group]
        reference = totals["reference_words"]
        return {
            "coverage": {key: totals[key] for key in fields},
            "reference_word_match_rate": totals["matched_words"] / reference if reference else None,
            **{key: quantiles(values[group][key]) for key in TIMINGS},
        }

    return {
        **summary("all"),
        "max_sample_diff": max_sample_diff,
        "subsets": {group: summary(group) for group in sorted(counters) if group != "all"},
        "unexpected_trace_ids": sorted(set(sessions).difference(ids)),
        "definitions": {
            "last_piece_audio_ms": "Scheduled audio samples required by the CTC block carrying the last subword, minus the aligned reference word end.",
            "last_piece_visible_ms": "Acoustic partial event elapsed time in paced replay, minus the aligned reference word end.",
            "last_piece_simulated_visible_ms": "Explicitly provided simulated partial event time, minus the aligned reference word end.",
            "word_matching": "v3 CTC greedy collapse, SentencePiece word boundaries, English normalization and whole-utterance minimum-edit alignment. Latencies use exact reference-word matches.",
        },
    }


def score_utterance(uid, events, annotation, tokens, replay, counts, values, groups, max_sample_diff=0):
    if any(event.get("segment", 0) for event in events) or any(
        event["type"] == "final" and event.get("reason") != "audio_eos" for event in events
    ):
        counts["segmented_utterances"] += 1
        return
    finals = [event for event in events if event["type"] == "final"]
    if not finals:
        counts["unfinished_utterances"] += 1
        return
    if len(finals) != 1 or events[-1] is not finals[0]:
        raise ValueError(f"{uid}: expected one terminal audio_eos event")
    total_samples = finals[0].get("audio_samples")
    annotation_samples = annotation.get("num_samples")
    if total_samples is not None and annotation_samples is not None:
        sample_diff = abs(total_samples - annotation_samples)
        if sample_diff > max_sample_diff:
            counts["annotation_sample_mismatches"] += 1
            return
        if sample_diff > 0:
            counts["annotation_sample_tolerance_matches"] += 1
        counts["audio_length_verified_utterances"] += 1
    blocks = events[:-1]
    if any("ctc_frame_token_ids" not in event for event in blocks) or (
        not blocks and finals[0].get("frames") != 0
    ):
        counts["missing_token_traces"] += 1
        return

    paced = event_paced(events, replay)
    hypothesis, timestamps, frames = greedy_words(blocks, tokens, paced, uid)
    if finals[0].get("frames", frames) != frames:
        raise ValueError(f"{uid}: final frame count differs from the token trace")

    reference = []
    ends = []
    for source_word, start, end in annotation["words"]:
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError(f"{uid}: invalid reference word interval {start}–{end}")
        normalized = normalize(source_word)
        reference.extend(normalized)
        ends.extend([end] * len(normalized))
    matches = match_pairs(reference, hypothesis)
    for i, j in matches:
        for metric, timestamp in zip(TIMINGS, timestamps[j]):
            if timestamp is not None:
                for group in groups:
                    values[group][metric].append(timestamp - ends[i])
    counts["evaluated_utterances"] += 1
    counts["paced_evaluated_utterances"] += int(bool(paced))
    counts["reference_words"] += len(reference)
    counts["matched_words"] += len(matches)
    counts["ctc_frames"] += frames


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", nargs="+", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Expected utterance IDs for coverage")
    parser.add_argument("--replay", choices=("auto", "paced", "unpaced"), default="auto")
    parser.add_argument("--max-sample-diff", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_sample_diff < 0:
        parser.error("--max-sample-diff must be >= 0")
    annotations = index_records(args.annotations, ("utterance_id", "id", "key"))
    tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
    if not isinstance(tokens, list) or not tokens or not all(isinstance(token, str) for token in tokens):
        raise ValueError("tokens.json must be the ordered SenseVoice vocabulary")
    expected = index_records(args.manifest, ("key", "utterance_id", "id")) if args.manifest else None
    events = (event for path in args.events for event in read_jsonl(path))
    result = score(events, annotations, tokens, expected, args.replay, max_sample_diff=args.max_sample_diff)
    paths = [*args.events, args.annotations, args.tokens]
    if args.manifest:
        paths.append(args.manifest)
    result["input_sha256"] = {str(path): digest(path) for path in paths}
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
