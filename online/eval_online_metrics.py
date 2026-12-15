#!/usr/bin/env python3
"""Summarize timing and subtitle stability from online TASU event JSON Lines."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re


SAMPLES_PER_MS = 16
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
EVENTS = {"partial", "eos_probe", "final"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as rows:
        for line_number, line in enumerate(rows, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error


def words(text):
    return WORDS.findall(text.lower().replace("’", "'"))


def quantiles(values):
    values = sorted(values)
    if not values:
        return None

    def at(q):
        rank = q * (len(values) - 1)
        lo, hi = math.floor(rank), math.ceil(rank)
        return values[lo] + (rank - lo) * (values[hi] - values[lo])

    return {"n": len(values), "p50": round(at(.50), 3), "p90": round(at(.90), 3),
            "p95": round(at(.95), 3)}


def append_if_available(values, current, start=0):
    if current is not None and start is not None:
        values.append(current - start)


def samples_ms(samples):
    return None if samples is None else samples / SAMPLES_PER_MS


def longest_shared_prefix(older, newer):
    for index, (before, after) in enumerate(zip(older, newer)):
        if before != after:
            return index
    return min(len(older), len(newer))


def align_to_reference_prefix(reference, hypothesis):
    """Return exact word matches in an edit alignment with a free reference suffix."""
    n, m = len(reference), len(hypothesis)
    costs = [[(j, 0) for j in range(m + 1)]]
    for i in range(1, n + 1):
        old = costs[-1]
        current = [(i, 0)]
        for j in range(1, m + 1):
            same = reference[i - 1] == hypothesis[j - 1]
            current.append(min((old[j][0] + 1, old[j][1]),
                               (current[j - 1][0] + 1, current[j - 1][1]),
                               (old[j - 1][0] + (not same), old[j - 1][1] - same)))
        costs.append(current)

    i = min(range(n + 1), key=lambda k: costs[k][m])
    j = m
    pairs = []
    while i and j:
        same = reference[i - 1] == hypothesis[j - 1]
        if costs[i][j] == (costs[i - 1][j - 1][0] + (not same), costs[i - 1][j - 1][1] - same):
            if same:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif costs[i][j] == (costs[i][j - 1][0] + 1, costs[i][j - 1][1]):
            j -= 1
        else:
            i -= 1
    return pairs[::-1]


def load_annotations(path):
    result = {}
    for record in read_jsonl(path):
        uid = record.get("utterance_id") or record.get("id") or record.get("key")
        entries = record.get("words")
        if not uid or uid in result or entries is None:
            raise ValueError(f"Expected a unique utterance ID and word timing list in {path}: {uid}")
        normalized = []
        for text, start, end in entries:
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
                raise ValueError(f"Invalid word interval for {uid}: {start}, {end}")
            normalized.extend((token, end) for token in words(text))
        result[uid] = (normalized, record.get("num_samples"))
    return result


def event_paced(events, replay):
    flags = {event["replay_paced"] for event in events if "replay_paced" in event}
    if any(type(flag) is not bool for flag in flags) or len(flags) > 1:
        raise ValueError("A session must use one boolean replay_paced setting")
    recorded = next(iter(flags), None)
    explicit = None if replay == "auto" else replay == "paced"
    if recorded is not None and explicit is not None and recorded != explicit:
        raise ValueError("Replay override contradicts recorded pacing")
    return explicit if explicit is not None else recorded


def score(events, annotations, replay="auto", max_sample_diff=0):
    utterances = defaultdict(list)
    for event in events:
        if event.get("type") in EVENTS:
            utterances[event["id"]].append(event)
    timing = defaultdict(list)
    counts = defaultdict(int)
    for uid, turns in utterances.items():
        paced = event_paced(turns, replay)
        counts["paced_utterances" if paced else "unpaced_utterances" if paced is False
               else "unknown_pacing_utterances"] += 1
        first_nonempty = True
        first_matched = True
        closed = set()
        states = {}
        erasures = defaultdict(int)
        finalized_words = []
        previous_revision = -1
        previous_received = -1
        timed_packets = set()

        annotation, expected_samples = annotations.get(uid, ([], None))
        eof_events = [e for e in turns if e["type"] == "final" and e.get("reason") == "audio_eos"]
        observed_samples = eof_events[-1].get("audio_samples") if eof_events else None
        if expected_samples is not None and observed_samples is not None:
            sample_diff = abs(expected_samples - observed_samples)
            if sample_diff > max_sample_diff:
                annotation = []
                counts["annotation_sample_mismatches"] += 1
            elif sample_diff > 0:
                counts["annotation_sample_tolerance_matches"] += 1
        if annotation:
            counts["aligned_utterances"] += 1
        ref, word_ends = zip(*annotation) if annotation else ((), ())
        if ref:
            counts["aligned_reference_words"] += len(ref)
        seen_preview_words = set()
        seen_stable_words = set()
        last_preview_hyp = None
        last_stable_hyp = None

        for event in turns:
            kind = event["type"]
            revision = event.get("revision")
            if revision is not None:
                if revision <= previous_revision:
                    raise ValueError(f"{uid}: revisions must increase strictly")
                previous_revision = revision
            audio_samples = event.get("audio_samples")
            received_samples = event.get("received_audio_samples")
            if received_samples is not None:
                if received_samples < previous_received:
                    raise ValueError(f"{uid}: received audio sample counts must be nondecreasing")
                previous_received = received_samples
            consumed_ms = samples_ms(audio_samples)
            observed_ms = samples_ms(received_samples) if received_samples is not None else consumed_ms
            ready_ms = samples_ms(event["ready_audio_samples"]) if "ready_audio_samples" in event else observed_ms
            elapsed = event.get("elapsed_ms")
            segment = event.get("segment", 0)

            packet = event.get("packet_id")
            if packet is not None and packet not in timed_packets and event.get("packet_encode_ms") is not None:
                timed_packets.add(packet)
                timing["packet_encode_ms"].append(event["packet_encode_ms"])

            if kind == "eos_probe":
                counts["endpoint_probes"] += 1
                append_if_available(timing["probe_compute_ms"], event.get("probe_compute_ms"))
                if event.get("endpoint_candidate") is True:
                    counts["positive_endpoint_probes"] += 1
                    if word_ends and observed_ms is not None:
                        counts["aligned_positive_endpoint_probes"] += 1
                        counts["positive_probes_before_reference_end"] += int(observed_ms < max(word_ends))
                continue

            text = event["text"]
            hyp = words(text)
            old = states.get(segment)
            if segment in closed:
                raise ValueError(f"{uid}: received {kind} after segment {segment} finalized")
            if old:
                removed = len(old) - longest_shared_prefix(old, hyp)
                counts["revision_opportunities"] += 1
                counts["revisions_erasing_words"] += int(removed > 0)
                counts["erased_words"] += removed
                erasures[segment] += removed
            states[segment] = hyp

            if kind == "partial":
                counts["partial_events"] += 1
                if "stable_revoked_words" in event:
                    counts["partials_with_stable_text_tracking"] += 1
                    counts["stable_revoked_words"] += event["stable_revoked_words"]
                append_if_available(timing["block_compute_ms"], event.get("block_compute_ms"))
                append_if_available(timing["packet_received_to_visible_ms"], elapsed,
                                    event.get("packet_received_elapsed_ms"))
                if paced:
                    append_if_available(timing["audio_ready_to_visible_ms"], elapsed, ready_ms)

                if first_nonempty and text.strip():
                    first_nonempty = False
                    counts["utterances_with_nonempty_partial"] += 1
                    append_if_available(timing["first_partial_session_elapsed_ms"], elapsed)
                    append_if_available(timing["first_partial_audio_consumed_ms"], consumed_ms)
                    if paced:
                        append_if_available(timing["first_partial_audio_ready_to_visible_ms"], elapsed, ready_ms)

                if ref and hyp and hyp != last_preview_hyp:
                    last_preview_hyp = hyp
                    preview_matches = align_to_reference_prefix(ref, finalized_words + hyp)
                    if first_matched:
                        match = next((i for i, j in preview_matches if j >= len(finalized_words)), None)
                        if match is not None:
                            first_matched = False
                            end = word_ends[match]
                            append_if_available(timing["first_matched_word_audio_consumed_minus_reference_end_ms"],
                                                consumed_ms, end)
                            if paced:
                                append_if_available(timing["first_matched_word_visible_minus_reference_end_ms"],
                                                    elapsed, end)
                    for i, j in preview_matches:
                        if j >= len(finalized_words) and i not in seen_preview_words:
                            seen_preview_words.add(i)
                            counts["preview_matched_words"] += 1
                            end = word_ends[i]
                            append_if_available(timing["preview_word_audio_ready_minus_reference_end_ms"],
                                                ready_ms, end)
                            if paced:
                                append_if_available(timing["preview_word_visible_minus_reference_end_ms"],
                                                    elapsed, end)

                if ref and "stable_text" in event:
                    stable_hyp = words(event["stable_text"])
                    if stable_hyp and stable_hyp != last_stable_hyp:
                        last_stable_hyp = stable_hyp
                        stable_matches = align_to_reference_prefix(ref, finalized_words + stable_hyp)
                        for i, j in stable_matches:
                            if j >= len(finalized_words) and i not in seen_stable_words:
                                seen_stable_words.add(i)
                                counts["stable_matched_words"] += 1
                                end = word_ends[i]
                                append_if_available(timing["stable_word_audio_ready_minus_reference_end_ms"],
                                                    ready_ms, end)
                                if paced:
                                    append_if_available(timing["stable_word_visible_minus_reference_end_ms"],
                                                        elapsed, end)

            if kind == "final":
                counts["final_events"] += 1
                counts["final_words"] += len(hyp)
                counts["finalized_segment_erased_words"] += erasures[segment]
                closed.add(segment)
                finalized_words.extend(hyp)
                last_preview_hyp = None
                last_stable_hyp = None
                for stage in ("final_decode_ms", "prepare_prompt_ms", "generate_ms", "rerank_ms"):
                    append_if_available(timing[stage], event.get(stage))
                reason = event.get("reason")
                if reason == "audio_eos":
                    counts["audio_eos_finals"] += 1
                    append_if_available(timing["audio_eof_received_to_final_ms"], elapsed,
                                        event.get("audio_eof_elapsed_ms"))
                    if paced:
                        append_if_available(timing["audio_clock_end_to_final_ms"], elapsed, observed_ms)
                        if word_ends:
                            append_if_available(timing["last_reference_word_end_to_final_ms"], elapsed, max(word_ends))
                elif reason in ("external_endpoint", "vad_silence", "max_segment_duration"):
                    counts[f"{reason}_finals"] += 1
                    append_if_available(timing[f"{reason}_received_to_final_ms"], elapsed,
                                        event.get("packet_received_elapsed_ms"))
                    if paced:
                        boundary = samples_ms(event.get("cut_audio_samples"))
                        append_if_available(timing[f"{reason}_audio_clock_to_final_ms"], elapsed, boundary)
                elif reason == "model_eos":
                    counts["model_endpoint_finals"] += 1
                    cut_ms = samples_ms(event.get("cut_audio_samples", audio_samples))
                    if word_ends and cut_ms is not None:
                        counts["adjudicated_model_cuts"] += 1
                        remaining = max(word_ends) - cut_ms
                        if remaining > 0:
                            counts["premature_model_cuts"] += 1
                            timing["premature_cut_lead_ms"].append(remaining)

        counts["utterances_with_final"] += int(bool(closed))
        counts["unfinished_segments"] += len(set(states) - closed)

    def fraction(numerator, denominator):
        return counts[numerator] / counts[denominator] if counts[denominator] else None

    def summaries(*names):
        return {key: quantiles(timing[key]) for key in names}

    return {
        "utterances": len(utterances),
        "coverage": {key: counts[key] for key in (
            "paced_utterances", "unpaced_utterances", "unknown_pacing_utterances",
            "utterances_with_nonempty_partial", "utterances_with_final", "unfinished_segments",
            "partial_events", "final_events", "audio_eos_finals", "aligned_utterances",
            "annotation_sample_mismatches", "annotation_sample_tolerance_matches")},
        "max_sample_diff": max_sample_diff,
        "first_nonempty_partial": summaries(
            "first_partial_session_elapsed_ms", "first_partial_audio_consumed_ms",
            "first_partial_audio_ready_to_visible_ms"),
        "first_reference_matched_word": summaries(
            "first_matched_word_audio_consumed_minus_reference_end_ms",
            "first_matched_word_visible_minus_reference_end_ms"),
        "partial_blocks": summaries(
            "block_compute_ms", "packet_encode_ms", "packet_received_to_visible_ms", "audio_ready_to_visible_ms"),
        "stability": {
            "erased_words": counts["erased_words"],
            "finalized_segment_erased_words": counts["finalized_segment_erased_words"],
            "final_words": counts["final_words"],
            "normalized_erasure": fraction("finalized_segment_erased_words", "final_words"),
            "revision_opportunities": counts["revision_opportunities"],
            "revisions_erasing_words": counts["revisions_erasing_words"],
            "revision_erasure_rate": fraction("revisions_erasing_words", "revision_opportunities"),
            "stable_revoked_words": counts["stable_revoked_words"] if counts["partials_with_stable_text_tracking"] else None,
        },
        "word_latency": {
            "aligned_reference_words": counts["aligned_reference_words"],
            "preview_matched_words": counts["preview_matched_words"],
            "preview_word_coverage": fraction("preview_matched_words", "aligned_reference_words"),
            "stable_matched_words": counts["stable_matched_words"],
            "stable_word_coverage": fraction("stable_matched_words", "aligned_reference_words"),
            **summaries(
                "preview_word_audio_ready_minus_reference_end_ms",
                "preview_word_visible_minus_reference_end_ms",
                "stable_word_audio_ready_minus_reference_end_ms",
                "stable_word_visible_minus_reference_end_ms",
            ),
        },
        "finalization": summaries(
            "audio_eof_received_to_final_ms", "audio_clock_end_to_final_ms",
            "last_reference_word_end_to_final_ms", "external_endpoint_received_to_final_ms",
            "external_endpoint_audio_clock_to_final_ms",
            "vad_silence_received_to_final_ms", "max_segment_duration_received_to_final_ms",
            "final_decode_ms", "prepare_prompt_ms", "generate_ms", "rerank_ms"),
        "endpoint": {
            **{key: counts[key] for key in (
                "endpoint_probes", "positive_endpoint_probes", "aligned_positive_endpoint_probes",
                "positive_probes_before_reference_end", "model_endpoint_finals", "external_endpoint_finals",
                "vad_silence_finals", "max_segment_duration_finals",
                "adjudicated_model_cuts", "premature_model_cuts")},
            "premature_model_cut_rate": fraction("premature_model_cuts", "adjudicated_model_cuts"),
            "positive_probe_before_reference_end_rate": fraction(
                "positive_probes_before_reference_end", "aligned_positive_endpoint_probes"),
            **summaries("probe_compute_ms", "premature_cut_lead_ms"),
        },
        "definitions": {
            "normalized_erasure": "For finalized segments, sum the previous visible words beyond the longest common prefix at each update and divide by the number of final words.",
            "premature_model_cut_rate": "Fraction of adjudicated model-triggered cuts before the last aligned word end of the reference utterance.",
            "positive_probe_before_reference_end_rate": "Fraction of aligned positive endpoint probes while words remain in the reference utterance. Probes are scored as hypothetical decisions.",
            "audio_ready": "Scheduled audio clock in paced replay. Use ready_audio_samples when present, otherwise use the audio sample count received at the event.",
            "missing_metrics": "Null for stages with zero eligible observations. Sample counts accompany latency quantiles.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, help="Optional word-alignment JSON Lines")
    parser.add_argument("--replay", choices=("auto", "paced", "unpaced"), default="auto")
    parser.add_argument("--max-sample-diff", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_sample_diff < 0:
        parser.error("--max-sample-diff must be >= 0")
    annotations = load_annotations(args.annotations) if args.annotations else {}
    result = score(read_jsonl(args.events), annotations, args.replay, max_sample_diff=args.max_sample_diff)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
