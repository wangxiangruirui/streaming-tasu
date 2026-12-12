"""Exercise subtitle stability and timestamped cuts without loading the NPU model."""

import ast
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ctc_stream import PosteriorStream
from live_endpoint import LiveEndpoint
from subtitles import PartialTranscript


def load_session_class():
    # Only the acoustic forward is stubbed. Run the actual segmentation and event code.
    source = Path(__file__).with_name("streaming_tasu.py")
    parsed = ast.parse(source.read_text(encoding="utf-8"))
    session = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "StreamingSession")
    consume = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "consume_live_samples")
    for method in session.body:
        if isinstance(method, ast.FunctionDef):
            method.decorator_list.clear()
    scope = dict(np=np, time=time, PosteriorStream=PosteriorStream, PartialTranscript=PartialTranscript, STRIDE=960)
    exec(compile(ast.Module(body=[session, consume], type_ignores=[]), str(source), "exec"), scope)
    return scope["StreamingSession"], scope["consume_live_samples"]


StreamingSession, consume_live_samples = load_session_class()


class MockSession(StreamingSession):
    def _encode(self, pcm, final):
        values = np.concatenate((self.features, pcm)).astype(int)
        self.features = values[-1:] if len(values) and not final else np.empty(0)
        committed = values if final else values[:-1]
        logp = np.full((len(committed), 7), -20.0, dtype=np.float32)
        logp[np.arange(len(committed)), committed] = 0.0
        return logp


def session(endpoint="audio-eos", final=None):
    return MockSession(
        SimpleNamespace(init_state=lambda *args, **kwargs: None),
        SimpleNamespace(new_state=lambda: np.empty(0)),
        SimpleNamespace(pieces=range(7), decode=lambda ids: " ".join(str(i) for i in ids)),
        "cpu", SimpleNamespace(chunk=2, right=1, blank_probability=.9, pace=False, endpoint=endpoint,
                               minimum_blank_frames=2, eos_threshold=.6, probe_stride_frames=0), final,
    )


class SessionTest(unittest.TestCase):
    def test_keeps_tail_when_endpoint_matches_current_packet(self):
        stream = session()
        list(stream.accept([3, 0]))
        events = list(stream.accept([0, 4, 5], endpoint_sample=3, is_final=True))
        finals = [event for event in events if event["type"] == "final"]
        self.assertEqual([(e["text"], e["cut_audio_samples"]) for e in finals], [("3", 3), ("4 5", 5)])
        self.assertEqual(finals[0]["received_audio_samples"], 5)
        self.assertEqual(finals[1]["audio_eof_elapsed_ms"], finals[0]["packet_received_elapsed_ms"])

    def test_replays_tail_when_endpoint_arrives_late(self):
        stream = session()
        list(stream.accept([3, 0, 4, 5]))
        events = list(stream.accept([0, 6], endpoint_sample=2))
        final = next(event for event in events if event["type"] == "final")
        self.assertEqual((final["text"], final["audio_samples"], final["received_audio_samples"]), ("3", 2, 6))
        (final,) = [event for event in stream.accept([], is_final=True) if event["type"] == "final"]
        self.assertEqual((final["text"], final["segment_start_sample"]), ("4 5 6", 2))

    def test_qwen_eos_is_diagnostic_and_debounced(self):
        calls = []
        final = SimpleNamespace(endpoint_probabilities=lambda *args: calls.append(args) or {"eos_probability": .99})
        stream = session("probe", final)
        events = list(stream.accept([3, 0, 0, 0])) + list(stream.accept([0, 0, 0]))
        self.assertEqual([e["type"] for e in events if e["type"] != "partial"], ["eos_probe"])
        self.assertEqual(len(calls), 1)
        events = list(stream.accept([4, 0, 0, 0]))
        self.assertEqual(len([e for e in events if e["type"] == "eos_probe"]), 1)
        self.assertEqual(stream.segment, 0)

    def test_pure_blank_skips_language_model(self):
        (final,) = [event for event in session(final=object()).accept([0, 0], is_final=True) if event["type"] == "final"]
        self.assertEqual((final["text"], final["source"]), ("", "ctc_blank_gate"))

    def test_late_vad_cut_keeps_next_speech_in_the_same_packet(self):
        stream = session()
        policy = LiveEndpoint(30, vad=True, frame_samples=2, speech_frames=1, silence_frames=2)
        list(consume_live_samples(stream, policy, np.array([3, 3, 0, 0], dtype=np.float32)))
        events = list(consume_live_samples(stream, policy, np.array([0, 0, 4, 5], dtype=np.float32), is_final=True))
        finals = [event for event in events if event["type"] == "final"]
        self.assertEqual([(e["reason"], e["cut_audio_samples"], e["text"]) for e in finals],
                         [("vad_silence", 2, "3"), ("audio_eos", 8, "4 5")])
        self.assertEqual((stream.samples, policy.samples), (8, 8))

    def test_duration_caps_bound_active_posterior_even_with_one_large_packet(self):
        stream = session()
        policy = LiveEndpoint(3)
        events = list(consume_live_samples(stream, policy, np.array([3, 4, 5, 6, 4, 5, 3], dtype=np.float32)))
        finals = [event for event in events if event["type"] == "final"]
        self.assertEqual([(e["reason"], e["cut_audio_samples"], e["text"]) for e in finals],
                         [("max_segment_duration", 3, "3 4 5"), ("max_segment_duration", 6, "6 4 5")])
        self.assertEqual(sum(len(part) for part in stream.audio), 1)

    def test_wait_more_likely_than_eos_does_not_mark_endpoint_probe_positive(self):
        decoder = SimpleNamespace(endpoint_probabilities=lambda *args: {"eos_probability": .4, "wait_probability": .6})
        stream = session("probe", decoder)
        stream.args.eos_threshold = .35
        events = list(stream.accept([3, 0, 0, 0]))
        (probe,) = [e for e in events if e["type"] == "eos_probe"]
        self.assertFalse(probe["endpoint_candidate"])

    def test_latency_trace_records_new_greedy_frames_and_preserves_the_draft(self):
        stream = session()
        stream.args.ctc_timing_trace = True
        events = list(stream.accept([3, 3, 0, 4], is_final=True))
        self.assertEqual([e["ctc_frame_token_ids"] for e in events if e["type"] == "partial"], [[3, 3], [0, 4]])
        self.assertEqual(events[-1]["ctc_greedy"], "3 4")
        self.assertEqual(events[-1]["preview"], "3 4")

    def test_stability_excludes_unfinished_last_word_and_reports_revision(self):
        text = PartialTranscript()
        self.assertEqual(text.update(["the qui", "the quirk"])["stable_text"], "")
        self.assertEqual(text.update(["the quick", "the quiet"])["stable_text"], "the")
        event = text.update(["a quick fox", "a quiet fox"])
        self.assertEqual((event["stable_revoked_words"], event["stable_text"], event["unstable_text"]), (1, "", "a quick fox"))


if __name__ == "__main__":
    unittest.main()
