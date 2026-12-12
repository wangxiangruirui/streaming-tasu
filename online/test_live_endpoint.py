"""Verify exact continuous-stream endpoint positions and a hard duration cap."""

import unittest

import numpy as np

from live_endpoint import EndpointCut, LiveEndpoint


def pcm(*runs):
    return np.concatenate([np.full(length, level, dtype=np.float32) for length, level in runs])


class LiveEndpointTest(unittest.TestCase):
    def test_silence_endpoint_reports_quiet_onset_and_keeps_later_speech(self):
        policy = LiveEndpoint(1000, vad=True, frame_samples=8, speech_frames=2, silence_frames=3)
        self.assertEqual(policy.push(pcm((16, 0), (24, 0.5), (19, 0))), [])
        # The cut falls in the previous packet. Following audio in this
        # packet already contains the beginning of another utterance.
        cuts = policy.push(pcm((5, 0), (24, 0.5), (24, 0)))
        self.assertEqual(cuts, [
            EndpointCut(40, 64, "vad_silence", True),
            EndpointCut(88, 112, "vad_silence", True),
        ])
        self.assertEqual(policy.push(pcm((40, 0)), is_final=True), [])
        self.assertFalse(policy.emit_eof_final)

    def test_unconfirmed_speech_and_short_pauses_do_not_cut(self):
        policy = LiveEndpoint(1000, vad=True, frame_samples=8, speech_frames=2, silence_frames=3)
        clicks_and_quiet = pcm((8, 0.5), (40, 0))
        self.assertEqual(policy.push(clicks_and_quiet), [])
        self.assertFalse(policy.emit_eof_final)
        self.assertEqual(policy.push(pcm((16, 0.5), (16, 0), (8, 0.5))), [])
        self.assertTrue(policy.emit_eof_final)
        self.assertEqual(policy.push(pcm((24, 0))), [EndpointCut(88, 112, "vad_silence", True)])
        self.assertFalse(policy.emit_eof_final)

    def test_exact_cap_without_vad_handles_multiple_cuts_in_one_packet(self):
        policy = LiveEndpoint(101)
        self.assertEqual(policy.push(pcm((17, 0.5))), [])
        self.assertEqual(policy.push(pcm((289, 0.5))), [
            EndpointCut(101, 101, "max_segment_duration", True),
            EndpointCut(202, 202, "max_segment_duration", True),
            EndpointCut(303, 303, "max_segment_duration", True),
        ])
        self.assertEqual(policy.samples, 306)
        self.assertTrue(policy.emit_eof_final)

    def test_cap_clears_all_silent_segments_without_emitting_transcripts(self):
        policy = LiveEndpoint(31, vad=True, frame_samples=8, speech_frames=2, silence_frames=3)
        self.assertEqual(policy.push(pcm((74, 0)), is_final=True), [
            EndpointCut(31, 31, "max_segment_duration", False),
            EndpointCut(62, 62, "max_segment_duration", False),
        ])
        self.assertFalse(policy.emit_eof_final)
        self.assertEqual(policy.push(pcm((0, 0)), is_final=True), [])
        with self.assertRaisesRegex(ValueError, "already closed"):
            policy.push(pcm((1, 0)))

    def test_duration_cut_preserves_continuous_speech_at_final_tail(self):
        policy = LiveEndpoint(31, vad=True, frame_samples=8, speech_frames=2, silence_frames=3)
        self.assertEqual(policy.push(pcm((33, 0.5)), is_final=True), [
            EndpointCut(31, 31, "max_segment_duration", True),
        ])
        self.assertTrue(policy.emit_eof_final)

    def test_endpoint_decisions_are_identical_after_packet_fragmentation(self):
        options = dict(vad=True, frame_samples=8, speech_frames=3, silence_frames=5)
        wave = pcm((160, 0), (620, 0.15), (260, 0), (520, 0.12), (49, 0))
        whole = LiveEndpoint(301, **options)
        expected = whole.push(wave, is_final=True)
        self.assertEqual({cut.reason for cut in expected}, {"max_segment_duration", "vad_silence"})
        fragmented = LiveEndpoint(301, **options)
        rng = np.random.default_rng(7)
        cuts = []
        position = 0
        while position < len(wave):
            end = position + int(rng.integers(1, 67))
            cuts.extend(fragmented.push(wave[position:end]))
            position = end
        cuts.extend(fragmented.push(wave[:0], is_final=True))
        self.assertEqual(cuts, expected)
        self.assertEqual(fragmented.emit_eof_final, whole.emit_eof_final)


if __name__ == "__main__":
    unittest.main()
