"""Verify binary packet decoding, resampler continuity and final delivery."""

import unittest

import numpy as np

from pcm_stream import PCMStream, accept_pcm


class PCMStreamTest(unittest.TestCase):
    def test_pcm16_normalizes_and_mixes_channels_across_byte_boundaries(self):
        values = np.array([[-32768, 0], [16384, 16384], [32767, -32768]], dtype="<i2")
        audio = values.tobytes()
        stream = PCMStream(16_000, 2, "pcm16le")
        pieces = [stream.push(audio[i:i + 1]) for i in range(len(audio))]
        pieces.append(stream.push(is_final=True))
        actual = np.concatenate(pieces)
        np.testing.assert_array_equal(actual, [-0.5, 0.5, -1 / 65536])
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(stream.output_samples, 3)

    def test_nonintegral_resampling_is_bit_identical_for_fragmented_packets(self):
        rng = np.random.default_rng(11)
        wave = rng.uniform(-0.9, 0.9, (5379, 2)).astype("<f4")
        payload = wave.tobytes()
        for rate in (8_000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 44_117, 48_000):
            with self.subTest(sample_rate=rate):
                stream = PCMStream(rate, 2, "float32le")
                cursor = 0
                pieces = []
                while cursor < len(payload):
                    step = int(rng.integers(1, 902))
                    pieces.append(stream.push(memoryview(payload)[cursor:cursor + step]))
                    cursor += step
                pieces.append(stream.push(is_final=True))
                actual = np.concatenate(pieces)
                reference = PCMStream(rate, 2, "float32le").push(payload, is_final=True)
                self.assertEqual(actual.shape, ((len(wave) * 16_000 + rate - 1) // rate,))
                np.testing.assert_array_equal(actual.view(np.uint32), reference.view(np.uint32))

    def test_downsample_preserves_passband_and_rejects_alias(self):
        expected = np.sin(2 * np.pi * 1000 * np.arange(8000) / 16_000)
        for rate in (44_100, 48_000):
            with self.subTest(sample_rate=rate):
                positions = np.arange(rate // 2) / rate
                low = np.sin(2 * np.pi * 1000 * positions).astype("<f4")
                high = np.sin(2 * np.pi * 12000 * positions).astype("<f4")
                passband = PCMStream(rate, 1, "float32le").push(low.tobytes(), is_final=True)
                stopband = PCMStream(rate, 1, "float32le").push(high.tobytes(), is_final=True)
                self.assertLess(np.max(np.abs(passband[64:-64] - expected[64:-64])), 0.001)
                self.assertLess(np.max(np.abs(stopband[64:-64])), 0.001)

    def test_final_drains_short_stream_and_rejects_truncated_frame(self):
        stream = PCMStream(8000)
        self.assertEqual(len(stream.push(b"\x00")), 0)
        with self.assertRaisesRegex(ValueError, "incomplete channel frame"):
            stream.push(is_final=True)
        np.testing.assert_allclose(stream.push(b"\x40", is_final=True), [0.5, 0.5], atol=1e-7, rtol=0)
        self.assertEqual(len(stream.push(is_final=True)), 0)
        with self.assertRaisesRegex(ValueError, "already closed"):
            stream.push(b"\x00\x00")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            PCMStream(16_000, 1, "f32le").push(np.array([np.nan], dtype="<f4").tobytes())

    def test_transport_delivers_final_tail_and_absolute_endpoint(self):
        class Session:
            def accept(self, pcm, *, is_final=False, endpoint_sample=None):
                yield (len(pcm), is_final, endpoint_sample)

        session = Session()
        stream = PCMStream(8000)
        self.assertEqual(list(accept_pcm(stream, session, b"\x00" * 32)), [(6, False, None)])
        self.assertEqual(list(accept_pcm(stream, session, endpoint_sample=4)), [(0, False, 4)])
        self.assertEqual(list(accept_pcm(stream, session, is_final=True)), [(26, True, None)])
        self.assertEqual(list(accept_pcm(stream, session, is_final=True)), [])


if __name__ == "__main__":
    unittest.main()
