"""Incrementally turn little-endian interleaved PCM into 16 kHz mono audio."""

import math
from functools import lru_cache
from numbers import Integral

import numpy as np


OUTPUT_RATE = 16_000
_PCM_DTYPES = {
    "pcm16le": np.dtype("<i2"),
    "s16le": np.dtype("<i2"),
    "float32le": np.dtype("<f4"),
    "f32le": np.dtype("<f4"),
    "float32": np.dtype("<f4"),
}


@lru_cache(maxsize=8)
def _resampling_filter(sample_rate):
    """Build a Hann-windowed sinc filter for each rational sampling phase."""
    common = math.gcd(sample_rate, OUTPUT_RATE)
    up, down = OUTPUT_RATE // common, sample_rate // common
    cutoff = min(1.0, up / down) * 0.945
    radius = math.ceil(12 / cutoff)
    offsets = np.arange(1 - radius, radius + 1, dtype=np.int64)
    phases = np.arange(up, dtype=np.float64)[:, None] / up
    distance = offsets - phases
    window = 0.5 + 0.5 * np.cos(np.pi * distance / radius)
    taps = cutoff * np.sinc(cutoff * distance) * window
    taps /= taps.sum(axis=1, keepdims=True)
    return up, down, offsets, np.asarray(taps, dtype=np.float32)


class _Resampler:
    def __init__(self, sample_rate):
        self.up, self.down, self.offsets, self.taps = _resampling_filter(sample_rate)
        self.samples = np.empty(0, dtype=np.float32)
        self.first_sample = 0
        self.received = 0
        self.next_output = 0

    def push(self, samples, final):
        if len(samples):
            self.samples = np.concatenate((self.samples, samples)) if len(self.samples) else samples
            self.received += len(samples)

        # Only the real end of the stream can extend its right edge. Packet
        # boundaries preserve both the input history and the exact output phase.
        limit = self.received
        if not final:
            limit = max(0, limit - int(self.offsets[-1]))
        stop = (limit * self.up + self.down - 1) // self.down
        output = np.empty(stop - self.next_output, dtype=np.float32)
        for start in range(self.next_output, stop, 2048):
            end = min(start + 2048, stop)
            positions = np.arange(start, end, dtype=np.int64) * self.down
            centers, phases = np.divmod(positions, self.up)
            indices = centers[:, None] + self.offsets
            indices = np.clip(indices, 0, self.received - 1) - self.first_sample
            filtered = self.samples[indices] * self.taps[phases]
            output[start - self.next_output:end - self.next_output] = filtered.sum(axis=1)
        self.next_output = stop

        if final:
            self.samples = np.empty(0, dtype=np.float32)
            return output
        next_center = stop * self.down // self.up
        keep_from = max(self.first_sample, next_center + int(self.offsets[0]))
        if keep_from > self.first_sample:
            self.samples = self.samples[keep_from - self.first_sample:].copy()
            self.first_sample = keep_from
        return output


class PCMStream:
    """Decode one stream with a fixed input sample rate, channel count and format.

    `push` accepts byte-sized network fragments and returns mono float32 arrays
    suitable for StreamingSession.accept. An empty array means there is not
    enough input yet. Pass is_final=True only at the end of the transport.
    """

    output_sample_rate = OUTPUT_RATE

    def __init__(self, sample_rate, channels=1, sample_format="pcm16le"):
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or not 8_000 <= sample_rate <= 48_000:
            raise ValueError("PCM sample_rate must be an integer from 8000 to 48000")
        if isinstance(channels, bool) or not isinstance(channels, Integral) or channels < 1:
            raise ValueError("PCM channels must be a positive integer")
        if not isinstance(sample_format, str) or sample_format not in _PCM_DTYPES:
            raise ValueError("PCM format must be pcm16le or float32le")
        self.channels = int(channels)
        self.dtype = _PCM_DTYPES[sample_format]
        self.frame_bytes = self.dtype.itemsize * self.channels
        self.resampler = None if sample_rate == OUTPUT_RATE else _Resampler(int(sample_rate))
        self.remainder = b""
        self.closed = False
        self.output_samples = 0

    def push(self, payload=b"", *, is_final=False):
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError("PCM payload must be bytes, bytearray or memoryview")
        if self.closed:
            if is_final and not payload:
                return np.empty(0, dtype=np.float32)
            raise ValueError("PCM stream is already closed")

        data = self.remainder + bytes(payload)
        complete = len(data) - len(data) % self.frame_bytes
        if is_final and complete != len(data):
            raise ValueError("Final PCM packet leaves an incomplete channel frame")
        frames = np.frombuffer(data, dtype=self.dtype, count=complete // self.dtype.itemsize)
        samples = frames.reshape(-1, self.channels).astype(np.float32)
        if self.dtype.kind == "i":
            samples *= 1 / 32768
        elif not np.isfinite(samples).all():
            raise ValueError("Float32 PCM contains a non-finite sample")
        mono = samples[:, 0] if self.channels == 1 else samples.mean(axis=1)
        if self.resampler is not None:
            mono = self.resampler.push(mono, is_final)
        self.remainder = data[complete:]
        self.closed = is_final
        self.output_samples += len(mono)
        return mono


def accept_pcm(converter, session, payload=b"", *, is_final=False, endpoint_sample=None):
    """Convert a transport packet and yield the resulting streaming events.

    Endpoint positions use the session's absolute 16 kHz output sample axis.
    The caller can read converter.output_samples to track how much audio has
    been delivered. The final packet also drains the resampler's pending audio.
    """
    if is_final and converter.closed and not payload and endpoint_sample is None:
        return
    samples = converter.push(payload, is_final=is_final)
    if endpoint_sample is not None:
        yield from session.accept(samples, is_final=is_final, endpoint_sample=endpoint_sample)
    elif len(samples) or is_final:
        yield from session.accept(samples, is_final=is_final)
