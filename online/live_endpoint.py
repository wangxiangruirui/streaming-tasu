"""Energy endpoints and hard duration limits on a continuous 16 kHz PCM stream."""

import math
from numbers import Integral
from typing import NamedTuple

import numpy as np


class EndpointCut(NamedTuple):
    sample: int
    detected_sample: int
    reason: str
    emit_final: bool


class LiveEndpoint:
    """Track endpoint decisions independently of transport packet boundaries.

    Positions are absolute 16 kHz sample counts. A silence cut marks the
    start of a qualifying quiet run and is detected later in that run.
    The caller keeps the audio at and after the cut for the next segment.
    """

    def __init__(
        self, max_segment_samples, *, vad=False, frame_samples=320,
        speech_threshold_dbfs=-42.0, speech_frames=3, silence_frames=25,
    ):
        for name, value in (
            ("max_segment_samples", max_segment_samples), ("frame_samples", frame_samples),
            ("speech_frames", speech_frames), ("silence_frames", silence_frames),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(speech_threshold_dbfs) or not -120 <= speech_threshold_dbfs <= 0:
            raise ValueError("speech_threshold_dbfs must be between -120 and 0")
        self.vad = vad
        self.max_segment_samples = int(max_segment_samples)
        self.frame_samples = int(frame_samples)
        self.min_voiced_samples = int(speech_frames) * self.frame_samples
        self.min_quiet_samples = int(silence_frames) * self.frame_samples
        self.speech_power = 10 ** (speech_threshold_dbfs / 10)
        self.samples = 0
        self.segment_start_sample = 0
        self.closed = False
        self._frame = np.empty(self.frame_samples, dtype=np.float32) if vad else None
        self._fill = 0
        self._voiced = 0
        self._quiet = 0
        self._has_speech = False

    @property
    def emit_eof_final(self):
        return self.samples > self.segment_start_sample and (not self.vad or self._has_speech)

    def _cut(self, sample, reason, emit_final):
        event = EndpointCut(sample, self.samples, reason, emit_final)
        self.segment_start_sample = sample
        self._has_speech = False
        return event

    def _finish_frame(self):
        if not self._fill:
            return None
        frame = self._frame[:self._fill]
        length = self._fill
        self._fill = 0
        if np.dot(frame, frame) >= self.speech_power * length:
            self._quiet = 0
            self._voiced = min(self._voiced + length, self.min_voiced_samples)
            if self._voiced == self.min_voiced_samples:
                self._has_speech = True
        else:
            self._voiced = 0
            self._quiet += length
            if self._has_speech and self._quiet >= self.min_quiet_samples:
                return self._cut(self.samples - self._quiet, "vad_silence", True)
        return None

    def push(self, pcm, *, is_final=False):
        """Return all cuts detected in this packet, in detection order."""
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1:
            raise ValueError("Live endpoint detection accepts mono PCM")
        if self.closed:
            if is_final and not len(pcm):
                return []
            raise ValueError("Live endpoint detection is already closed")

        cuts = []
        if not self.vad:
            self.samples += len(pcm)
            end = self.segment_start_sample + self.max_segment_samples
            while end <= self.samples:
                cuts.append(EndpointCut(end, end, "max_segment_duration", True))
                self.segment_start_sample = end
                end += self.max_segment_samples
        else:
            cursor = 0
            while cursor < len(pcm):
                cap = self.segment_start_sample + self.max_segment_samples
                step = min(len(pcm) - cursor, self.frame_samples - self._fill, cap - self.samples)
                self._frame[self._fill:self._fill + step] = pcm[cursor:cursor + step]
                self._fill += step
                self.samples += step
                cursor += step
                if self._fill == self.frame_samples or self.samples == cap:
                    cut = self._finish_frame()
                    if cut is not None:
                        cuts.append(cut)
                    elif self.samples == cap:
                        cuts.append(self._cut(cap, "max_segment_duration", self._has_speech))
                        self._quiet = 0
            if is_final:
                cut = self._finish_frame()
                if cut is not None:
                    cuts.append(cut)
        self.closed = is_final
        return cuts
