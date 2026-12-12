"""Streaming acoustic feature extractor (fbank -> LFR 7/6 -> CMVN).

Verified configuration of the pretrained SenseVoiceSmall checkpoint
(``models/SenseVoiceSmall/config.yaml`` -> ``frontend_conf``):

    fs: 16000, window: hamming, n_mels: 80,
    frame_length: 25 ms, frame_shift: 10 ms, lfr_m: 7, lfr_n: 6

and the CMVN statistics in ``models/SenseVoiceSmall/am.mvn`` (``<AddShift>`` /
``<Rescale>``, 560 = 80 * 7 dimensions).  ``WavFrontend`` scales the [-1, 1]
waveform by ``1 << 15`` before computing the filterbank; that scaling is part
of the checkpoint's expected input, so it is applied here too.

Streaming contract
------------------
* fbank frames are computed only once the *whole* 400-sample window has
  arrived; the leftover waveform samples stay in the state ("cross-block
  waveform remainder").
* an LFR frame ``i`` splices fbank frames ``[6i-3, 6i+3]`` (the leading three
  are the left padding that repeats frame 0).  It is emitted as soon as fbank
  frame ``6i+3`` exists -- never earlier.
* the number of LFR frames of a recording is ``ceil(T / 6)`` where ``T`` is the
  total number of fbank frames, so the last few frames can only be produced once
  the sentence really ends (``is_final=True``); only then is the tail handled.
* model-side convolution right context is *not* the frontend's business: the
  features handed to the encoder only ever depend on audio that has arrived.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import const

__all__ = [
    "FEATURE_CONF",
    "FRAME_LEN",
    "FRAME_SHIFT",
    "LFR_M",
    "LFR_N",
    "FEAT_DIM",
    "FeatureState",
    "StreamingFeatureExtractor",
    "whole_sentence_features",
    "load_cmvn",
    "num_frames_for_samples",
    "num_lfr_frames",
    "committed_lfr_frames",
    "COMMIT_OFFSET",
    "COMMIT_STRIDE",
]

FRAME_LEN = const.FRAME_LEN        # 400 samples (25 ms)
FRAME_SHIFT = const.FRAME_SHIFT    # 160 samples (10 ms)
LFR_M = const.LFR_M                # 7
LFR_N = const.LFR_N                # 6
N_MELS = const.N_MELS              # 80
FEAT_DIM = const.FEAT_DIM          # 560

FEATURE_CONF: Dict[str, object] = {
    "fs": const.SAMPLE_RATE,
    "window": const.WINDOW_TYPE,
    "n_mels": const.N_MELS,
    "frame_length_ms": const.FRAME_LENGTH_MS,
    "frame_shift_ms": const.FRAME_SHIFT_MS,
    "lfr_m": const.LFR_M,
    "lfr_n": const.LFR_N,
    "dither": 0.0,
    "snip_edges": True,
    "upsacle_samples": True,
    "cmvn_file": const.MODEL_CMVN,
}


# ------------------------------------------------------------------ helpers
def num_frames_for_samples(n_samples: int) -> int:
    """fbank frames available for ``n_samples`` samples (snip_edges=True)."""
    if n_samples < FRAME_LEN:
        return 0
    return (n_samples - FRAME_LEN) // FRAME_SHIFT + 1


def num_lfr_frames(n_fbank_frames: int, lfr_n: int = LFR_N) -> int:
    """ceil(n_fbank_frames / lfr_n); 0 for an empty input."""
    if n_fbank_frames <= 0:
        return 0
    return -((-n_fbank_frames) // lfr_n)


#: samples needed before the very first LFR frame is spliceable
COMMIT_OFFSET = FRAME_LEN + ((LFR_M - 1) // 2) * FRAME_SHIFT        # 880
#: samples per emitted LFR frame
COMMIT_STRIDE = LFR_N * FRAME_SHIFT                                # 960


def committed_lfr_frames_from_mel(n_mel_frames: int) -> int:
    """Same convention as :func:`committed_lfr_frames`, counted in mel frames."""
    first = LFR_M - ((LFR_M - 1) // 2)        # 4: mel frames needed for frame 0
    if n_mel_frames < first:
        return 0
    return min((n_mel_frames - first) // LFR_N + 1,
               num_lfr_frames(n_mel_frames))


def committed_lfr_frames(n_samples: int) -> int:
    """LFR frames that may be committed *before* end-of-utterance.

    This is the single frame-count convention shared by all agents:
    ``floor((N - 880) / 960) + 1``, i.e. exactly the LFR frames whose whole
    7-frame splice window is backed by arrived audio.  It is algebraically the
    same as ``(n_mel_frames - lfr_m + 3) // lfr_n + 1``.

    At true end-of-utterance ``ceil(n_mel_frames / lfr_n)`` frames exist; the
    difference is the flush frames produced by repeating the last mel frame
    (0 or 1 extra frame for lfr_m=7, lfr_n=6).
    """
    if n_samples < COMMIT_OFFSET:
        return 0
    return (n_samples - COMMIT_OFFSET) // COMMIT_STRIDE + 1


def load_cmvn(path: str = const.MODEL_CMVN) -> Tuple[np.ndarray, np.ndarray]:
    """Parse a Kaldi ``<AddShift>``/``<Rescale>`` CMVN file.

    Returns ``(means, vars)`` exactly as funasr's ``load_cmvn`` does: the
    returned ``means`` are the stored add-shift values (i.e. already negated
    means) and ``vars`` the stored rescale values (1 / std).  Normalisation is
    ``(x + means) * vars``.
    """
    with open(path, "r", encoding="utf-8") as fh:
        lines = [ln for ln in fh.readlines() if ln.split()]
    means_list: List[str] = []
    vars_list: List[str] = []
    for i, line in enumerate(lines):
        item = line.split()
        if item[0] == "<AddShift>":
            nxt = lines[i + 1].split() if i + 1 < len(lines) else []
            if nxt and nxt[0] == "<LearnRateCoef>":
                means_list = nxt[3:len(nxt) - 1]
        elif item[0] == "<Rescale>":
            nxt = lines[i + 1].split() if i + 1 < len(lines) else []
            if nxt and nxt[0] == "<LearnRateCoef>":
                vars_list = nxt[3:len(nxt) - 1]
    if not means_list or not vars_list:
        raise ValueError("no <AddShift>/<Rescale> statistics in %s" % path)
    means = np.asarray(means_list, dtype=np.float32)
    vars_ = np.asarray(vars_list, dtype=np.float32)
    if means.shape[0] != FEAT_DIM or vars_.shape[0] != FEAT_DIM:
        raise ValueError("cmvn dim %d/%d != expected %d"
                         % (means.shape[0], vars_.shape[0], FEAT_DIM))
    return means, vars_


def _as_torch(wave: np.ndarray):
    import torch
    w = np.ascontiguousarray(wave, dtype=np.float32)
    return torch.from_numpy(w).clone()


def _kaldi_fbank(wave: np.ndarray, dither: float = 0.0) -> np.ndarray:
    """One chunk of Kaldi filterbank, exactly as ``funasr`` computes it.

    ``funasr.utils.fbank.fbank`` forwards to
    ``torchaudio.compliance.kaldi.fbank`` when torchaudio is installed, which is
    the backend ``WavFrontend`` uses.
    """
    from funasr.utils import fbank as kaldi

    if wave.shape[0] < FRAME_LEN:
        return np.zeros((0, N_MELS), dtype=np.float32)
    wav = _as_torch(wave) * float(const.WAVE_SCALE)
    mat = kaldi.fbank(
        wav.unsqueeze(0),
        num_mel_bins=N_MELS,
        frame_length=const.FRAME_LENGTH_MS,
        frame_shift=const.FRAME_SHIFT_MS,
        dither=dither,
        energy_floor=0.0,
        window_type=const.WINDOW_TYPE,
        sample_frequency=float(const.SAMPLE_RATE),
        snip_edges=True,
    )
    return mat.numpy().astype(np.float32, copy=False)


def _apply_cmvn(feats: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    # matches funasr apply_cmvn: inputs += means ; inputs *= vars   (in place)
    out = feats.astype(np.float32, copy=True)
    out += means
    out *= vars_
    return out


# ---------------------------------------------------------------- reference
def whole_sentence_features(wave: np.ndarray, dither: float = 0.0,
                            apply_cmvn_: bool = True) -> Tuple[np.ndarray, int]:
    """Reference features: the *whole* sentence through funasr's WavFrontend.

    This is the ground truth the streaming extractor is compared against.
    """
    import torch
    from funasr.frontends.wav_frontend import WavFrontend

    fe = WavFrontend(
        cmvn_file=const.MODEL_CMVN if apply_cmvn_ else None,
        fs=const.SAMPLE_RATE,
        window=const.WINDOW_TYPE,
        n_mels=N_MELS,
        frame_length=int(const.FRAME_LENGTH_MS),
        frame_shift=int(const.FRAME_SHIFT_MS),
        lfr_m=LFR_M,
        lfr_n=LFR_N,
        dither=dither,
        snip_edges=True,
        upsacle_samples=True,
    )
    w = _as_torch(wave)
    lengths = torch.tensor([w.shape[0]], dtype=torch.int32)
    mat, lens = fe(w.unsqueeze(0), lengths)
    return mat[0].numpy().astype(np.float32, copy=False), int(lens[0].item())


# -------------------------------------------------------------------- state
@dataclass
class FeatureState:
    """All mutable streaming state of one recording.

    ``wave_buf`` holds the waveform samples starting at the first sample of the
    next uncomputed fbank frame, i.e. sample index ``FRAME_SHIFT * n_frames``.
    ``fbank_buf[0]`` is global fbank frame ``base_frame``; entries before
    ``base_frame`` have already been spliced into emitted LFR frames.
    """

    total_samples: int = 0
    n_frames: int = 0                       # global fbank frames computed
    n_lfr: int = 0                          # global LFR frames emitted
    wave_buf: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32))
    fbank_buf: np.ndarray = field(
        default_factory=lambda: np.zeros((0, N_MELS), dtype=np.float32))
    base_frame: int = 0                     # global index of fbank_buf[0]
    closed: bool = False

    def copy(self) -> "FeatureState":
        return FeatureState(
            total_samples=self.total_samples,
            n_frames=self.n_frames,
            n_lfr=self.n_lfr,
            wave_buf=self.wave_buf.copy(),
            fbank_buf=self.fbank_buf.copy(),
            base_frame=self.base_frame,
            closed=self.closed,
        )

    @property
    def remaining_wave_samples(self) -> int:
        return int(self.wave_buf.shape[0])

    def as_dict(self) -> Dict[str, object]:
        return {
            "total_samples": self.total_samples,
            "n_frames": self.n_frames,
            "n_lfr": self.n_lfr,
            "base_frame": self.base_frame,
            "remaining_wave_samples": self.remaining_wave_samples,
            "closed": self.closed,
        }


# ---------------------------------------------------------------- extractor
class StreamingFeatureExtractor:
    """Chunk-by-chunk fbank + LFR + CMVN, bit-identical to the whole-sentence run.

    Usage::

        fe = StreamingFeatureExtractor()
        state = fe.new_state()
        for block in plan.blocks:
            wave = audio[block.start_sample:block.end_sample]
            feats, n_valid, state = fe.push(wave, block.is_last, state)

    ``feats`` are the *newly available* LFR frames only (shape
    ``(n_valid, 560)``); ``n_valid`` is the number of valid frames, which can be
    smaller than the nominal block length (the extractor delivers whatever the
    arrived samples support).
    """

    def __init__(self, cmvn_file: Optional[str] = const.MODEL_CMVN,
                 dither: float = 0.0, apply_cmvn_: bool = True):
        self.dither = float(dither)
        self.apply_cmvn_ = bool(apply_cmvn_) and cmvn_file is not None
        if self.apply_cmvn_:
            self.means, self.vars = load_cmvn(cmvn_file)
        else:
            self.means = np.zeros(FEAT_DIM, dtype=np.float32)
            self.vars = np.ones(FEAT_DIM, dtype=np.float32)

    # ------------------------------------------------------------------
    def new_state(self) -> FeatureState:
        return FeatureState()

    # ------------------------------------------------------------------
    def _emit_count(self, n_frames: int, is_final: bool) -> int:
        """Total LFR frames that should exist after ``n_frames`` fbank frames.

        LFR frame ``i`` splices fbank frames ``[6i-3, 6i+3]``, so it becomes
        computable as soon as fbank frame ``6i+3`` exists:
        ``i <= (n_frames - 4) // 6``.  At end-of-utterance the reference count
        ``ceil(n_frames / 6)`` applies and the tail frames are flushed.
        """
        if is_final:
            return num_lfr_frames(n_frames)
        return committed_lfr_frames_from_mel(n_frames)

    # ------------------------------------------------------------------
    def push(self, wave: np.ndarray, is_final: bool,
             state: FeatureState) -> Tuple[np.ndarray, int, FeatureState]:
        """Consume the newly arrived waveform block, return the new features."""
        if state.closed:
            raise RuntimeError("push() called on a closed stream")
        wave = np.ascontiguousarray(np.asarray(wave, dtype=np.float32).reshape(-1))

        total = state.total_samples + int(wave.shape[0])
        buf = np.concatenate([state.wave_buf, wave]) if state.wave_buf.size \
            else wave.copy()

        n_avail = num_frames_for_samples(total)
        n_new = n_avail - state.n_frames
        if n_new < 0:
            raise RuntimeError("frame count went backwards (%d < %d)"
                               % (n_avail, state.n_frames))

        if n_new > 0:
            n_needed = FRAME_SHIFT * (n_new - 1) + FRAME_LEN
            new_fb = _kaldi_fbank(buf[:n_needed], dither=self.dither)
            if new_fb.shape[0] != n_new:
                raise RuntimeError(
                    "fbank produced %d frames, expected %d"
                    % (new_fb.shape[0], n_new))
            state.fbank_buf = new_fb if state.fbank_buf.shape[0] == 0 \
                else np.concatenate([state.fbank_buf, new_fb], axis=0)
            state.wave_buf = buf[FRAME_SHIFT * n_new:].copy()
            state.n_frames = n_avail
        state.total_samples = total

        target_lfr = self._emit_count(state.n_frames, is_final)
        n_out = target_lfr - state.n_lfr
        if n_out <= 0:
            if is_final:
                state.closed = True
            return (np.zeros((0, FEAT_DIM), dtype=np.float32), 0, state)

        first = state.n_lfr
        # global fbank index for LFR frame i, offset -3..+3
        lfr_idx = (np.arange(first, target_lfr, dtype=np.int64)[:, None] * LFR_N
                   + np.arange(-((LFR_M - 1) // 2), LFR_M - (LFR_M - 1) // 2,
                               dtype=np.int64)[None, :])
        # left padding repeats frame 0, right padding repeats the last frame
        np.clip(lfr_idx, 0, state.n_frames - 1, out=lfr_idx)
        local = lfr_idx - state.base_frame
        if local.min() < 0:
            raise RuntimeError("fbank splice window fell out of the buffer")
        feats = state.fbank_buf[local].reshape(n_out, FEAT_DIM)

        if self.apply_cmvn_:
            feats = _apply_cmvn(feats, self.means, self.vars)
        else:
            feats = feats.astype(np.float32, copy=False)

        state.n_lfr = target_lfr
        # drop fbank frames that can never be spliced again
        keep_from = max(0, LFR_N * target_lfr - ((LFR_M - 1) // 2))
        if keep_from > state.base_frame:
            drop = keep_from - state.base_frame
            if drop > 0:
                state.fbank_buf = state.fbank_buf[drop:].copy()
                state.base_frame = keep_from

        if is_final:
            state.closed = True
        return feats, n_out, state


# ------------------------------------------------------------------ driver
def run_plan(wave: np.ndarray, blocks: Sequence, extractor: Optional[
        StreamingFeatureExtractor] = None,
        is_final_flags: Optional[Sequence[bool]] = None) -> List[Dict[str, object]]:
    """Feed a block plan through the extractor and collect per-block results.

    ``blocks`` is a sequence of objects with ``start_sample`` / ``end_sample`` /
    ``index`` / ``is_last`` (i.e. :class:`svstream.blocks.Block`).
    """
    ex = extractor or StreamingFeatureExtractor()
    state = ex.new_state()
    out: List[Dict[str, object]] = []
    for j, blk in enumerate(blocks):
        seg = wave[blk.start_sample:blk.end_sample]
        is_final = bool(blk.is_last)
        if is_final_flags is not None:
            is_final = bool(is_final_flags[j])
        feats, n_valid, state = ex.push(seg, is_final, state)
        out.append({
            "index": int(blk.index),
            "start_sample": int(blk.start_sample),
            "end_sample": int(blk.end_sample),
            "n_new_samples": int(blk.end_sample - blk.start_sample),
            "n_feat_frames": int(n_valid),
            "cum_feat_frames": int(state.n_lfr),
            "feats": feats,
        })
    return out
