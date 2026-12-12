"""Read LibriSpeech audio and produce 660 ms R=1 streaming TASU posteriors."""

import os
import sys
from pathlib import Path

import kaldiio
import numpy as np
import soundfile as sf
import torch

ASSETS = Path(os.environ.get("TASU_V31_ASSETS", Path(__file__).resolve().parents[1] / "assets")).resolve()
sys.path.insert(0, str(ASSETS))
# The validated Ascend image may not re-export the TorchAudio fbank module.
import funasr.utils

try:
    from funasr.utils import fbank
except ImportError:
    from torchaudio.compliance import kaldi

    funasr.utils.fbank = kaldi

from v31_lookahead import Lookahead
from v31_stream import load_streaming_sensevoice
from svstream.features import StreamingFeatureExtractor

CHUNK = 11
STRIDE = 960
RIGHT_CONTEXT = 1
HISTORY_FLOOR = 30
FIRST_PACKET = 880 + (CHUNK + RIGHT_CONTEXT - 1) * STRIDE


def read_pcm(path):
    if path.rsplit(":", 1)[-1].isdigit():
        rate, pcm = kaldiio.load_mat(path)
    else:
        pcm, rate = sf.read(path, dtype="int16")
    if rate != 16000 or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f"Expected mono 16 kHz int16 audio: {path}")
    return pcm.astype(np.float32) / 32768


def features_for_stream(frontend, wave, add_tail):
    parts = []
    start, state = 0, frontend.new_state()
    boundary = FIRST_PACKET
    while start < len(wave):
        end = min(boundary, len(wave))
        part, count, state = frontend.push(wave[start:end], end == len(wave), state)
        parts.append(part[:count])
        start, boundary = end, boundary + STRIDE * CHUNK
    features = np.concatenate(parts)
    valid = len(features)
    if not valid:
        raise ValueError("Empty acoustic features")
    if add_tail:
        extended_wave = np.pad(wave, (0, 8 * STRIDE))
        extended, _, _ = frontend.push(extended_wave, True, frontend.new_state())
        tail = extended[valid:valid + 1]
        if len(tail) != 1:
            raise ValueError("Unable to construct one synthetic tail frame")
        features = np.concatenate((features, tail))
    return torch.from_numpy(features), valid


def load_acoustic(model_dir, device):
    """Load the frozen non-distilled model with the selected history policy."""
    base = load_streaming_sensevoice(
        str(model_dir),
        pos_offset=4,
        keep_task_embedding=False,
        history_multiplier=3,
        history_floor_frames=HISTORY_FLOOR,
        attention_mode="block_bidirectional",
        verbose=False,
    )
    weights = torch.load(
        ASSETS / "best_streaming_ctc.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    base.model.load_state_dict(weights, strict=True)
    return Lookahead(base.to(device).eval(), RIGHT_CONTEXT).eval()
