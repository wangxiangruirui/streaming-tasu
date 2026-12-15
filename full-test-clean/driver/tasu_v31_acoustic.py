"""Read LibriSpeech audio and produce 660 ms R=1 streaming TASU posteriors."""

from dataclasses import dataclass
import hashlib
import os
import sys
import time
from pathlib import Path

import kaldiio
import numpy as np
import soundfile as sf
import torch

ASSETS = Path(os.environ.get("TASU_V31_ASSETS", Path(__file__).resolve().parents[1] / "assets")).resolve()
PHASE_B = Path(__file__).resolve().parents[2] / "phase-b"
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
from svstream.features import StreamingFeatureExtractor as V31FeatureExtractor

CHUNK = 11
STRIDE = 960
RIGHT_CONTEXT = 1
HISTORY_FLOOR = 30
FIRST_PACKET = 880 + (CHUNK + RIGHT_CONTEXT - 1) * STRIDE
EXPECTED_ACOUSTIC_SHA256 = "fc4a2a75fe0f12a28d2c34cdb5b4aa1b15dd3d04cecdc73804d48ed52f69c351"


class StreamingFeatureExtractor(V31FeatureExtractor):
    def push(self, wave, is_final, state):
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        previous_frames = state.n_frames
        features, count, state = super().push(wave, is_final, state)
        if wave.size and state.n_frames == previous_frames:
            # The reference extractor only updates its wave buffer when a mel frame matures.
            state.wave_buf = np.concatenate((state.wave_buf, wave))
        return features, count, state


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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_acoustic(model_dir, device, *, checkpoint=None, right_context=RIGHT_CONTEXT,
                  freeze=False, verify_sha256=None):
    """Load the frozen non-distilled model with the selected history policy."""
    ckpt_path = Path(checkpoint if checkpoint is not None else ASSETS / "best_streaming_ctc.pt")
    if verify_sha256 is not None:
        actual = _file_sha256(ckpt_path)
        if actual != verify_sha256:
            raise ValueError(f"Acoustic checkpoint SHA-256 mismatch: expected {verify_sha256}, got {actual}")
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
        str(ckpt_path),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    base.model.load_state_dict(weights, strict=True)
    model = Lookahead(base.to(device).eval(), right_context).eval()
    if freeze:
        base.model.requires_grad_(False)
        base.model.eval()
    return model


@dataclass
class AcousticBlock:
    id: str
    chunk: int
    frame_start: int
    frame_count: int
    core_end_sample: int
    ready_sample: int
    is_flush: bool
    probs: torch.Tensor
    compressed_probs: torch.Tensor
    boundary_repeat: bool
    blank_rows: int


def commit_lengths(n_frames):
    return [min(CHUNK, n_frames - i) for i in range(0, n_frames, CHUNK)]


def _import_psd():
    try:
        from blank_psd import psd_with_compressed_blank
        return psd_with_compressed_blank
    except ImportError:
        if str(PHASE_B) not in sys.path:
            sys.path.insert(0, str(PHASE_B))
        from blank_psd import psd_with_compressed_blank
        return psd_with_compressed_blank


def posterior_blocks(uid, logits, num_samples, final, frame_start=0, previous=None, *, is_log_probs=False):
    """Split by encoder commits, never by transport packets. Only the last block may be short."""
    psd_with_compressed_blank = _import_psd()
    if logits.ndim != 2 or logits.size(-1) != 25055 or frame_start % CHUNK:
        raise ValueError("unexpected acoustic layout")
    if not len(logits):
        return [], previous
    probs = logits.float().exp() if is_log_probs else logits.float().softmax(-1)
    if not torch.isfinite(probs).all() or not torch.allclose(
        probs.sum(-1), torch.ones_like(probs[:, 0]), atol=1e-4
    ):
        raise ValueError("invalid acoustic probabilities")
    blocks = []
    final_frame = frame_start + len(probs)
    for rows in probs.split(CHUNK):
        end = frame_start + len(rows)
        last = final and end == final_frame
        if len(rows) != CHUNK and not last:
            raise ValueError("nonfinal partial encoder commit")
        required = FIRST_PACKET + frame_start * STRIDE
        if not final and required > num_samples:
            raise ValueError("premature acoustic commit")
        core = num_samples if last else end * STRIDE
        if not frame_start * STRIDE < core <= num_samples:
            raise ValueError("invalid core sample interval")
        compressed, _ = psd_with_compressed_blank(
            rows[None], torch.tensor([len(rows)], device=rows.device),
            blank_id=0, blank_threshold=0.90, min_blank_run=3, keep_trailing_blank=True)
        ids = rows.argmax(-1).tolist()
        blocks.append(AcousticBlock(uid, frame_start // CHUNK + 1, frame_start, len(rows), core,
                                    min(required, num_samples), required > num_samples,
                                    rows, compressed[0], ids[0] != 0 and previous == ids[0],
                                    int((compressed[0].argmax(-1) == 0).sum())))
        previous, frame_start = ids[-1], end
    return blocks, previous


class AcousticStream:
    """Independent per-utterance state, including feature carry and pending right context."""

    def __init__(self, uid, frontend, encoder, device):
        self.id, self.frontend, self.encoder, self.device = uid, frontend, encoder, device
        self.feat = frontend.new_state()
        self.state = encoder.init_state(1, tier_frames=CHUNK, max_tier_frames=16, device=device)
        self.samples = self.frames = 0
        self.previous = None
        self.closed = False
        self.last_frontend_ms = 0.0
        self.last_encoder_ms = 0.0

    @torch.no_grad()
    def push(self, wave, is_final=False):
        if self.closed:
            if is_final and not len(wave):
                self.last_frontend_ms = 0.0
                self.last_encoder_ms = 0.0
                return []
            raise ValueError("audio after end")
        self.samples += len(wave)
        t0 = time.perf_counter()
        features, count, self.feat = self.frontend.push(wave, is_final, self.feat)
        t1 = time.perf_counter()
        self.last_frontend_ms = (t1 - t0) * 1000.0
        self.last_encoder_ms = 0.0
        if not count and not is_final:
            return []
        output = self.encoder.forward_online(torch.from_numpy(features[:count])[None].to(self.device),
                                             self.state, is_final=is_final)
        blocks, self.previous = posterior_blocks(self.id, output.ctc_logits[0, :int(output.out_lens[0])],
                                                 self.samples, is_final, self.frames, self.previous)
        if self.device.type in ("npu", "cuda"):
            getattr(torch, self.device.type).synchronize(self.device)
        self.last_encoder_ms = (time.perf_counter() - t1) * 1000.0
        self.frames += sum(b.frame_count for b in blocks)
        if is_final:
            if self.feat.n_lfr != self.frames:
                raise RuntimeError("acoustic tail was lost or committed twice")
            self.closed = True
        return blocks


@torch.no_grad()
def reference_batch(frontend, encoder, device, items):
    """No truncation. Padding is outside each utterance's real acoustic length."""
    features = [features_for_stream(frontend, wave, False)[0] for uid, wave in items]
    lengths = torch.tensor([len(f) for f in features])
    plans = [torch.tensor(commit_lengths(len(f))) for f in features]
    def pad(tensors):
        return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
    out = encoder.forward_reference(pad(features).to(device), lengths, pad(plans),
                                    torch.full_like(lengths, CHUNK))
    if not torch.equal(out.out_lens.cpu(), lengths):
        raise RuntimeError("reference frame count changed")
    return [posterior_blocks(uid, out.ctc_logits[i, :len(features[i])], len(wave), True)[0]
            for i, (uid, wave) in enumerate(items)]
