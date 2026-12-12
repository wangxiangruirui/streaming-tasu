"""Stateful streaming SenseVoice-small encoder + CTC front-end (Agent B).

This module turns the pretrained ``SenseVoiceSmall`` acoustic front-end into a
chunk-streaming encoder with two *numerically equivalent* entry points:

* :meth:`SenseVoiceStream.forward_reference` -- training reference forward.
  Takes a whole utterance plus explicit block boundaries (block lengths in
  encoder feature frames) and computes every frame with the *same* per-frame
  visibility rules the online path uses, in one differentiable pass.
* :meth:`SenseVoiceStream.forward_online` -- online cached forward. Takes only
  the newly arrived feature frames plus a :class:`StreamState` and returns the
  new hidden states / CTC logits, updating the caches.

Removed relative to the pretrained implementation
-------------------------------------------------
* the four task-query frames (language / emotion+event x2 / text-norm) are no
  longer concatenated in front of the features, so there is no ``+4`` offset on
  input lengths, no ``[:, 4:]`` crop of encoder outputs, and no
  ``encoder_out[:, :4] -> ctc_lo -> CE`` auxiliary loss;
* the corresponding task-query embedding (``model.embed``) is dropped from the
  loaded module unless ``keep_task_embedding=True``.

Kept: the acoustic sinusoidal position encoding (cumulative across chunks),
original tokenizer/vocab (not touched here), CTC blank id 0, and the pretrained
CTC output layer ``ctc.ctc_lo`` (25055 x 512) which remains trainable.

Attention / convolution semantics
---------------------------------
For the current block with start frame ``s`` and tier ``C`` frames, the v2
default ``attention_mode="block_bidirectional"`` lets every query in
``[s, e)`` read ``[max(0, s - k*C), e)``.  The explicit ``attention_mode="causal"``
alias retains v1's per-frame upper bound ``p <= q``.  Both modes only expose
  valid (non-padding) frames;
* the depthwise FSMN convolution (kernel 11, left 5 / right 5) reads the last
  ``left`` real convolution inputs from the cache plus the current block's
  real frames, zero-pads the right side beyond the current block end, and
  returns only the current block's outputs;
* everything is committed when the block is complete: later audio cannot change
  an already returned block.

One feature frame = ``lfr_n`` (6) * ``frame_shift`` (10 ms) = 60 ms.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from history_policy import attention_history

FEAT_DIM = 560          # 80 mels x LFR m=7
D_MODEL = 512
N_HEADS = 4
KERNEL_SIZE = 11
VOCAB_SIZE = 25055
BLANK_ID = 0
IGNORE_ID = -1
FRAME_MS = 60.0         # one encoder feature frame == 60 ms of audio (lfr_n=6 x 10 ms)
POS_SCALE = math.sqrt(D_MODEL)


# ---------------------------------------------------------------------------
# containers
# ---------------------------------------------------------------------------
@dataclass
class EncoderOutput:
    """Output of one reference / online call.

    hidden:      [B, T_out, 512]  final encoder hidden states (post tp_norm),
                 this is what the CTC head consumes.
    out_lens:    [B] int64        number of valid output frames.
    ctc_logits:  [B, T_out, 25055] or None, raw CTC logits (pre log-softmax).
    main_hidden: [B, T_out, 512] or None, encoder output after ``after_norm``
                 (before the 20 text-posterior encoder layers), diagnostics.
    """

    hidden: Tensor
    out_lens: Tensor
    ctc_logits: Optional[Tensor] = None
    main_hidden: Optional[Tensor] = None


@dataclass
class StreamState:
    """Per-recording streaming state.

    All frame counts are encoder feature frames (1 frame = 60 ms).

    attn:      list (len = 70) of (k, v) pairs, each [B, H=4, L_cache, d_k=128]
               where L_cache <= max_hist_frames.  These are the attention
               keys/values of frames from *previous committed blocks* only.
    fsmn:      list (len = 70) of [B, L_fsmn, 512] with L_fsmn <= 5: the last
               real ``v`` (value projection) inputs of the FSMN convolution.
    fsmn_len:  list (len = 70) of int, number of valid cached FSMN frames.
    n_frames:  number of feature frames committed so far (global position of
               the next block start).
    tier_frames: the sentence's block length C in feature frames (5..16).
    max_hist_frames: attention cache capacity = max(history_multiplier*max_tier_frames, history_floor_frames).
    finished:  True after the final block; caches are cleared then.
    """

    attn: List[Tuple[Tensor, Tensor]]
    fsmn: List[Tensor]
    fsmn_len: List[int]
    n_frames: int
    tier_frames: int
    max_hist_frames: int
    pos_offset: int = 4
    finished: bool = False
    batch_size: int = 1
    dtype: torch.dtype = torch.float32
    device: Optional[torch.device] = None
    # Runtime attention settings are appended after v1 fields so positional
    # construction and old serialized states keep their original ordering.
    history_multiplier: int = 2
    attention_mode: str = "block_bidirectional"

    max_tier_frames: Optional[int] = None

    @property
    def cache_frames(self) -> int:
        return int(self.attn[0][0].shape[2]) if self.attn else 0

    def detach(self) -> "StreamState":
        """Detach cached tensors (use between utterances / TBPTT segments)."""
        self.attn = [(k.detach(), v.detach()) for k, v in self.attn]
        self.fsmn = [f.detach() for f in self.fsmn]
        return self

    def clear_caches(self) -> "StreamState":
        """Drop every cached tensor, keep n_frames / tier / finished."""
        H, dk = N_HEADS, D_MODEL // N_HEADS
        dev, dt = self.device, self.dtype
        self.attn = [
            (
                torch.zeros(self.batch_size, H, 0, dk, device=dev, dtype=dt),
                torch.zeros(self.batch_size, H, 0, dk, device=dev, dtype=dt),
            )
            for _ in range(len(self.attn))
        ]
        self.fsmn = [
            torch.zeros(self.batch_size, 0, D_MODEL, device=dev, dtype=dt)
            for _ in range(len(self.fsmn))
        ]
        self.fsmn_len = [0 for _ in self.fsmn_len]
        return self

    def reset(self, n_frames: int = 0) -> "StreamState":
        """Clear all caches and restart the recording at ``n_frames``."""
        self.clear_caches()
        self.n_frames = n_frames
        self.finished = False
        return self


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def _read_yaml(path: str) -> dict:
    import yaml

    with open(path, "rb") as fh:
        return yaml.load(fh, Loader=yaml.SafeLoader)


def load_streaming_sensevoice(
    model_dir: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    pos_offset: int = 4,
    keep_task_embedding: bool = False,
    attention_mode: str = "block_bidirectional",
    history_multiplier: int = 2,
    verbose: bool = True,
    history_floor_frames: int = 0,
) -> "SenseVoiceStream":
    """Build the pretrained SenseVoiceSmall model and wrap it for streaming.

    ``model_dir`` must contain ``model.pt``, ``config.yaml``, ``tokens.json``
    (and ``am.mvn`` for the frontend, not used here).

    Returns a :class:`SenseVoiceStream`.  Prints/records the exact
    missing/unexpected keys and verifies that every retained parameter is
    bit-identical to the checkpoint value.
    """
    import funasr  # noqa: F401  (version provenance)
    from funasr.register import tables
    from funasr.models.sense_voice import model as sv_model  # registers classes

    cfg_path = os.path.join(model_dir, "config.yaml")
    ckpt_path = os.path.join(model_dir, "model.pt")
    tok_path = os.path.join(model_dir, "tokens.json")
    cfg = _read_yaml(cfg_path)
    with open(tok_path, "r", encoding="utf-8") as fh:
        tokens = json.load(fh)
    vocab_size = len(tokens)

    encoder_conf = dict(cfg["encoder_conf"])
    model = tables.model_classes["SenseVoiceSmall"](
        encoder=cfg.get("encoder", "SenseVoiceEncoderSmall"),
        encoder_conf=encoder_conf,
        input_size=FEAT_DIM,
        vocab_size=vocab_size,
        ignore_id=IGNORE_ID,
        blank_id=BLANK_ID,
        sos=cfg.get("model_conf", {}).get("sos", 1),
        eos=cfg.get("model_conf", {}).get("eos", 2),
        length_normalized_loss=cfg.get("model_conf", {}).get("length_normalized_loss", True),
    )

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)

    # value-level check that every retained parameter actually got the ckpt data
    n_checked = 0
    mismatched = []
    for name, p in model.named_parameters():
        if name == "embed.weight" and not keep_task_embedding:
            continue
        if name not in sd:
            continue
        if not torch.equal(p.detach().cpu(), sd[name].cpu()):
            mismatched.append(name)
        n_checked += 1

    dropped: List[str] = []
    if not keep_task_embedding:
        # remove the four-task-query embedding table entirely
        if hasattr(model, "embed"):
            dropped = ["embed.weight"]
            del model.embed
        if hasattr(model, "criterion_att"):
            del model.criterion_att

    if mismatched:
        raise RuntimeError(f"pretrained weights differ from checkpoint for: {mismatched}")

    info = dict(
        model_dir=os.path.abspath(model_dir),
        funasr_version=getattr(funasr, "__version__", "unknown"),
        torch_version=torch.__version__,
        feat_dim=FEAT_DIM,
        d_model=D_MODEL,
        n_layers_main=len(model.encoder.encoders0) + len(model.encoder.encoders),
        n_layers_tp=len(model.encoder.tp_encoders),
        vocab_size=vocab_size,
        blank_id=BLANK_ID,
        kernel_size=KERNEL_SIZE,
        n_params=sum(p.numel() for p in model.parameters()),
        n_params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        missing_keys=list(missing),
        unexpected_keys=list(unexpected),
        dropped_keys=dropped,
        n_params_verified_in_ckpt=n_checked,
        mismatched_keys=mismatched,
        pos_offset=pos_offset,
        history_floor_frames=history_floor_frames,
        attention_mode=attention_mode,
        history_multiplier=history_multiplier,
    )
    if verbose:
        print(json.dumps(info, indent=2, ensure_ascii=False))

    model = model.to(device=device, dtype=dtype)
    model.eval()
    sv = SenseVoiceStream(
        model,
        pos_offset=pos_offset,
        info=info,
        history_floor_frames=history_floor_frames,
        attention_mode=attention_mode,
        history_multiplier=history_multiplier,
    )
    return sv


# ---------------------------------------------------------------------------
# the streaming wrapper
# ---------------------------------------------------------------------------
class SenseVoiceStream:
    """Streaming wrapper around a pretrained ``SenseVoiceSmall`` instance.

    The underlying ``model`` keeps the original parameter names, so
    ``sv.model.state_dict()`` can be saved/loaded with the standard
    ``load_state_dict`` of the original class (minus the dropped task-query
    embedding when ``keep_task_embedding=False``).
    """

    def __init__(
        self,
        model: nn.Module,
        pos_offset: int = 4,
        info: Optional[dict] = None,
        attention_mode: str = "block_bidirectional",
        history_multiplier: int = 2,
        history_floor_frames: int = 0,
    ):
        if type(history_floor_frames) is not int or history_floor_frames < 0:
            raise ValueError("history_floor_frames must be a nonnegative integer")
        self.history_floor_frames = history_floor_frames
        self.model = model
        self.pos_offset = int(pos_offset)
        self.info = info or {}
        self.attention_mode = self._normalize_attention_mode(attention_mode)
        self.history_multiplier = self._validate_history_multiplier(history_multiplier)
        self.feat_dim = FEAT_DIM
        self.d_model = D_MODEL
        self.blank_id = BLANK_ID
        self.ignore_id = IGNORE_ID
        self.vocab_size = int(getattr(model, "vocab_size", VOCAB_SIZE))
        enc = model.encoder
        self.pos_enc = enc.embed  # SinusoidalPositionEncoder (acoustic positions)
        self.layers = list(enc.encoders0) + list(enc.encoders)
        self.tp_layers = list(enc.tp_encoders)
        self.n_attn_layers = len(self.layers) + len(self.tp_layers)

    @staticmethod
    def _normalize_attention_mode(mode: Optional[str]) -> str:
        """Normalize public mode aliases while retaining v1 causal behavior."""
        value = "block_bidirectional" if mode is None else str(mode).lower().replace("-", "_")
        aliases = {
            "streaming": "causal",       # v1 public name
            "frame_causal": "causal",
            "causal": "causal",
            "block_causal": "causal",
            "full": "full",
            "block": "block_bidirectional",
            "block_bidir": "block_bidirectional",
            "bidirectional": "block_bidirectional",
            "block_bidirectional": "block_bidirectional",
            "chunk_bidirectional": "block_bidirectional",
            "chunk_bidir": "block_bidirectional",
        }
        if value not in aliases:
            raise ValueError(
                f"unknown attention_mode {mode!r}; expected causal, "
                "block_bidirectional, or full"
            )
        return aliases[value]

    @staticmethod
    def _validate_history_multiplier(value: int) -> int:
        try:
            result = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"history_multiplier must be a positive integer, got {value!r}") from exc
        if result < 1 or result != value:
            raise ValueError(f"history_multiplier must be a positive integer, got {value!r}")
        return result

    # -- introspection / training plumbing --------------------------------
    def parameters(self, recurse: bool = True):
        return self.model.parameters(recurse=recurse)

    def named_parameters(self, recurse: bool = True):
        return self.model.named_parameters(recurse=recurse)

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def to(self, *args, **kwargs):
        self.model.to(*args, **kwargs)
        return self

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, sd, strict: bool = False):
        return self.model.load_state_dict(sd, strict=strict)

    def zero_grad(self, set_to_none: bool = True):
        self.model.zero_grad(set_to_none=set_to_none)

    def save_state_dict(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    # -- helpers ----------------------------------------------------------
    def _add_positions(self, feats: Tensor, start_frame: int) -> Tensor:
        """features -> *sqrt(d) + cumulative acoustic sinusoidal positions.

        Acoustic frame ``g`` (global, 0-based) gets position ``g + 1 + pos_offset``.
        The original model's first acoustic frame sat at position 5 because of
        the four task-query frames; the default ``pos_offset=4`` keeps that
        pretrained acoustic phase.  ``pos_offset=0`` uses pure acoustic
        positions 1..T (only used for the layer-fidelity check where the four
        query frames are prepended to the input).
        """
        b, t, _ = feats.shape
        x = feats * POS_SCALE
        pos = torch.arange(start_frame, start_frame + t, device=feats.device) + 1 + self.pos_offset
        enc = self.pos_enc.encode(pos[None, :], self.feat_dim, x.dtype)  # [1, t, feat_dim]
        return x + enc

    @staticmethod
    def _blocks_to_bounds(
        block_lens: Tensor, feat_lens: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """[B, N] block lengths -> per-frame (block_start, block_end, block_index)."""
        b, n = block_lens.shape
        t = int(feat_lens.max().item()) if feat_lens.numel() else 0
        dev = block_lens.device
        start = torch.zeros(b, t, dtype=torch.long, device=dev)
        end = torch.zeros(b, t, dtype=torch.long, device=dev)
        bidx = torch.zeros(b, t, dtype=torch.long, device=dev)
        bl = block_lens.cpu().tolist()
        fl = feat_lens.cpu().tolist()
        for bi in range(b):
            cum = 0
            for ni in range(n):
                ln = int(bl[bi][ni])
                if ln <= 0:
                    continue
                start[bi, cum : cum + ln] = cum
                end[bi, cum : cum + ln] = cum + ln
                bidx[bi, cum : cum + ln] = ni
                cum += ln
            if cum != int(fl[bi]):
                raise ValueError(
                    f"block_lens row {bi} sums to {cum} but feat_lens is {fl[bi]}"
                )
        return start, end, bidx

    def _build_reference_ctx(
        self,
        feats: Tensor,
        feat_lens: Tensor,
        block_lens: Tensor,
        tier_frames: Tensor,
        torch_module: nn.Module,
        attention_mode: Optional[str] = None,
        conv_mode: str = "streaming",
        tier_per_block: Optional[Tensor] = None,
        history_multiplier: Optional[int] = None,
    ) -> dict:
        b, t, _ = feats.shape
        dev = feats.device
        idx = torch.arange(t, device=dev)
        valid = idx[None, :] < feat_lens[:, None]  # [B, T]
        block_start, block_end, block_idx = SenseVoiceStream._blocks_to_bounds(
            block_lens, feat_lens
        )

        mode = self._normalize_attention_mode(
            self.attention_mode if attention_mode is None else attention_mode
        )
        hist_mult = self.history_multiplier if history_multiplier is None else self._validate_history_multiplier(history_multiplier)

        # ---- attention allow mask [B, T_q, T_k] -------------------------
        if mode == "full":
            allow = valid[:, None, :].expand(b, t, t).clone()
        elif mode in {"causal", "block_bidirectional"}:
            # Per-block history uses the *nominal* C, even for a short tail.
            if tier_per_block is None:
                hist = hist_mult * tier_frames[:, None].expand(b, block_lens.shape[1])
            else:
                hist = hist_mult * tier_per_block
            hist_q = torch.gather(attention_history(hist, self.history_floor_frames), 1, block_idx.clamp(min=0))  # [B, T_q]
            lower = (block_start - hist_q).clamp(min=0)  # [B, T_q]
            key_idx = idx[None, None, :]
            if mode == "causal":
                upper = idx[None, :, None] + 1
            else:
                # Block-internal bidirectionality exposes the whole current
                # block, while the lower bound still enforces block causality.
                upper = block_end[:, :, None]
            allow = (key_idx >= lower[:, :, None]) & (key_idx < upper) & valid[:, None, :]
        else:
            raise ValueError(f"unknown attention_mode {attention_mode}")
        # invalid (padded) queries still need one visible key to avoid NaN softmax;
        # they are masked out after the layer.  Let them attend to themselves.
        eye = idx[:, None] == idx[None, :]
        allow = allow | (eye[None, :, :] & (~valid)[:, :, None])

        # ---- FSMN convolution windows for the chunked simulation ---------
        # For block j with start s_j/end e_j and length L_j the convolution
        # input is: last ``left`` real frames before s_j, the block's real
        # frames, then ``right`` zero frames.  All blocks are gathered into one
        # [B*nb, D, maxwin] tensor so one depthwise conv per layer reproduces
        # exactly what the online path computes block by block.
        attn0 = torch_module.self_attn
        left = int(attn0.pad_fn.padding[0])
        right = int(attn0.pad_fn.padding[1])
        ksz = int(attn0.fsmn_block.weight.shape[-1])
        if conv_mode == "full":
            win = dict(left=left, right=right, ksz=ksz, mode="full")
        elif conv_mode == "streaming":
            win = dict(left=left, right=right, ksz=ksz, mode="streaming")
            win.update(self._build_conv_windows(block_lens, feat_lens, t, left, right))
        else:
            raise ValueError(f"unknown conv_mode {conv_mode}")
        return dict(
            valid=valid,
            block_start=block_start,
            block_end=block_end,
            allow=allow,
            conv=win,
            attention_mode=mode,
            history_multiplier=hist_mult,
        )

    @staticmethod
    def _build_conv_windows(
        block_lens: Tensor, feat_lens: Tensor, t: int, left: int, right: int
    ) -> dict:
        """Build gather indices for the chunk-boundary-aware FSMN simulation.

        win_idx [B, nb*maxwin]:   source frame per convolution window slot, or
                                  ``T`` which indexes a dedicated all-zero slot.
        out_idx [B, T]:           flat index into [B, nb*max_k, D] conv output,
                                  mapping frame t to (block, offset inside block).
        """
        b, n = block_lens.shape
        dev = block_lens.device
        bl = block_lens.cpu().tolist()
        fl = feat_lens.cpu().tolist()
        starts_per: List[List[int]] = []
        for bi in range(b):
            cum = 0
            starts = []
            for ni in range(n):
                ln = int(bl[bi][ni])
                if ln <= 0:
                    continue
                starts.append(cum)
                cum += ln
            if cum != int(fl[bi]):
                raise ValueError(f"block_lens row {bi} sums to {cum}, feat_lens={fl[bi]}")
            starts_per.append(starts)
        nb = max((len(s) for s in starts_per), default=0)
        max_k = max((max(row) if row else 0 for row in bl), default=0)
        maxwin = max_k + left + right
        win = torch.full((b, nb * maxwin), t, dtype=torch.long, device=dev)
        out = torch.zeros((b, t), dtype=torch.long, device=dev)
        for bi in range(b):
            j = 0
            for ni in range(n):
                ln = int(bl[bi][ni])
                if ln <= 0:
                    continue
                st = starts_per[bi][j]
                for i in range(maxwin):
                    src = st - left + i
                    if 0 <= src < st + ln:
                        win[bi, j * maxwin + i] = src
                for i in range(ln):
                    out[bi, st + i] = j * max_k + i
                j += 1
        return dict(win_idx=win, out_idx=out, nb=nb, max_k=max_k, maxwin=maxwin, t=t)

    # -- reference (training) forward ------------------------------------
    def forward_reference(
        self,
        feats: Tensor,
        feat_lens: Tensor,
        block_lens: Tensor,
        tier_frames: Tensor,
        with_ctc: bool = True,
        return_main_hidden: bool = False,
        attention_mode: Optional[str] = None,
        conv_mode: str = "streaming",
        tier_per_block: Optional[Tensor] = None,
        execution: Optional[str] = None,
        history_multiplier: Optional[int] = None,
    ) -> EncoderOutput:
        """Differentiable chunked reference forward.

        Parameters
        ----------
        feats:       [B, T, 560] float, CMVN'd LFR features of the whole
                     utterance (no task-query frames).
        feat_lens:   [B] int64 valid feature-frame counts.
        block_lens:  [B, N] int64 block length in *feature frames*, rows sum to
                     feat_lens.  Blocks are contiguous and start at frame 0.
        tier_frames: [B] int64 the sentence's block length C in feature frames
                     (5..16 for 300..960 ms); the attention left window is
                     max(history_multiplier*tier_frames, history_floor_frames) and is the same for every block including a
                     short final block.
        with_ctc:    also run the pretrained CTC output layer.
        attention_mode / conv_mode: 'block_bidirectional' (default), 'causal'
                     (the v1 ``streaming`` alias), or 'full' for the
                     layer-faithfulness check against the unmodified encoder.
        tier_per_block: optional [B, N] int64 per-block C for the
                     sentence-internal tier-switch experiment; overrides
                     ``tier_frames`` for the attention window of each block
                     (online path must then call ``forward_online`` with the
                     matching ``tier_frames`` per block).
        """
        if execution is None:
            # Default is the whole-sentence masked reference: it is the semantic
            # oracle the acceptance compares against.  "block" is an explicit
            # diagnostic mode that executes the same semantics with the online
            # path's tensor shapes (see _forward_reference_block).
            execution = "vectorized"
        if execution == "block":
            return self._forward_reference_block(
                feats, feat_lens, block_lens, tier_frames, with_ctc=with_ctc,
                return_main_hidden=return_main_hidden, tier_per_block=tier_per_block,
                attention_mode=attention_mode, history_multiplier=history_multiplier)
        if execution != "vectorized":
            raise ValueError(f"unknown execution {execution!r}")
        feats = feats.to(dtype=self.dtype)
        ctx = self._build_reference_ctx(
            feats,
            feat_lens,
            block_lens,
            tier_frames,
            torch_module=self.layers[0],
            attention_mode=attention_mode,
            conv_mode=conv_mode,
            tier_per_block=tier_per_block,
            history_multiplier=history_multiplier,
        )
        x = self._add_positions(feats, 0)
        for layer in self.layers:
            x = self._layer_reference(layer, x, ctx)
        x = self.model.encoder.after_norm(x)
        main_hidden = x
        for layer in self.tp_layers:
            x = self._layer_reference(layer, x, ctx)
        x = self.model.encoder.tp_norm(x)
        hidden = x * ctx["valid"].unsqueeze(-1).to(x.dtype)
        logits = None
        if with_ctc:
            logits = self.model.ctc.ctc_lo(hidden)
        return EncoderOutput(
            hidden=hidden,
            out_lens=feat_lens.to(torch.long),
            ctc_logits=logits,
            main_hidden=main_hidden if return_main_hidden else None,
        )

    def _layer_reference(self, layer: nn.Module, x: Tensor, ctx: dict) -> Tensor:
        residual = x
        xn = layer.norm1(x)
        attn_out = self._attn_reference(layer.self_attn, xn, ctx)
        if layer.in_size == layer.size:
            x = residual + layer.dropout(attn_out)
        else:
            # first layer: 560 -> 512 projection, no residual
            x = layer.dropout(attn_out)
        residual = x
        xn = layer.norm2(x)
        x = residual + layer.dropout(layer.feed_forward(xn))
        return x

    def _attn_reference(self, attn: nn.Module, x: Tensor, ctx: dict) -> Tensor:
        b, t, _ = x.shape
        h, dk = attn.h, attn.d_k
        qkv = attn.linear_q_k_v(x)
        q, k, v = qkv.split(h * dk, dim=-1)
        q_h = q.view(b, t, h, dk).transpose(1, 2)
        k_h = k.view(b, t, h, dk).transpose(1, 2)
        v_h = v.view(b, t, h, dk).transpose(1, 2)

        fsmn = self._fsmn_reference(attn, v, ctx)  # [B, T, D]

        scores = torch.matmul(q_h * (dk ** -0.5), k_h.transpose(-2, -1))
        neg = ~ctx["allow"][:, None, :, :]
        scores = scores.masked_fill(neg, -float("inf"))
        p = torch.softmax(scores, dim=-1).masked_fill(neg, 0.0)
        p = attn.dropout(p)
        out = torch.matmul(p, v_h).transpose(1, 2).reshape(b, t, h * dk)
        out = attn.linear_out(out)
        out = out * ctx["valid"].unsqueeze(-1).to(out.dtype)
        return out + fsmn

    def _fsmn_reference(self, attn: nn.Module, v: Tensor, ctx: dict) -> Tensor:
        b, t, d = v.shape
        cfg = ctx["conv"]
        v_masked = v * ctx["valid"].unsqueeze(-1).to(v.dtype)
        if cfg["mode"] == "full":
            # exactly the pretrained forward_fsmn: whole-sequence depthwise conv
            padded = F.pad(v_masked.transpose(1, 2), (cfg["left"], cfg["right"]))
            conv = attn.fsmn_block(padded).transpose(1, 2)
        else:
            # one depthwise conv over all block windows stacked together
            zero = v_masked.new_zeros(b, 1, d)
            padded = torch.cat([v_masked, zero], dim=1)  # [B, T+1, D], slot T == zeros
            flat = padded.reshape(b * (t + 1), d)
            base = (torch.arange(b, device=v.device) * (t + 1))[:, None]
            idx = (cfg["win_idx"] + base).reshape(-1)  # [B*nb*maxwin]
            win = flat[idx].view(b, cfg["nb"], cfg["maxwin"], d)
            conv_in = win.permute(0, 1, 3, 2).reshape(
                b * cfg["nb"], d, cfg["maxwin"]
            )
            conv_out = attn.fsmn_block(conv_in)  # [B*nb, D, max_k]
            conv_flat = (
                conv_out.reshape(b, cfg["nb"], d, cfg["max_k"])
                .permute(0, 1, 3, 2)
                .reshape(b, cfg["nb"] * cfg["max_k"], d)
            )
            out_idx = cfg["out_idx"][..., None].expand(b, t, d)
            conv = torch.gather(conv_flat, 1, out_idx)
        fsmn = conv + v_masked
        fsmn = attn.dropout(fsmn)
        fsmn = fsmn * ctx["valid"].unsqueeze(-1).to(fsmn.dtype)
        return fsmn

    # -- block-by-block reference (numerically aligned with online) ---------
    def _forward_reference_block(self, feats, feat_lens, block_lens, tier_frames,
                                 with_ctc=True, return_main_hidden=False,
                                 tier_per_block=None, attention_mode=None,
                                 history_multiplier=None):
        """Stateless block-by-block recomputation of the chunked reference.

        Semantics match ``forward_reference``: the block plan defines chunk
        boundaries, each query sees the configured k*C frame history of its block, and the
        convolution keeps real left context with zero padding past the block's
        right edge.  Execution is per block so every matmul, softmax and
        convolution uses the same tensor shapes as the online path; float32
        reduction order then matches and the two paths can be compared
        elementwise.  No state is carried between calls.
        """
        feats = feats.to(dtype=self.dtype)
        b, t, _ = feats.shape
        if b != 1:
            raise ValueError("block execution supports batch size 1")
        lens = [int(v) for v in block_lens[0].tolist() if int(v) > 0]
        if sum(lens) != int(feat_lens[0]) or sum(lens) != t:
            raise ValueError("block lengths must cover the feature frames")
        if tier_per_block is not None:
            tiers = [int(v) for v, n in zip(tier_per_block[0].tolist(), block_lens[0].tolist()) if int(n) > 0]
        else:
            tiers = [int(tier_frames[0])] * len(lens)
        mode = self._normalize_attention_mode(
            self.attention_mode if attention_mode is None else attention_mode
        )
        hist_mult = self.history_multiplier if history_multiplier is None else self._validate_history_multiplier(history_multiplier)
        if mode == "full":
            raise ValueError("execution='block' supports causal or block_bidirectional attention only")
        x = self._add_positions(feats, 0)
        kv = [(None, None)] * self.n_attn_layers
        fs = [None] * self.n_attn_layers
        main_parts, out_parts = [], []
        pos = 0
        for n, tier in zip(lens, tiers):
            xb = x[:, pos:pos + n]
            for idx, layer in enumerate(self.layers):
                xb = self._layer_block(layer, xb, idx, pos, n, tier, kv, fs, mode, hist_mult)
            xb = self.model.encoder.after_norm(xb)
            main_parts.append(xb)
            for j, layer in enumerate(self.tp_layers):
                xb = self._layer_block(
                    layer, xb, len(self.layers) + j, pos, n, tier, kv, fs, mode, hist_mult
                )
            xb = self.model.encoder.tp_norm(xb)
            out_parts.append(xb)
            pos += n
        hidden = torch.cat(out_parts, dim=1)
        return EncoderOutput(
            hidden=hidden,
            out_lens=feat_lens.to(torch.long),
            ctc_logits=self.model.ctc.ctc_lo(hidden) if with_ctc else None,
            main_hidden=torch.cat(main_parts, dim=1) if return_main_hidden else None,
        )

    def _layer_block(self, layer, x, idx, start, n, tier, kv, fs,
                     attention_mode=None, history_multiplier=None):
        residual = x
        attn_out = self._attn_block(
            layer.self_attn,
            layer.norm1(x),
            idx,
            start,
            n,
            tier,
            kv,
            fs,
            attention_mode=attention_mode,
            history_multiplier=history_multiplier,
        )
        if layer.in_size == layer.size:
            x = residual + layer.dropout(attn_out)
        else:
            x = layer.dropout(attn_out)
        residual = x
        return residual + layer.dropout(layer.feed_forward(layer.norm2(x)))

    def _attn_block(
        self,
        attn,
        x,
        idx,
        start,
        n,
        tier,
        kv,
        fs,
        attention_mode=None,
        history_multiplier=None,
    ):
        b, t, _ = x.shape
        h, dk = attn.h, attn.d_k
        q, k, v = attn.linear_q_k_v(x).split(h * dk, dim=-1)
        q_h = q.view(b, t, h, dk).transpose(1, 2)
        k_h = k.view(b, t, h, dk).transpose(1, 2)
        v_h = v.view(b, t, h, dk).transpose(1, 2)

        left = int(attn.pad_fn.padding[0])
        right = int(attn.pad_fn.padding[1])
        prev = fs[idx]
        v_left = prev if prev is not None else v.new_zeros(b, 0, D_MODEL)
        if v_left.shape[1] < left:
            v_left = torch.cat([v_left.new_zeros(b, left - v_left.shape[1], D_MODEL), v_left], dim=1)
        conv_in = torch.cat([v_left, v], dim=1)
        fs[idx] = conv_in[:, -left:]
        padded = F.pad(conv_in.transpose(1, 2), (0, right))
        conv = attn.fsmn_block(padded).transpose(1, 2)
        fsmn = attn.dropout(conv + v)

        k_prev, v_prev = kv[idx]
        if k_prev is None:
            k_hist = k_h[:, :, :0, :]
            v_hist = v_h[:, :, :0, :]
        else:
            k_hist, v_hist = k_prev, v_prev
        k_all = torch.cat([k_hist, k_h], dim=2)
        v_all = torch.cat([v_hist, v_h], dim=2)
        mode = self._normalize_attention_mode(
            self.attention_mode if attention_mode is None else attention_mode
        )
        hist_mult = self.history_multiplier if history_multiplier is None else self._validate_history_multiplier(history_multiplier)
        if mode == "full":
            raise ValueError("_attn_block supports causal or block_bidirectional attention only")
        lower = max(0, start - attention_history(hist_mult * tier, self.history_floor_frames))
        k_win = k_all[:, :, lower:, :]
        v_win = v_all[:, :, lower:, :]
        key_pos = torch.arange(lower, start + t, device=x.device)
        q_pos = torch.arange(start, start + t, device=x.device)
        if mode == "causal":
            upper = q_pos[:, None] + 1
        else:
            upper = torch.full_like(q_pos[:, None], start + t)
        allow = (key_pos[None, :] >= lower) & (key_pos[None, :] < upper)
        scores = torch.matmul(q_h * (dk ** -0.5), k_win.transpose(-2, -1))
        neg = ~allow[None, None, :, :]
        scores = scores.masked_fill(neg, -float("inf"))
        p = torch.softmax(scores, dim=-1).masked_fill(neg, 0.0)
        out = torch.matmul(p, v_win).transpose(1, 2).reshape(b, t, h * dk)
        kv[idx] = (k_all, v_all)
        return attn.linear_out(out) + fsmn

    # -- online (cached) forward ------------------------------------------
    def init_state(
        self,
        batch_size: int = 1,
        tier_frames: int = 11,
        max_tier_frames: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        attention_mode: Optional[str] = None,
        history_multiplier: Optional[int] = None,
    ) -> StreamState:
        """Create an empty state.

        tier_frames:       C in feature frames for the sentence (5..16).
        max_tier_frames:   capacity in feature frames; attention cache holds
                           max(history_multiplier*max_tier_frames, history_floor_frames) frames.  None -> tier_frames.
        """
        dev = device or self.device
        dt = dtype or self.dtype
        mode = self._normalize_attention_mode(
            self.attention_mode if attention_mode is None else attention_mode
        )
        hist_mult = self.history_multiplier if history_multiplier is None else self._validate_history_multiplier(history_multiplier)
        max_tier = int(max_tier_frames or tier_frames)
        if max_tier < 1:
            raise ValueError("max_tier_frames must be positive")
        if tier_frames < 1:
            raise ValueError("tier_frames must be positive")
        if tier_frames > max_tier:
            raise ValueError("tier_frames must be <= max_tier_frames")
        h, dk = N_HEADS, D_MODEL // N_HEADS
        n_rec = batch_size
        attn = [
            (
                torch.zeros(n_rec, h, 0, dk, device=dev, dtype=dt),
                torch.zeros(n_rec, h, 0, dk, device=dev, dtype=dt),
            )
            for _ in range(self.n_attn_layers)
        ]
        fsmn = [
            torch.zeros(n_rec, 0, D_MODEL, device=dev, dtype=dt)
            for _ in range(self.n_attn_layers)
        ]
        return StreamState(
            attn=attn,
            fsmn=fsmn,
            fsmn_len=[0] * self.n_attn_layers,
            n_frames=0,
            tier_frames=int(tier_frames),
            max_hist_frames=attention_history(hist_mult * max_tier, self.history_floor_frames),
            max_tier_frames=max_tier,
            history_multiplier=hist_mult,
            attention_mode=mode,
            pos_offset=self.pos_offset,
            finished=False,
            batch_size=batch_size,
            dtype=dt,
            device=dev,
        )

    def forward_online(
        self,
        feats_new: Tensor,
        state: StreamState,
        is_final: bool = False,
        with_ctc: bool = True,
        tier_frames: Optional[int] = None,
        attention_mode: Optional[str] = None,
        history_multiplier: Optional[int] = None,
    ) -> EncoderOutput:
        """Online cached forward for the newly arrived feature frames.

        feats_new: [B, T_new, 560] new feature frames only (contiguous in time).
        state:     updated in place; caches receive this block's K/V and FSMN
                   inputs.  ``is_final=True`` clears the caches afterwards.
        tier_frames: optional per-block tier switch (<= max_tier_frames).

        Returns only this block's outputs; already returned blocks can never be
        changed because nothing from the future enters the computation.
        """
        if state.finished:
            raise RuntimeError("state is finished; call state.reset() or create a new state")
        b, t_new, _ = feats_new.shape
        if b != state.batch_size:
            raise ValueError(f"batch {b} != state batch {state.batch_size}")
        if attention_mode is not None:
            mode = self._normalize_attention_mode(attention_mode)
            if mode != state.attention_mode:
                raise ValueError(
                    "attention_mode must be fixed when a stream state is created "
                    f"(state={state.attention_mode}, requested={mode})"
                )
        if history_multiplier is not None:
            hist_mult = self._validate_history_multiplier(history_multiplier)
            if hist_mult != state.history_multiplier:
                raise ValueError(
                    "history_multiplier must be fixed when a stream state is created "
                    f"(state={state.history_multiplier}, requested={hist_mult})"
                )
        if tier_frames is not None:
            if tier_frames < 1 or tier_frames > (state.max_tier_frames or state.max_hist_frames // state.history_multiplier):
                raise ValueError("per-block tier exceeds max_tier_frames")
            state.tier_frames = int(tier_frames)
        if t_new == 0:
            # A final packet may carry audio that does not complete a new
            # feature frame (e.g. a 5 ms tail after 300 ms blocks).  Every
            # frame was already committed when its block completed, so there
            # is nothing pending: return a well-formed empty result and, when
            # this is the end of the stream, close it.
            empty = feats_new.new_zeros
            logits = empty((b, 0, int(self.model.ctc.ctc_lo.out_features))) if with_ctc else None
            out = EncoderOutput(
                hidden=empty((b, 0, D_MODEL)),
                out_lens=torch.zeros((b,), dtype=torch.long, device=feats_new.device),
                ctc_logits=logits,
            )
            if is_final:
                state.finished = True
                state.clear_caches()
            return out
        x = self._add_positions(feats_new, state.n_frames)
        valid = torch.ones(b, t_new, device=feats_new.device, dtype=feats_new.dtype)
        ctx = dict(
            valid=valid,
            n_start=state.n_frames,
            tier=state.tier_frames,
            attention_mode=state.attention_mode,
            history_multiplier=state.history_multiplier,
        )
        for idx, layer in enumerate(self.layers):
            x = self._layer_online(layer, x, ctx, state, idx)
        x = self.model.encoder.after_norm(x)
        main_hidden = x
        for j, layer in enumerate(self.tp_layers):
            x = self._layer_online(layer, x, ctx, state, len(self.layers) + j)
        x = self.model.encoder.tp_norm(x)
        state.n_frames += t_new
        logits = self.model.ctc.ctc_lo(x) if with_ctc else None
        out = EncoderOutput(
            hidden=x,
            out_lens=torch.full((b,), t_new, dtype=torch.long, device=feats_new.device),
            ctc_logits=logits,
            main_hidden=main_hidden,
        )
        if is_final:
            state.finished = True
            state.clear_caches()
        return out

    def _layer_online(
        self, layer: nn.Module, x: Tensor, ctx: dict, state: StreamState, idx: int
    ) -> Tensor:
        residual = x
        xn = layer.norm1(x)
        attn_out = self._attn_online(layer.self_attn, xn, ctx, state, idx)
        if layer.in_size == layer.size:
            x = residual + layer.dropout(attn_out)
        else:
            x = layer.dropout(attn_out)
        residual = x
        xn = layer.norm2(x)
        x = residual + layer.dropout(layer.feed_forward(xn))
        return x

    def _attn_online(
        self, attn: nn.Module, x: Tensor, ctx: dict, state: StreamState, idx: int
    ) -> Tensor:
        b, t, _ = x.shape
        h, dk = attn.h, attn.d_k
        qkv = attn.linear_q_k_v(x)
        q, k, v = qkv.split(h * dk, dim=-1)
        q_h = q.view(b, t, h, dk).transpose(1, 2)
        k_h = k.view(b, t, h, dk).transpose(1, 2)
        v_h = v.view(b, t, h, dk).transpose(1, 2)

        # ---------- FSMN convolution with left cache, right zero pad -------
        left = int(attn.pad_fn.padding[0])
        right = int(attn.pad_fn.padding[1])
        cache = state.fsmn[idx]  # [B, Lc, D], Lc <= left
        lc = int(cache.shape[1])
        if lc < left:
            pad = torch.zeros(b, left - lc, D_MODEL, device=x.device, dtype=x.dtype)
            v_left = torch.cat([pad, cache], dim=1)
        else:
            v_left = cache
        v_pad = torch.cat([v_left, v], dim=1)  # [B, left + t, D]
        v_pad = F.pad(v_pad.transpose(1, 2), (0, right))  # [B, D, left+t+right]
        conv = attn.fsmn_block(v_pad).transpose(1, 2)  # [B, t, D]
        fsmn = conv + v
        fsmn = attn.dropout(fsmn)
        # Keep only the last ``left`` real value frames.  Most online blocks
        # have at least ``left`` frames, so this stores a view into ``v`` and
        # avoids a second concatenation.  Short blocks retain the exact legacy
        # cache contents with one small concatenate.
        if left == 0:
            new_cache = v[:, :0]
        elif t >= left:
            new_cache = v[:, -left:]
        elif lc + t <= left:
            new_cache = torch.cat([cache, v], dim=1)
        else:
            new_cache = torch.cat([cache[:, -(left - t):], v], dim=1)
        state.fsmn[idx] = new_cache
        state.fsmn_len[idx] = int(new_cache.shape[1])

        # ---------- bounded attention with configurable left history -------
        k_cache, v_cache = state.attn[idx]
        lk = int(k_cache.shape[2])
        s = int(ctx["n_start"])
        dev = x.device
        mode = self._normalize_attention_mode(ctx.get("attention_mode", state.attention_mode))
        hist_mult = self._validate_history_multiplier(
            ctx.get("history_multiplier", state.history_multiplier)
        )
        if mode == "full":
            raise ValueError("online execution cannot use attention_mode='full' because future blocks are unavailable")
        lower = max(0, s - attention_history(hist_mult * int(ctx["tier"]), self.history_floor_frames))
        # Only frames in [lower, s + t) can be visible.  Slicing the cache to
        # that window keeps the matmul and softmax reduction widths equal to
        # the block-by-block reference, so float32 accumulation order matches.
        off = max(0, lower - (s - lk))
        # Build the concatenated history once.  The previous implementation
        # built this tensor again for the cache update below.  Slicing views
        # preserves the exact attention operands while removing one K/V copy.
        k_full = torch.cat([k_cache, k_h], dim=2)
        v_full = torch.cat([v_cache, v_h], dim=2)
        k_all = k_full[:, :, off:, :]
        v_all = v_full[:, :, off:, :]
        key_pos = torch.arange(s - lk + off, s + t, device=dev)
        q_pos = torch.arange(s, s + t, device=dev)
        if mode == "causal":
            upper = q_pos[:, None] + 1
        else:
            # Every query in this submitted block can read every key in the
            # same block.  The next block is never in k_all yet.
            upper = torch.full_like(q_pos[:, None], s + t)
        allow = (key_pos[None, :] >= lower) & (key_pos[None, :] < upper)
        scores = torch.matmul(q_h * (dk ** -0.5), k_all.transpose(-2, -1))
        neg = ~allow[None, None, :, :]
        scores = scores.masked_fill(neg, -float("inf"))
        p = torch.softmax(scores, dim=-1).masked_fill(neg, 0.0)
        p = attn.dropout(p)
        out = torch.matmul(p, v_all).transpose(1, 2).reshape(b, t, h * dk)
        out = attn.linear_out(out)

        # ---------- cache update (trim to k*max_tier frames) ---------------
        keep = state.max_hist_frames
        if keep > 0:
            k_next = k_full[:, :, -keep:, :]
            v_next = v_full[:, :, -keep:, :]
        else:
            k_next = k_full[:, :, :0, :]
            v_next = v_full[:, :, :0, :]
        state.attn[idx] = (k_next, v_next)
        return out + fsmn

    # -- convenience wrappers ---------------------------------------------
    def forward_online_blocks(
        self,
        feats: Tensor,
        block_lens: Sequence[int] | Tensor,
        tier_frames: int,
        with_ctc: bool = True,
        max_tier_frames: Optional[int] = None,
        attention_mode: Optional[str] = None,
        history_multiplier: Optional[int] = None,
    ) -> Tuple[List[EncoderOutput], Tensor, Optional[Tensor]]:
        """Run the online path over a whole utterance (B must be 1).

        Returns (per-block outputs, concatenated hidden [1, T, 512],
        concatenated CTC logits [1, T, V] or None).
        """
        if feats.dim() == 2:
            feats = feats[None]
        b, total, _ = feats.shape
        if b != 1:
            raise ValueError("forward_online_blocks supports B=1; loop over the batch")
        if isinstance(block_lens, Tensor):
            lens = block_lens.cpu().tolist()
        else:
            lens = list(block_lens)
        if sum(lens) != total:
            raise ValueError(f"block_lens sum {sum(lens)} != total frames {total}")
        state = self.init_state(
            batch_size=1,
            tier_frames=tier_frames,
            max_tier_frames=max_tier_frames or tier_frames,
            device=feats.device,
            dtype=feats.dtype,
            attention_mode=attention_mode,
            history_multiplier=history_multiplier,
        )
        outs: List[EncoderOutput] = []
        if not lens:
            # Keep the public wrapper well-defined for an empty utterance.
            # The explicit empty final packet exercises the same close path as
            # a real frontend flush that emits zero frames.
            out = self.forward_online(feats, state, is_final=True, with_ctc=with_ctc)
            return [out], out.hidden, out.ctc_logits
        pos = 0
        for i, ln in enumerate(lens):
            chunk = feats[:, pos : pos + ln]
            out = self.forward_online(
                chunk, state, is_final=(i == len(lens) - 1), with_ctc=with_ctc
            )
            outs.append(out)
            pos += ln
        hidden = torch.cat([o.hidden for o in outs], dim=1)
        logits = None
        if with_ctc:
            logits = torch.cat([o.ctc_logits for o in outs], dim=1)
        return outs, hidden, logits

    # -- CTC helpers ------------------------------------------------------
    def ctc_log_probs(self, ctc_logits: Tensor, chunk: int = 2048) -> Tensor:
        """log_softmax over the vocabulary in time chunks (memory friendly)."""
        outs = []
        for i in range(0, ctc_logits.shape[1], chunk):
            outs.append(F.log_softmax(ctc_logits[:, i : i + chunk].float(), dim=-1))
        return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]

    def ctc_loss(
        self,
        ctc_logits: Tensor,
        out_lens: Tensor,
        targets: Tensor,
        target_lens: Tensor,
        reduction: str = "sum",
    ) -> Tensor:
        """CTC loss against token ids (blank = 0), log-softmax computed here.

        targets: [B, U] padded token ids; target_lens: [B].
        reduction='sum' returns the summed loss over the batch (the original
        length-normalised objective divides by (target_lens+1).sum()).
        """
        log_probs = self.ctc_log_probs(ctc_logits)  # [B, T, V]
        return F.ctc_loss(
            log_probs.transpose(0, 1),
            targets,
            out_lens.to(torch.long),
            target_lens.to(torch.long),
            blank=self.blank_id,
            reduction=reduction,
            zero_infinity=True,
        )

    # -- small utilities used by the alignment protocol / tests ------------
    @staticmethod
    def split_blocks(tensor: Tensor, block_lens: Sequence[int]) -> List[Tensor]:
        """Split [1, T, ...] (or [T, ...]) into per-block tensors."""
        outs = []
        pos = 0
        for ln in block_lens:
            outs.append(tensor[pos : pos + ln] if tensor.dim() == 1 else tensor[:, pos : pos + ln])
            pos += ln
        return outs


# ---------------------------------------------------------------------------
# state serialization helpers (checkpointing of the caches is not needed for
# training; these are for debugging / hand-off)
# ---------------------------------------------------------------------------
def state_to_cpu(state: StreamState) -> dict:
    return dict(
        n_frames=state.n_frames,
        tier_frames=state.tier_frames,
        max_hist_frames=state.max_hist_frames,
        max_tier_frames=state.max_tier_frames,
        history_multiplier=state.history_multiplier,
        attention_mode=state.attention_mode,
        pos_offset=state.pos_offset,
        finished=state.finished,
        attn=[(k.cpu(), v.cpu()) for k, v in state.attn],
        fsmn=[f.cpu() for f in state.fsmn],
        fsmn_len=list(state.fsmn_len),
    )


