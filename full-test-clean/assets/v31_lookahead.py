"""Commit-only streaming and an independent, differentiable packed-block reference."""
from dataclasses import dataclass
from typing import Optional

import torch
from torch.nn import functional as F

from packed_plan import build_plan
from history_policy import attention_history
from v31_stream import EncoderOutput, SenseVoiceStream, StreamState


@dataclass
class BufferedState(StreamState):
    pending_features: Optional[torch.Tensor] = None

    def clear_caches(self):
        self.pending_features = None
        return super().clear_caches()

    def detach(self):
        if self.pending_features is not None:
            self.pending_features = self.pending_features.detach()
        return super().detach()


def gather_slots(values, indices):
    # The dedicated zero row supplies padding without a gradient to real frames.
    flat = values.reshape(-1, values.size(-1))
    # In this augmented tensor index -1 always addresses the appended zero.
    return torch.cat((flat, flat.new_zeros(1, flat.size(-1))))[indices]


class Lookahead(SenseVoiceStream):
    def __init__(self, baseline, lookahead_frames=0):
        super().__init__(baseline.model, baseline.pos_offset, baseline.info,
                         baseline.attention_mode, baseline.history_multiplier, baseline.history_floor_frames)
        if not isinstance(lookahead_frames, int) or lookahead_frames < 0:
            raise ValueError("lookahead_frames must be a nonnegative integer")
        self.baseline = baseline
        self.right_context = lookahead_frames
        if lookahead_frames and (self.history_multiplier != 3 or
                                 self.attention_mode != "block_bidirectional"):
            raise ValueError("lookahead requires the frozen block-bidirectional k=3 configuration")

    def forward_reference(self, feats, feat_lens, block_lens, tier_frames,
                          with_ctc=True, return_main_hidden=False, **options):
        if not self.right_context:
            return self.baseline.forward_reference(
                feats, feat_lens, block_lens, tier_frames, with_ctc,
                return_main_hidden, **options)
        supported = dict(execution="vectorized", attention_mode=self.attention_mode,
                         history_multiplier=3, conv_mode="streaming", tier_per_block=None)
        if any(k not in supported or v not in (None, supported[k])
               for k, v in options.items()):
            raise ValueError("unsupported lookahead reference mode")
        left, right = self.layers[0].self_attn.pad_fn.padding
        ctx = build_plan(feat_lens.tolist(), block_lens.tolist(), tier_frames.tolist(),
                         self.right_context, left, feats.size(1), feats.device, self.history_floor_frames)
        if not ctx["source"].numel():
            hidden = feats.new_zeros(*feats.shape[:2], self.d_model)
            logits = self.model.ctc.ctc_lo(hidden) if with_ctc else None
            return EncoderOutput(hidden, feat_lens.long(), logits,
                                 hidden if return_main_hidden else None)
        ctx["right"] = right
        ctx["masked"] = (ctx["keys"][:, None, None, :] < 0)
        x = gather_slots(self._add_positions(feats.to(self.dtype), 0), ctx["source"])
        for layer in self.layers:
            x = self._layer_reference(layer, x, ctx)
        x = self.model.encoder.after_norm(x)
        main = gather_slots(x, ctx["output"]) if return_main_hidden else None
        for layer in self.tp_layers:
            x = self._layer_reference(layer, x, ctx)
        hidden = gather_slots(self.model.encoder.tp_norm(x), ctx["output"])
        logits = self.model.ctc.ctc_lo(hidden) if with_ctc else None
        return EncoderOutput(hidden, feat_lens.long(), logits, main)

    def _attn_reference(self, attn, x, ctx):
        q, k, v = attn.linear_q_k_v(x).chunk(3, dim=-1)
        def heads(tensor):
            return tensor.unflatten(-1, (attn.h, attn.d_k)).transpose(1, 2)
        keys = heads(gather_slots(k, ctx["keys"]))
        values = heads(gather_slots(v, ctx["keys"]))
        scores = (heads(q) * attn.d_k ** -0.5) @ keys.transpose(-2, -1)
        probs = attn.dropout(scores.masked_fill(ctx["masked"], -torch.inf).softmax(-1))
        attended = (probs @ values).transpose(1, 2).flatten(2)
        # For short blocks the unused part of the work window is already zero.
        conv = gather_slots(v, ctx["conv"]).transpose(1, 2)
        memory = attn.fsmn_block(F.pad(conv, (0, ctx["right"]))).transpose(1, 2)
        return attn.linear_out(attended) + attn.dropout(memory + v)

    def init_state(self, *args, **kwargs):
        state = self.baseline.init_state(*args, **kwargs)
        if self.right_context:
            if state.history_multiplier != 3 or state.attention_mode != self.attention_mode:
                raise ValueError("state must use block-bidirectional attention and k=3")
            return BufferedState(**vars(state))
        return state

    def _attn_online(self, attn, x, ctx, state, idx):
        q, k, v = attn.linear_q_k_v(x).chunk(3, dim=-1)
        c = ctx["commit"]
        def heads(tensor):
            return tensor.unflatten(-1, (attn.h, attn.d_k)).transpose(1, 2)
        old_k, old_v = state.attn[idx]
        all_k = torch.cat((old_k, heads(k)), dim=2)
        all_v = torch.cat((old_v, heads(v)), dim=2)
        begin = max(0, old_k.size(2) - attention_history(3 * state.tier_frames, self.history_floor_frames))
        end = old_k.size(2) + c
        keep_from = max(0, end - state.max_hist_frames)
        scores = (heads(q) * attn.d_k ** -0.5) @ all_k[:, :, begin:].transpose(-2, -1)
        attended = (attn.dropout(scores.softmax(-1)) @ all_v[:, :, begin:]).transpose(1, 2).flatten(2)
        state.attn[idx] = (all_k[:, :, keep_from:end].clone(), all_v[:, :, keep_from:end].clone())

        left, right = attn.pad_fn.padding
        previous = state.fsmn[idx]
        inputs = torch.cat((previous, v), dim=1)
        padded = F.pad(inputs.transpose(1, 2), (left - previous.size(1), right))
        memory = attn.fsmn_block(padded).transpose(1, 2)
        end = previous.size(1) + c
        state.fsmn[idx] = inputs[:, max(0, end - left):end].clone()
        state.fsmn_len[idx] = state.fsmn[idx].size(1)
        return attn.linear_out(attended) + attn.dropout(memory + v)

    def _window(self, frames, commit, state, with_ctc):
        x = self._add_positions(frames, state.n_frames)
        ctx = {"commit": commit}
        for i, layer in enumerate(self.layers):
            x = self._layer_online(layer, x, ctx, state, i)
        x = self.model.encoder.after_norm(x)
        main = x[:, :commit].clone()
        for i, layer in enumerate(self.tp_layers, len(self.layers)):
            x = self._layer_online(layer, x, ctx, state, i)
        hidden = self.model.encoder.tp_norm(x[:, :commit])
        state.n_frames += commit
        logits = self.model.ctc.ctc_lo(hidden) if with_ctc else None
        return EncoderOutput(hidden, frames.new_full((frames.size(0),), commit, dtype=torch.long),
                             logits, main)

    def forward_online(self, feats_new, state, is_final=False, with_ctc=True,
                       tier_frames=None, attention_mode=None, history_multiplier=None):
        if not self.right_context:
            return self.baseline.forward_online(feats_new, state, is_final, with_ctc,
                                                tier_frames, attention_mode, history_multiplier)
        if state.finished:
            raise RuntimeError("stream has already finished")
        if (tier_frames not in (None, state.tier_frames) or
                history_multiplier not in (None, 3) or
                attention_mode not in (None, state.attention_mode)):
            raise ValueError("lookahead stream settings must be fixed per utterance")
        if feats_new.ndim != 3 or feats_new.size(0) != state.batch_size or feats_new.size(2) != self.feat_dim:
            raise ValueError("expected [batch_size, time, feature_dim]")
        queue = feats_new if state.pending_features is None else torch.cat(
            (state.pending_features, feats_new), dim=1)
        outputs = []
        tier = state.tier_frames
        while queue.size(1) >= tier + self.right_context or (is_final and queue.size(1)):
            commit = min(tier, queue.size(1))
            outputs.append(self._window(queue[:, :tier + self.right_context], commit, state, with_ctc))
            queue = queue[:, commit:]
        state.pending_features = queue.clone() if queue.size(1) else None
        if is_final:
            state.finished = True
            state.clear_caches()
        if not outputs:
            empty = feats_new.new_empty(state.batch_size, 0, self.d_model)
            logits = feats_new.new_empty(state.batch_size, 0, self.vocab_size) if with_ctc else None
            return EncoderOutput(empty, feats_new.new_zeros(state.batch_size, dtype=torch.long), logits, empty)
        if len(outputs) == 1:
            return outputs[0]
        return EncoderOutput(torch.cat([o.hidden for o in outputs], 1),
                             sum(o.out_lens for o in outputs),
                             torch.cat([o.ctc_logits for o in outputs], 1) if with_ctc else None,
                             torch.cat([o.main_hidden for o in outputs], 1))
