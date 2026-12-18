"""Fast NPU Qwen2 inference engine: fused Ascend ops + Static KV Cache + torchair GE graph.

Supports greedy (num_beams=1) and beam search (num_beams>=2) from ``inputs_embeds``
prefixes, exact dynamic budget & loop guards, EOS/WAIT stop tokens, and fast
shared-prefix candidate rescoring. Falls back cleanly on CPU for unit tests.
"""

from __future__ import annotations

import threading
import time
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import torchair
except ImportError:
    torchair = None


def banned_loop_tokens(
    seq: Sequence[int],
    stop_ids: set[int],
    short_period_max: int = 2,
    short_repeat_limit: int = 3,
    long_period_max: int = 20,
) -> set[int]:
    """Exact token-level loop detector matching PerSampleBudgetAndLoopProcessor."""
    length = len(seq)
    if length < 3 or seq[-1] in stop_ids:
        return set()
    banned: set[int] = set()
    for p in range(1, short_period_max + 1):
        need = p * short_repeat_limit
        if length >= need:
            unit = seq[length - p : length]
            if all(
                seq[length - (k + 1) * p : length - k * p] == unit
                for k in range(1, short_repeat_limit)
            ):
                banned.add(unit[0])
    max_p = min(long_period_max, (length - 2) // 2)
    for p in range(short_period_max + 1, max_p + 1):
        seg_len = 2 * p + 2
        if length >= seg_len:
            start = length - seg_len
            ok = True
            for i in range(start + p, length):
                if seq[i] != seq[i - p]:
                    ok = False
                    break
            if ok:
                banned.add(seq[length - p])
    banned.difference_update(stop_ids)
    return banned


def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)).to(dtype) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


def _swiglu_ref(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


class FastQwenEngine(nn.Module):
    """Fused Qwen2 prefill + Static KV Cache + torchair GE single-token decode engine."""

    engines = ("hf", "fused-eager", "fused-ge")

    def __init__(
        self,
        hf_llm: nn.Module,
        tokenizer,
        *,
        max_batch_size: int = 1,
        max_cache_len: int = 1024,
        compile_graph: bool = True,
    ):
        super().__init__()
        if max_batch_size < 1 or max_cache_len < 64:
            raise ValueError("max_batch_size >= 1 and max_cache_len >= 64 are required")
        self.hf_llm = hf_llm
        self.tokenizer = tokenizer
        self.cfg = hf_llm.config
        self.device = next(hf_llm.parameters()).device
        self.dtype = next(hf_llm.parameters()).dtype
        self.is_npu = self.device.type == "npu" and torch_npu is not None
        self.max_batch_size = int(max_batch_size)
        self.max_cache_len = int(max_cache_len)

        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = int(self.cfg.hidden_size) // self.num_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.eps = float(self.cfg.rms_norm_eps)

        self.embed_tokens = hf_llm.model.embed_tokens
        self.norm_weight = hf_llm.model.norm.weight.detach()
        self.lm_head = hf_llm.lm_head

        # Precompute fused QKV & Gate+Up weights once (stable device addresses for frozen_parameter).
        self.in_norm_weights: list[torch.Tensor] = []
        self.post_norm_weights: list[torch.Tensor] = []
        self.qkv_weights: list[torch.Tensor] = []
        self.qkv_biases: list[torch.Tensor | None] = []
        self.o_proj_weights: list[torch.Tensor] = []
        self.gate_up_weights: list[torch.Tensor] = []
        self.down_proj_weights: list[torch.Tensor] = []

        for layer in hf_llm.model.layers:
            attn = layer.self_attn
            mlp = layer.mlp
            self.in_norm_weights.append(layer.input_layernorm.weight.detach())
            self.post_norm_weights.append(layer.post_attention_layernorm.weight.detach())
            self.qkv_weights.append(
                torch.cat(
                    (attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()),
                    dim=0,
                ).contiguous()
            )
            if attn.q_proj.bias is not None:
                self.qkv_biases.append(
                    torch.cat(
                        (attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()),
                        dim=0,
                    ).contiguous()
                )
            else:
                self.qkv_biases.append(None)
            self.o_proj_weights.append(attn.o_proj.weight.detach())
            self.gate_up_weights.append(
                torch.cat((mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()), dim=0).contiguous()
            )
            self.down_proj_weights.append(mlp.down_proj.weight.detach())

        # Precompute RoPE cos/sin table [max_cache_len, head_dim].
        rotary = hf_llm.model.rotary_emb
        inv_freq = rotary.inv_freq.detach().float().to(self.device)
        attn_scale = float(getattr(rotary, "attention_scaling", 1.0))
        positions = torch.arange(self.max_cache_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_table = (emb.cos() * attn_scale).to(self.dtype).contiguous()
        self.sin_table = (emb.sin() * attn_scale).to(self.dtype).contiguous()

        # Precompute additive causal decode mask table: row p has 0 for <= p and min_val for > p.
        min_val = torch.finfo(self.dtype).min
        tri = torch.full((self.max_cache_len, self.max_cache_len), min_val, dtype=self.dtype, device=self.device)
        self.decode_mask_table = torch.triu(tri, diagonal=1).contiguous()
        self._step_pos_buf = torch.zeros((self.max_batch_size,), dtype=torch.long, device=self.device)

        # Static KV cache buffers: [max_batch_size, num_kv_heads, max_cache_len, head_dim].
        self.k_caches = [
            torch.zeros(
                (self.max_batch_size, self.num_kv_heads, self.max_cache_len, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_caches = [
            torch.zeros(
                (self.max_batch_size, self.num_kv_heads, self.max_cache_len, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

        # Track last prefilled prefix tensor by object identity for zero-cost KV reuse.
        self._cached_prefix_len = 0
        self._cached_prefix_logits: torch.Tensor | None = None
        self._cached_prefix_ref: torch.Tensor | None = None
        self._stream_lock = threading.Lock()

        self.compile_requested = bool(compile_graph and self.is_npu and torchair is not None)
        self.compiled_step_fn = None
        self.compile_ms = 0.0
        if self.compile_requested:
            self._setup_torchair_graph()

    def _rms_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.is_npu:
            return torch_npu.npu_rms_norm(x, weight, epsilon=self.eps)[0]
        return _rms_norm_ref(x, weight, self.eps)

    def _rotary(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.is_npu:
            return torch_npu.npu_rotary_mul(x, cos, sin)
        return _apply_rotary_ref(x, cos, sin)

    def _swiglu(self, gate_up: torch.Tensor) -> torch.Tensor:
        if self.is_npu:
            return torch_npu.npu_swiglu(gate_up, dim=-1)
        return _swiglu_ref(gate_up)

    def _decode_step_impl(
        self,
        tok_ids: torch.Tensor,
        pos_1d: torch.Tensor,
    ) -> torch.Tensor:
        """Single-token autoregressive decode step for fixed batch size = self.max_batch_size.

        Args:
            tok_ids: [B, 1] int64 token IDs.
            pos_1d: [B] int64 cache position index (all entries equal to current position).
        Returns:
            logits: [B, vocab_size] in model dtype.
        """
        bs = tok_ids.shape[0]
        h = self.embed_tokens(tok_ids)  # [B, 1, H]
        cos = self.cos_table.index_select(0, pos_1d).view(bs, 1, 1, self.head_dim)
        sin = self.sin_table.index_select(0, pos_1d).view(bs, 1, 1, self.head_dim)
        cmask = self.decode_mask_table.index_select(0, pos_1d[:1]).view(1, 1, 1, self.max_cache_len)

        for idx in range(self.num_layers):
            residual = h
            h = self._rms_norm(h, self.in_norm_weights[idx])
            qkv = F.linear(h, self.qkv_weights[idx], self.qkv_biases[idx])
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

            q = q.view(bs, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bs, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bs, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = self._rotary(q, cos, sin)
            k = self._rotary(k, cos, sin)

            k_cache = self.k_caches[idx]
            v_cache = self.v_caches[idx]
            if self.is_npu:
                torch_npu.scatter_update_(k_cache, pos_1d, k, axis=2)
                torch_npu.scatter_update_(v_cache, pos_1d, v, axis=2)
            else:
                k_cache.index_copy_(2, pos_1d[:1], k)
                v_cache.index_copy_(2, pos_1d[:1], v)

            # GQA without KV repeat_interleave: [B, nkv, groups, hd] @ [B, nkv, hd, L].
            q_g = q.view(bs, self.num_kv_heads, self.kv_groups, self.head_dim)
            attn_scores = torch.matmul(q_g, k_cache.transpose(-2, -1)) * self.scale
            attn_scores = attn_scores + cmask
            attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_out = torch.matmul(attn_probs, v_cache)  # [B, nkv, groups, hd]
            attn_out = attn_out.reshape(bs, 1, self.q_dim)

            h = residual + F.linear(attn_out, self.o_proj_weights[idx])
            residual = h
            h = self._rms_norm(h, self.post_norm_weights[idx])
            gate_up = F.linear(h, self.gate_up_weights[idx])
            h = residual + F.linear(self._swiglu(gate_up), self.down_proj_weights[idx])

        h = self._rms_norm(h, self.norm_weight)
        return self.lm_head(h)[:, 0, :]

    def _setup_torchair_graph(self) -> None:
        ge_cfg = torchair.CompilerConfig()
        if hasattr(ge_cfg.experimental_config, "frozen_parameter"):
            ge_cfg.experimental_config.frozen_parameter = True
        if hasattr(ge_cfg.experimental_config, "keep_inference_input_mutations"):
            ge_cfg.experimental_config.keep_inference_input_mutations = True
        if hasattr(ge_cfg.experimental_config, "tiling_schedule_optimize"):
            ge_cfg.experimental_config.tiling_schedule_optimize = True
        if hasattr(ge_cfg.ge_config, "enable_single_stream"):
            ge_cfg.ge_config.enable_single_stream = True
        npu_backend = torchair.get_npu_backend(compiler_config=ge_cfg)

        @torch.compile(backend=npu_backend, dynamic=False, fullgraph=True)
        def _compiled_step(tok_ids, pos_1d):
            return self._decode_step_impl(tok_ids, pos_1d)

        self.compiled_step_fn = _compiled_step

    @torch.inference_mode()
    def warmup(self, *, warmup_rescore: bool = True) -> float:
        """Compile static decode graph and warm up prefill/rescore NPU kernels before serving."""
        t0 = time.perf_counter()
        dummy_tok = torch.zeros((self.max_batch_size, 1), dtype=torch.long, device=self.device)
        if self.compiled_step_fn is not None:
            _ = self._run_step(dummy_tok, 1)
            _ = self._run_step(dummy_tok, 2)
        else:
            _ = self._run_step(dummy_tok, 1)
        # Warm up fused prefill (npu_prompt_flash_attention, rotary, rms_norm, swiglu) and optional rescore.
        dummy_prefix = torch.zeros((16, int(self.cfg.hidden_size)), dtype=self.dtype, device=self.device)
        _ = self.prefill(dummy_prefix, broadcast_batch=self.max_batch_size)
        if warmup_rescore:
            _ = self.score_candidates_shared_prefix(
                dummy_prefix,
                ["a", "a b", "a b c", "a b c d", "a b c d e", "a b c d e f"],
            )
        if self.is_npu:
            torch.npu.synchronize()
        self.compile_ms = (time.perf_counter() - t0) * 1000.0
        self._cached_prefix_ref = None
        self._cached_prefix_logits = None
        self._cached_prefix_len = 0
        return self.compile_ms

    @torch.inference_mode()
    def _prefill_embeds(
        self,
        embeds: torch.Tensor,
        *,
        logits_from: int,
        broadcast_batch: int = 1,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Append [T, H] at the absolute start_pos. logits_from is relative to these T rows."""
        seq_len = int(embeds.shape[0])
        end = start_pos + seq_len
        if not 0 <= start_pos < end <= self.max_cache_len or not 0 <= logits_from < seq_len:
            raise ValueError(f"Invalid cache span [{start_pos}, {end}) or relative logits_from={logits_from}")
        if not 1 <= broadcast_batch <= self.max_batch_size or (start_pos and broadcast_batch != 1):
            raise ValueError("Only initial prefill can broadcast to multiple slots")

        h = embeds.to(device=self.device, dtype=self.dtype).unsqueeze(0)  # [1, T, H]
        cos = self.cos_table[start_pos:end].view(1, 1, seq_len, self.head_dim)
        sin = self.sin_table[start_pos:end].view(1, 1, seq_len, self.head_dim)
        tri_bool = (
            torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=self.device), diagonal=1)
            if self.is_npu and not start_pos
            else None
        )
        if start_pos:
            # Absolute query i can see all history and the first i+1 new keys.
            mask = self.decode_mask_table[start_pos:end, :end].view(1, 1, 1, seq_len, end)

        for idx in range(self.num_layers):
            residual = h
            h = self._rms_norm(h, self.in_norm_weights[idx])
            qkv = F.linear(h, self.qkv_weights[idx], self.qkv_biases[idx])
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

            q = q.view(1, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(1, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = self._rotary(q, cos, sin)
            k = self._rotary(k, cos, sin)

            self.k_caches[idx][:1, :, start_pos:end, :].copy_(k)
            self.v_caches[idx][:1, :, start_pos:end, :].copy_(v)
            if broadcast_batch > 1:
                self.k_caches[idx][1:broadcast_batch, :, :seq_len, :].copy_(k.expand(broadcast_batch - 1, -1, -1, -1))
                self.v_caches[idx][1:broadcast_batch, :, :seq_len, :].copy_(v.expand(broadcast_batch - 1, -1, -1, -1))

            if start_pos:
                # A rectangular suffix has a different causal diagonal from an
                # independent prompt. Only read populated rows, even after reuse.
                k_all = self.k_caches[idx][:1, :, :end].unsqueeze(2)
                v_all = self.v_caches[idx][:1, :, :end].unsqueeze(2)
                grouped = q.reshape(1, self.num_kv_heads, self.kv_groups, seq_len, self.head_dim)
                scores = torch.matmul(grouped, k_all.transpose(-2, -1)) * self.scale
                prob = F.softmax(scores + mask, dim=-1, dtype=torch.float32).to(q.dtype)
                attn_out = torch.matmul(prob, v_all).reshape_as(q)
            elif self.is_npu:
                attn_out = torch_npu.npu_prompt_flash_attention(
                    q, k, v,
                    num_heads=self.num_heads,
                    num_key_value_heads=self.num_kv_heads,
                    input_layout="BNSD",
                    scale_value=self.scale,
                    atten_mask=tri_bool,
                    sparse_mode=0,
                )
            else:
                k_rep = k.repeat_interleave(self.kv_groups, dim=1)
                v_rep = v.repeat_interleave(self.kv_groups, dim=1)
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)

            attn_out = attn_out.transpose(1, 2).contiguous().view(1, seq_len, self.q_dim)
            h = residual + F.linear(attn_out, self.o_proj_weights[idx])
            residual = h
            h = self._rms_norm(h, self.post_norm_weights[idx])
            gate_up = F.linear(h, self.gate_up_weights[idx])
            h = residual + F.linear(self._swiglu(gate_up), self.down_proj_weights[idx])

        h_keep = self._rms_norm(h[:, logits_from:, :], self.norm_weight)
        return self.lm_head(h_keep)[0]  # [T - logits_from, V]

    def open_stream(self, wait_id: int, *, max_cache: int | None = None):
        """Lease this engine's single static cache to one interleave-v1 session."""
        return FastQwenStream(self, wait_id, max_cache)

    @torch.inference_mode()
    def prefill(self, prefix_embed: torch.Tensor, *, broadcast_batch: int = 1) -> torch.Tensor:
        """Prefill a single [P, H] prefix into static KV cache slot 0 (and optionally broadcast)."""
        if prefix_embed.ndim == 3:
            if prefix_embed.shape[0] != 1:
                raise ValueError("FastQwenEngine.prefill expects a single utterance prefix")
            prefix_embed = prefix_embed[0]
        seq_len = int(prefix_embed.shape[0])
        logits0 = self._prefill_embeds(prefix_embed, logits_from=seq_len - 1, broadcast_batch=broadcast_batch)[0]
        self._cached_prefix_len = seq_len
        self._cached_prefix_logits = logits0
        self._cached_prefix_ref = prefix_embed
        return logits0

    def _run_step(self, tok_ids: torch.Tensor, pos: int) -> torch.Tensor:
        self._step_pos_buf.fill_(pos)
        step_fn = self.compiled_step_fn if self.compiled_step_fn is not None else self._decode_step_impl
        return step_fn(tok_ids, self._step_pos_buf)

    def _reorder_caches(self, parent_indices: torch.Tensor, cur_len: int) -> None:
        bs = parent_indices.shape[0]
        for idx in range(self.num_layers):
            k_slice = self.k_caches[idx][:bs, :, :cur_len, :].index_select(0, parent_indices)
            v_slice = self.v_caches[idx][:bs, :, :cur_len, :].index_select(0, parent_indices)
            self.k_caches[idx][:bs, :, :cur_len, :].copy_(k_slice)
            self.v_caches[idx][:bs, :, :cur_len, :].copy_(v_slice)

    @torch.inference_mode()
    def generate(
        self,
        prefix_embed: torch.Tensor,
        *,
        num_beams: int,
        max_new_tokens: int,
        eos_token_id: int,
        wait_token_id: int | None = None,
        length_penalty: float = 1.0,
        enable_loop_guard: bool = False,
    ) -> tuple[list[list[int]], dict]:
        """Autoregressive greedy (beam=1) or beam search (beam>=2) over a single prefix."""
        if prefix_embed.ndim == 3:
            prefix_embed = prefix_embed[0]
        prefix_len = int(prefix_embed.shape[0])
        if num_beams > self.max_batch_size:
            raise ValueError(f"num_beams={num_beams} exceeds engine max_batch_size={self.max_batch_size}")
        if prefix_len + max_new_tokens > self.max_cache_len:
            return self._fallback_hf_generate(
                prefix_embed,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                wait_token_id=wait_token_id,
                length_penalty=length_penalty,
                enable_loop_guard=enable_loop_guard,
            )

        stop_ids = {int(eos_token_id)}
        if wait_token_id is not None:
            stop_ids.add(int(wait_token_id))

        t0 = time.perf_counter()
        logits0 = self.prefill(prefix_embed, broadcast_batch=num_beams)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        t_dec0 = time.perf_counter()
        if num_beams == 1:
            seqs, steps = self._decode_greedy(
                logits0,
                prefix_len=prefix_len,
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
                enable_loop_guard=enable_loop_guard,
            )
        else:
            seqs, steps = self._decode_beam_search(
                logits0,
                prefix_len=prefix_len,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
                length_penalty=length_penalty,
                enable_loop_guard=enable_loop_guard,
            )
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        stats = {
            "prefill_ms": round(prefill_ms, 3),
            "decode_loop_ms": round(decode_ms, 3),
            "decode_steps": steps,
            "decode_ms_per_step": round(decode_ms / steps, 3) if steps > 0 else 0.0,
            "used_fallback": False,
        }
        return seqs, stats

    @torch.inference_mode()
    def generate_speculative(
        self,
        prefix_embed: torch.Tensor,
        draft_ids: Sequence[int],
        *,
        max_new_tokens: int,
        eos_token_id: int,
        wait_token_id: int | None = None,
        enable_loop_guard: bool = False,
    ) -> tuple[list[list[int]], dict]:
        """Lossless CTC-draft self-speculative greedy decoding (parallel verify + GE suffix decode).

        Verifies ``draft_ids`` (+ terminal stop) in one parallel NPU flash-attention forward pass.
        If all draft tokens + stop match Qwen's greedy predictions, zero decode steps run.
        Otherwise keeps the exact verified prefix + Qwen's correction token and resumes
        the compiled static-cache decode loop from the divergence point with zero KV recompute.
        """
        if prefix_embed.ndim == 3:
            prefix_embed = prefix_embed[0]
        prefix_len = int(prefix_embed.shape[0])
        draft_body = list(draft_ids)
        # If no draft or exceeds static cache capacity, fall back to standard greedy generation.
        if (
            not draft_body
            or max_new_tokens <= 0
            or prefix_len + len(draft_body) > self.max_cache_len
            or prefix_len + max_new_tokens > self.max_cache_len
        ):
            seqs, stats = self.generate(
                prefix_embed,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                wait_token_id=wait_token_id,
                length_penalty=1.0,
                enable_loop_guard=enable_loop_guard,
            )
            stats.update(
                spec_draft_tokens=len(draft_body) + 1,
                spec_accepted_tokens=0,
                spec_full_accept=False,
                spec_accept_rate=0.0,
            )
            return seqs, stats

        stop_ids = {int(eos_token_id)}
        if wait_token_id is not None:
            stop_ids.add(int(wait_token_id))

        # Truncate draft body if longer than max_new_tokens so we don't waste verify compute.
        if len(draft_body) > max_new_tokens:
            draft_body = draft_body[:max_new_tokens]
        draft_seq = draft_body + [int(eos_token_id)]
        verify_len = min(len(draft_seq), max_new_tokens)

        t0 = time.perf_counter()
        draft_t = torch.tensor(draft_body, dtype=torch.long, device=self.device)
        draft_embeds = self.embed_tokens(draft_t)
        full_embeds = torch.cat((prefix_embed.to(device=self.device, dtype=self.dtype), draft_embeds), dim=0)
        verify_logits = self._prefill_embeds(full_embeds, logits_from=prefix_len - 1, broadcast_batch=1)
        # Position P-1 is exact prefix logits0, and KV[0..P-1] is untouched by causal draft tokens.
        self._cached_prefix_len = prefix_len
        self._cached_prefix_logits = verify_logits[0]
        self._cached_prefix_ref = prefix_embed

        pred_ids = verify_logits[:verify_len].argmax(dim=-1).tolist()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        accepted: list[int] = []
        accepted_draft_count = 0
        full_accept = False
        diverged = False

        for k in range(verify_len):
            pred = pred_ids[k]
            if enable_loop_guard and len(accepted) >= 3:
                banned = banned_loop_tokens(accepted, stop_ids)
                if banned and pred in banned:
                    row = verify_logits[k].clone()
                    for btok in banned:
                        row[btok] = -float("inf")
                    pred = int(row.argmax(dim=-1).item())

            if k < len(draft_body):
                matched = (pred == draft_body[k]) and (pred not in stop_ids)
            else:
                matched = pred in stop_ids

            accepted.append(pred)
            if matched:
                accepted_draft_count += 1
                if pred in stop_ids:
                    full_accept = True
                    break
            else:
                diverged = True
                break

        # Continue autoregressively only if we diverged on a non-stop token and budget remains.
        t_dec0 = time.perf_counter()
        steps = 0
        if diverged and accepted[-1] not in stop_ids and len(accepted) < max_new_tokens:
            # Positions [0 .. prefix_len + accepted_draft_count - 1] already hold exact KV cache.
            # Feed the correction token accepted[-1] at position prefix_len + accepted_draft_count.
            start_pos = prefix_len + accepted_draft_count
            tok_buf = torch.empty((self.max_batch_size, 1), dtype=torch.long, device=self.device)
            tok_buf.fill_(accepted[-1])
            remaining = max_new_tokens - len(accepted)
            for step in range(remaining):
                logits = self._run_step(tok_buf, start_pos + step)[0]
                steps += 1
                if enable_loop_guard and len(accepted) >= 3:
                    banned = banned_loop_tokens(accepted, stop_ids)
                    if banned:
                        logits = logits.clone()
                        for btok in banned:
                            logits[btok] = -float("inf")
                next_id = int(logits.argmax(dim=-1).item())
                accepted.append(next_id)
                if next_id in stop_ids:
                    break
                tok_buf.fill_(next_id)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        total_draft = len(draft_seq)
        stats = {
            "prefill_ms": round(prefill_ms, 3),
            "decode_loop_ms": round(decode_ms, 3),
            "decode_steps": steps,
            "decode_ms_per_step": round(decode_ms / steps, 3) if steps > 0 else 0.0,
            "used_fallback": False,
            "spec_draft_tokens": total_draft,
            "spec_accepted_tokens": accepted_draft_count,
            "spec_full_accept": full_accept,
            "spec_accept_rate": round(accepted_draft_count / max(1, total_draft), 4),
        }
        return [accepted], stats

    def _decode_greedy(
        self,
        logits0: torch.Tensor,
        *,
        prefix_len: int,
        max_new_tokens: int,
        stop_ids: set[int],
        enable_loop_guard: bool,
    ) -> tuple[list[list[int]], int]:
        if max_new_tokens <= 0:
            return [[]], 0
        first_id = int(logits0.argmax(dim=-1).item())
        seq = [first_id]
        if first_id in stop_ids or max_new_tokens == 1:
            return [seq], 0

        tok_buf = torch.empty((self.max_batch_size, 1), dtype=torch.long, device=self.device)
        tok_buf.fill_(first_id)
        steps = 0
        for step in range(max_new_tokens - 1):
            logits = self._run_step(tok_buf, prefix_len + step)[0]  # [V]
            steps += 1
            if enable_loop_guard and len(seq) >= 3:
                banned = banned_loop_tokens(seq, stop_ids)
                if banned:
                    logits = logits.clone()
                    for btok in banned:
                        logits[btok] = -float("inf")
            next_id = int(logits.argmax(dim=-1).item())
            seq.append(next_id)
            if next_id in stop_ids:
                break
            tok_buf.fill_(next_id)
        return [seq], steps

    def _decode_beam_search(
        self,
        logits0: torch.Tensor,
        *,
        prefix_len: int,
        num_beams: int,
        max_new_tokens: int,
        stop_ids: set[int],
        length_penalty: float,
        enable_loop_guard: bool,
    ) -> tuple[list[list[int]], int]:
        if max_new_tokens <= 0:
            return [[] for _ in range(num_beams)], 0

        logp0 = F.log_softmax(logits0.float(), dim=-1)
        top_vals, top_ids = torch.topk(logp0, k=2 * num_beams, dim=-1)
        top_vals_list = top_vals.tolist()
        top_ids_list = top_ids.tolist()

        finished: list[tuple[float, list[int]]] = []
        active_seqs: list[list[int]] = []
        active_scores: list[float] = []

        for val, tid in zip(top_vals_list, top_ids_list):
            if tid in stop_ids:
                if len(finished) < num_beams:
                    finished.append((val / (1.0 ** length_penalty), [tid]))
            else:
                if len(active_seqs) < num_beams:
                    active_seqs.append([tid])
                    active_scores.append(val)
            if len(active_seqs) == num_beams:
                break

        # If every top token was a stop token, return finished beams directly.
        if not active_seqs:
            finished.sort(key=lambda item: item[0], reverse=True)
            out = [s for _, s in finished[:num_beams]]
            while len(out) < num_beams:
                out.append(out[-1] if out else [])
            return out, 0

        # Pad active beams to num_beams if fewer than num_beams non-stop tokens existed.
        while len(active_seqs) < num_beams:
            active_seqs.append(list(active_seqs[-1]))
            active_scores.append(-1e9)

        tok_buf = torch.zeros((self.max_batch_size, 1), dtype=torch.long, device=self.device)
        vocab_size = int(logits0.shape[-1])
        steps = 0

        for step in range(max_new_tokens - 1):
            for b in range(num_beams):
                tok_buf[b, 0] = active_seqs[b][-1]
            if self.max_batch_size > num_beams:
                tok_buf[num_beams:, 0] = active_seqs[0][-1]

            logits = self._run_step(tok_buf, prefix_len + step)[:num_beams]  # [B, V]
            steps += 1
            logp = F.log_softmax(logits.float(), dim=-1)

            if enable_loop_guard:
                for b in range(num_beams):
                    banned = banned_loop_tokens(active_seqs[b], stop_ids)
                    if banned:
                        for btok in banned:
                            logp[b, btok] = -float("inf")

            beam_score_t = torch.tensor(active_scores, dtype=torch.float32, device=self.device).unsqueeze(1)
            cand_scores = (logp + beam_score_t).reshape(-1)  # [B * V]
            k = min(2 * num_beams, cand_scores.numel())
            vals, flat_idx = torch.topk(cand_scores, k=k, dim=-1)
            vals_list = vals.tolist()
            idx_list = flat_idx.tolist()

            next_seqs: list[list[int]] = []
            next_scores: list[float] = []
            next_parents: list[int] = []
            cur_gen_len = step + 2  # tokens including this newly chosen token

            for rank, (score_val, fidx) in enumerate(zip(vals_list, idx_list)):
                parent = fidx // vocab_size
                tid = fidx % vocab_size
                if tid in stop_ids:
                    if rank < num_beams:
                        pen_score = score_val / (cur_gen_len ** length_penalty)
                        finished.append((pen_score, active_seqs[parent] + [tid]))
                else:
                    if len(next_seqs) < num_beams:
                        next_seqs.append(active_seqs[parent] + [tid])
                        next_scores.append(score_val)
                        next_parents.append(parent)
                if len(next_seqs) == num_beams and rank >= num_beams - 1:
                    break

            if not next_seqs:
                break

            while len(next_seqs) < num_beams:
                next_seqs.append(list(next_seqs[-1]))
                next_scores.append(-1e9)
                next_parents.append(next_parents[-1])

            active_seqs = next_seqs
            active_scores = next_scores

            # Check HF-equivalent early-stop condition once we have >= num_beams finished hyps.
            if len(finished) >= num_beams:
                finished.sort(key=lambda item: item[0], reverse=True)
                finished = finished[:num_beams]
                worst_finished = finished[-1][0]
                best_possible_len = cur_gen_len if length_penalty >= 0 else max_new_tokens
                best_active_upper = active_scores[0] / (best_possible_len ** length_penalty)
                if worst_finished >= best_active_upper:
                    break

            if next_parents != list(range(num_beams)):
                parent_t = torch.tensor(next_parents, dtype=torch.long, device=self.device)
                self._reorder_caches(parent_t, prefix_len + step + 1)

        # Finalize: include unfinished active hypotheses (matching HF BeamSearchScorer).
        final_pool = list(finished)
        for seq, sc in zip(active_seqs, active_scores):
            if sc > -1e8:
                final_pool.append((sc / (len(seq) ** length_penalty), seq))
        final_pool.sort(key=lambda item: item[0], reverse=True)
        selected = [seq for _, seq in final_pool[:num_beams]]
        while len(selected) < num_beams:
            selected.append(selected[-1] if selected else [])
        return selected, steps

    def _fallback_hf_generate(
        self,
        prefix_embed: torch.Tensor,
        *,
        num_beams: int,
        max_new_tokens: int,
        eos_token_id: int,
        wait_token_id: int | None,
        length_penalty: float,
        enable_loop_guard: bool,
    ) -> tuple[list[list[int]], dict]:
        from transformers import LogitsProcessorList

        embeds = prefix_embed.unsqueeze(0)
        mask = torch.ones((1, prefix_embed.shape[0]), dtype=torch.long, device=self.device)
        stop_ids = eos_token_id if wait_token_id is None else [eos_token_id, wait_token_id]
        options = {}
        if enable_loop_guard:
            from eval_streaming import PerSampleBudgetAndLoopProcessor

            guard = PerSampleBudgetAndLoopProcessor(
                None, num_beams, eos_token_id, enable_loop_guard=True, wait_token_id=wait_token_id
            )
            options["logits_processor"] = LogitsProcessorList([guard])
        t0 = time.perf_counter()
        generated = self.hf_llm.generate(
            inputs_embeds=embeds,
            attention_mask=mask,
            do_sample=False,
            min_length=0,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            length_penalty=length_penalty,
            max_new_tokens=max_new_tokens,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=stop_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            **options,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        self._cached_prefix_ref = None
        seqs = [row.tolist() for row in generated]
        return seqs, {
            "prefill_ms": 0.0,
            "decode_loop_ms": round(total_ms, 3),
            "decode_steps": max((len(s) for s in seqs), default=0),
            "decode_ms_per_step": 0.0,
            "used_fallback": True,
        }

    @torch.inference_mode()
    def score_candidates_shared_prefix(
        self,
        prefix_embed: torch.Tensor,
        candidates: Iterable[str],
    ) -> tuple[list[float], list[int]]:
        """Exact teacher-forcing candidate scoring reusing fused prefix KV cache."""
        candidates = list(candidates)
        eos = self.tokenizer.eos_token_id
        ids = [
            (self.tokenizer.encode(text, add_special_tokens=False) if text else []) + [eos]
            for text in candidates
        ]
        if not ids:
            return [], []

        wait_id = getattr(self.tokenizer, "tasu_wait_token_id", None)
        lengths = [len(c) for c in ids]
        prefix_len = int(prefix_embed.shape[0])
        max_suffix = max(lengths) - 1

        if prefix_len + max_suffix > self.max_cache_len:
            from final_decoder import score_candidates_shared_prefix as hf_shared_prefix

            return hf_shared_prefix(self.hf_llm, self.tokenizer, prefix_embed, candidates, self.device)

        # Reuse prefix KV cache if this exact prefix tensor was just prefilled; else run fused prefill once.
        if (
            self._cached_prefix_ref is prefix_embed
            and self._cached_prefix_len == prefix_len
            and self._cached_prefix_logits is not None
        ):
            logits0 = self._cached_prefix_logits
        else:
            logits0 = self.prefill(prefix_embed, broadcast_batch=1)

        prefix_log_probs = F.log_softmax(logits0.float(), dim=-1)
        first_ids = torch.tensor([c[0] for c in ids], dtype=torch.long, device=self.device)
        first_scores = prefix_log_probs.index_select(0, first_ids)
        if wait_id is not None:
            empty = torch.tensor([length == 1 for length in lengths], device=self.device)
            stop_score = torch.logaddexp(prefix_log_probs[eos], prefix_log_probs[wait_id])
            first_scores = torch.where(empty, stop_score, first_scores)

        if max_suffix == 0:
            return first_scores.tolist(), lengths

        batch_size = len(ids)
        suffix_ids = torch.full((batch_size, max_suffix), eos, dtype=torch.long, device=self.device)
        targets = []
        for i, (cand, length) in enumerate(zip(ids, lengths)):
            t = torch.tensor(cand, dtype=torch.long, device=self.device)
            targets.append(t)
            if length > 1:
                suffix_ids[i, : length - 1] = t[:-1]

        # Run one batched fused suffix forward attending to cached prefix [0..P-1] + causal suffix [P..P+S-1].
        h = self.embed_tokens(suffix_ids)  # [M, S, H]
        cos = self.cos_table[prefix_len : prefix_len + max_suffix].view(1, 1, max_suffix, self.head_dim)
        sin = self.sin_table[prefix_len : prefix_len + max_suffix].view(1, 1, max_suffix, self.head_dim)

        # Additive causal mask [1, 1, S, P + S]: prefix always visible (0), suffix strictly causal.
        min_val = torch.finfo(self.dtype).min
        suf_tri = torch.triu(
            torch.full((max_suffix, max_suffix), min_val, dtype=self.dtype, device=self.device),
            diagonal=1,
        )
        attn_mask = torch.cat(
            (torch.zeros((max_suffix, prefix_len), dtype=self.dtype, device=self.device), suf_tri),
            dim=1,
        ).view(1, 1, 1, max_suffix, prefix_len + max_suffix)

        for idx in range(self.num_layers):
            residual = h
            h = self._rms_norm(h, self.in_norm_weights[idx])
            qkv = F.linear(h, self.qkv_weights[idx], self.qkv_biases[idx])
            q, k_suf, v_suf = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

            q = q.view(batch_size, max_suffix, self.num_heads, self.head_dim).transpose(1, 2)
            k_suf = k_suf.view(batch_size, max_suffix, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_suf = v_suf.view(batch_size, max_suffix, self.num_kv_heads, self.head_dim).transpose(1, 2)

            # Use elementwise RoPE for multi-candidate BNSD batches because CANN's
            # aclnnRotaryPositionEmbedding rejects large B * N in BNSD layout (DoRotateHalfTiling).
            q = _apply_rotary_ref(q, cos, sin)
            k_suf = _apply_rotary_ref(k_suf, cos, sin)

            k_pre = self.k_caches[idx][:1, :, :prefix_len, :].expand(batch_size, -1, -1, -1)
            v_pre = self.v_caches[idx][:1, :, :prefix_len, :].expand(batch_size, -1, -1, -1)
            k_all = torch.cat((k_pre, k_suf), dim=2)  # [M, nkv, P+S, hd]
            v_all = torch.cat((v_pre, v_suf), dim=2)

            q_g = q.view(batch_size, self.num_kv_heads, self.kv_groups, max_suffix, self.head_dim)
            scores = torch.matmul(q_g, k_all.unsqueeze(2).transpose(-2, -1)) * self.scale
            scores = scores + attn_mask
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_out = torch.matmul(probs, v_all.unsqueeze(2))  # [M, nkv, groups, S, hd]
            attn_out = attn_out.reshape(batch_size, self.num_heads, max_suffix, self.head_dim)
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, max_suffix, self.q_dim)

            h = residual + F.linear(attn_out, self.o_proj_weights[idx])
            residual = h
            h = self._rms_norm(h, self.post_norm_weights[idx])
            gate_up = F.linear(h, self.gate_up_weights[idx])
            h = residual + F.linear(self._swiglu(gate_up), self.down_proj_weights[idx])

        h = self._rms_norm(h, self.norm_weight)
        suffix_logits = self.lm_head(h)  # [M, S, V]

        out_scores = []
        for i, (target, length) in enumerate(zip(targets, lengths)):
            if length == 1:
                out_scores.append(first_scores[i])
            else:
                lp = F.log_softmax(suffix_logits[i, : length - 1].float(), dim=-1)
                tok_lp = lp.gather(-1, target[1:].unsqueeze(-1)).squeeze(-1)
                if wait_id is not None:
                    tok_lp[-1] = torch.logaddexp(tok_lp[-1], lp[-1, wait_id])
                out_scores.append(first_scores[i] + tok_lp.sum())
        return torch.stack(out_scores).tolist(), lengths


class FastQwenStream:
    """Exclusive append-only use of a merged Qwen model and its learned WAIT head."""

    def __init__(self, engine: FastQwenEngine, wait_id: int, max_cache: int | None):
        self.engine = engine
        self.length = 0
        self.closed = False
        self.max_cache = engine.max_cache_len if max_cache is None else max_cache
        if not 1 <= self.max_cache <= engine.max_cache_len or engine.max_batch_size != 1:
            raise ValueError("V4 requires a single cache slot with sufficient capacity")
        if hasattr(engine.hf_llm, "merge_and_unload"):
            raise ValueError("Merge LoRA before constructing FastQwenEngine")
        if (getattr(engine.lm_head, "wait_id", None) != wait_id
                or not hasattr(engine.lm_head, "wait_row")):
            raise ValueError("Missing or mismatched independent WAIT output row")
        if not engine._stream_lock.acquire(blocking=False):
            raise RuntimeError("Use a separate FastQwenEngine per concurrent session")
        engine._cached_prefix_len = 0
        engine._cached_prefix_logits = engine._cached_prefix_ref = None

    def _check(self, n):
        if self.closed:
            raise ValueError("cache_closed")
        if self.length + n > self.max_cache:
            raise OverflowError("cache_overflow")

    @torch.inference_mode()
    def append(self, embeds):
        """Prompt, variable-length acoustic rows and learned control inputs."""
        if embeds.ndim != 2 or not len(embeds):
            raise ValueError("expected_nonempty_embedding_matrix")
        self._check(len(embeds))
        logits = self.engine._prefill_embeds(embeds, logits_from=len(embeds) - 1,
                                            start_pos=self.length)
        self.length += len(embeds)
        return logits[0]

    @torch.inference_mode()
    def append_token(self, token):
        """Only ordinary text uses the optional graph. WAIT has its own input vector."""
        self._check(1)
        if token == self.engine.lm_head.wait_id:
            raise ValueError("Append the WAIT input vector instead of its base embedding")
        ids = torch.tensor([[token]], device=self.engine.device, dtype=torch.long)
        scores = self.engine._run_step(ids, self.length)
        self.length += 1
        return scores[0]

    def close(self):
        if not self.closed:
            self.closed = True
            self.engine._stream_lock.release()
