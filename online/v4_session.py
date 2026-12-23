"""Append-only interleave-v1 decoding. No transcript, alignment or sentence length is
passed to the model. One Session and one acoustic state belong to each input stream.
"""
from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
import time

import numpy as np
import torch


PROTOCOL = "interleave-v1"


def _clock():
    origin = time.perf_counter()
    return lambda: (time.perf_counter() - origin) * 1000.0


def _sync(device):
    if device.type in ("npu", "cuda"):
        getattr(torch, device.type).synchronize(device)


class CachedDecoder:
    """The same model/head, either appending to a KV cache or replaying the seen prefix."""

    def __init__(self, model, use_cache=True, max_cache=8192):
        self.model = model
        self.use_cache = use_cache
        self.max_cache = max_cache
        self.length = 0
        self.history = []
        self.past = None
        self.closed = False
        if use_cache:
            from transformers.cache_utils import DynamicCache
            self.past = DynamicCache()

    @torch.inference_mode()
    def append(self, embeds):
        if self.closed:
            raise ValueError("cache_closed")
        if embeds.ndim != 2 or not len(embeds):
            raise ValueError("expected_nonempty_embedding_matrix")
        end = self.length + len(embeds)
        if end > self.max_cache:
            raise OverflowError("cache_overflow")
        if not self.use_cache:
            self.history.append(embeds)
            embeds = torch.cat(self.history)
        pos = torch.arange(end - len(embeds), end, device=embeds.device)
        out = self.model.llm(
            inputs_embeds=embeds[None],
            attention_mask=torch.ones((1, end), dtype=torch.long, device=embeds.device),
            position_ids=pos[None], cache_position=pos,
            past_key_values=self.past, use_cache=self.use_cache,
            logits_to_keep=1, return_dict=True,
        )
        if self.use_cache:
            self.past = out.past_key_values
            if self.past.get_seq_length() != end:
                raise RuntimeError("cache_length_mismatch")
        self.length = end
        return out.logits[0, -1]

    def close(self):
        self.past = None
        self.history.clear()
        self.closed = True


class Session:
    """One prompt, arbitrarily many complete acoustic blocks, then an external EOF.

    A token budget failure never commits an unfinished block. Keep its predictions
    in the error trace, preserve previous deltas and consume remaining audio to EOF.
    """

    @torch.inference_mode()
    def __init__(self, model, uid, run_id, *, use_cache=True, max_tokens=32,
                 max_cache=8192, pace=False, trace_id=None, config_sha256=None,
                 checkpoint_sha256=None, clock=None, decoder=None, fast_engine=None,
                 requested_backend=None, packet_samples=None, extra_config=None):
        if max_tokens < 0 or max_cache < 1 or model.wait_id == model.eos_id:
            raise ValueError("invalid generation limits or stop ids")
        self.now = clock or _clock()
        self.model = model
        self.max_tokens = max_tokens
        self.wait_bias = float((extra_config or {}).get("wait_bias", 0.0))
        if not math.isfinite(self.wait_bias):
            raise ValueError("nonfinite WAIT bias")
        self.dynamic_wait = (extra_config or {}).get("ctx_policy") == "dynamic"
        if self.dynamic_wait and self.wait_bias:
            raise ValueError("dynamic WAIT cannot be combined with fixed WAIT bias")
        self.wait, self.eos = int(model.wait_id), int(model.eos_id)
        tokenizer = model.tokenizer
        self.vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
        special = set(tokenizer.all_special_ids) | {self.eos, getattr(tokenizer, "pad_token_id", None)}
        self.forbidden = sorted(i for i in special if i is not None and 0 <= i < self.vocab_size)
        self.mask = None
        actual_backend = "native" if use_cache else "reference"
        if fast_engine is not None:
            if not use_cache or decoder is not None:
                raise ValueError("FastQwenEngine requires an exclusive cached decoder")
            actual_backend = "fused-ge" if fast_engine.compiled_step_fn else "fused-eager"
            decoder = fast_engine.open_stream(self.wait, max_cache=max_cache)
        req_backend = requested_backend or actual_backend
        backend_fallback = req_backend != actual_backend
        self.decoder = decoder if decoder is not None else CachedDecoder(model, use_cache, max_cache)
        if not config_sha256:
            cfg = [
                PROTOCOL, self.wait, self.eos, max_tokens, max_cache,
                req_backend, actual_backend, pace, packet_samples, extra_config,
            ]
            config_sha256 = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        self.meta = dict(
            id=uid, run_id=run_id, protocol=PROTOCOL, trace_id=trace_id or f"{run_id}/{uid}",
            config_sha256=config_sha256, paced=pace, replay_paced=pace,
            use_cache=use_cache, backend=actual_backend,
            requested_backend=req_backend, actual_backend=actual_backend,
            backend_fallback=backend_fallback,
        )
        if checkpoint_sha256 is not None:
            self.meta["checkpoint_sha256"] = checkpoint_sha256
        if self.wait_bias:
            self.meta["wait_bias"] = self.wait_bias
        if self.dynamic_wait:
            self.meta["policy"] = "dynamic"
        self.text_ids = []
        self.text = ""
        self.frames = self.chunks = self.masked_count = 0
        self.closed = False
        self.error = None
        self._delta_events = []
        self.visible = []
        self.last_nonempty_ms = None
        self.device = torch.device("cpu")
        start = self.now()
        try:
            prompt = model.prompt()
            self.device = prompt.device
            self.decoder.append(prompt)
            _sync(self.device)
        except (RuntimeError, ValueError, OverflowError) as exc:
            self.error = str(exc)
        self.prompt_ms = self.now() - start

    def _choose(self, scores, event):
        if self.mask is None:
            if min(self.eos, self.wait) < 0 or max(self.eos, self.wait, self.vocab_size - 1) >= len(scores):
                raise ValueError("invalid_vocab_or_control_id")
            # Qwen's matrix may be padded beyond both the base and added vocabulary.
            self.mask = torch.arange(len(scores), device=scores.device) >= self.vocab_size
            if self.forbidden:
                self.mask[self.forbidden] = True
            self.mask[self.wait] = False
        allowed = scores.masked_fill(self.mask, -torch.inf)
        raw_score, raw = scores.max(0)
        if self.dynamic_wait and not event["is_flush"]:
            # ctx4-20261218-a/policies.py: exclude WAIT as well as masked specials.
            allowed = allowed.float()
            other = allowed.clone()
            other[self.wait] = -torch.inf
            best = torch.topk(other, 2).values
            bias = 0.5 + 0.5 * (best[0] - best[1] <= 1.0).float()
            allowed[self.wait] = allowed[self.wait] + bias
        elif self.wait_bias and not event["is_flush"]:
            allowed = allowed.float()
            allowed[self.wait:self.wait + 1].add_(self.wait_bias)
        top_score, picked = allowed.max(0)
        # One host read per decision, including the unmasked top and both control scores.
        raw, picked, raw_val, val, wait, eos = torch.stack(
            (raw.float(), picked.float(), raw_score.float(), top_score.float(),
             scores[self.wait].float(), scores[self.eos].float())
        ).tolist()
        raw, picked = int(raw), int(picked)
        event["raw_top_ids"].append(raw)
        if not all(math.isfinite(s) for s in (raw_val, val, wait, eos)):
            raise ValueError("nonfinite_logits")
        event["masked_count"] += int(raw != picked)
        self.masked_count += int(raw != picked)
        event["stop_scores"] = dict(wait=wait, eos=eos, selected=val, raw=raw_val)
        return picked

    @torch.inference_mode()
    def _read_and_write(self, block, event):
        start = self.now()
        projected = self.model.project(block.compressed_probs)
        inp = torch.cat((projected, self.model.boundary("chunk_end")))
        _sync(self.device)
        event["project_ms"] = self.now() - start
        start = self.now()
        scores = self.decoder.append(inp)
        _sync(self.device)
        event["prefill_ms"] = self.now() - start
        start = self.now()
        pending = event["pending_ids"]
        last_step = start
        event["step_ms"] = []
        while True:
            token = self._choose(scores, event)
            now = self.now()
            event["step_ms"].append(now - last_step)
            last_step = now
            if token == self.wait:
                break
            if len(pending) >= self.max_tokens:
                event["rejected_id"] = token
                raise ValueError("missing_wait_token_limit")
            pending.append(token)
            if hasattr(self.decoder, "append_token"):
                scores = self.decoder.append_token(token)
            else:
                scores = self.decoder.append(self.model.embed([token]))
        event["decode_ms"] = self.now() - start
        start = self.now()
        self.decoder.append(self.model.boundary("wait"))
        _sync(self.device)
        event["wait_ms"] = self.now() - start
        if self.decoder.length != event["kv_before"] + len(projected) + len(pending) + 2:
            raise RuntimeError("invalid_block_positions")
        text = self.model.tokenizer.decode(self.text_ids + pending, skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)
        if not text.startswith(self.text) or "\ufffd" in text:
            raise ValueError("non_appendable_text")
        delta = text[len(self.text):]
        self.text_ids.extend(pending)
        self.text = text
        event.update(text_ids=pending, delta_text=delta, text=text, stop="wait", status="ok")
        del event["pending_ids"]

    def commit(self, block, *, packet_id=0, received_ms=None, start_ms=None,
               encode_ms=0.0, frontend_ms=0.0, encoder_ms=0.0, batch_index=0):
        if self.closed:
            raise ValueError("block_after_eof")
        start = self.now() if start_ms is None else start_ms
        received = start if received_ms is None else received_ms
        if (block.chunk != self.chunks + 1 or block.frame_start != self.frames
                or not 1 <= block.frame_count <= 11
                or not 1 <= len(block.compressed_probs) <= block.frame_count):
            self.error = self.error or "invalid_block_order_or_size"
        self.frames += block.frame_count
        self.chunks += 1
        event = dict(self.meta, type="delta", chunk=block.chunk, frames=self.frames,
                     frame_start=block.frame_start, frame_count=block.frame_count,
                     ready_sample=block.ready_sample, ready_ms=block.ready_sample / 16.0,
                     core_end_sample=block.core_end_sample,
                     packet_id=packet_id, batch_index=batch_index, is_flush=bool(block.is_flush),
                     audio_rows=len(block.compressed_probs), boundary_repeat=bool(block.boundary_repeat),
                     received_ms=received, start_ms=start, queue_ms=start - received,
                     encode_ms=encode_ms, frontend_ms=frontend_ms, encoder_ms=encoder_ms,
                     kv_before=self.decoder.length, raw_top_ids=[],
                     masked_count=0, pending_ids=[], text_ids=[], delta_text="", text=self.text)
        if self.error is None:
            try:
                self._read_and_write(block, event)
            except (ValueError, OverflowError, IndexError, RuntimeError) as exc:
                self.error = str(exc)
        if self.error is not None:
            event.update(status="error", error=self.error, stop="aborted")
        event.update(kv_after=self.decoder.length, predictions=len(event["raw_top_ids"]))
        committed = self.now()
        event["committed_ms"] = committed
        event["visible_ms"] = committed
        event["consumer_ms"] = 0.0
        self._delta_events.append(event)
        self.visible.append(committed)
        if event["text_ids"]:
            self.last_nonempty_ms = committed
        return event

    @torch.inference_mode()
    def finish(self, audio_samples, eof_received_ms=None, *, packet_id=0, flush_start_ms=None,
               tail_encode_ms=0.0, tail_frontend_ms=0.0, tail_encoder_ms=0.0):
        if self.closed:
            return None
        self.closed = True
        start = self.now()
        received = start if eof_received_ms is None else eof_received_ms
        if audio_samples > 0 and self.frames == 0:
            self.error = self.error or "no_acoustic_frames"
        last_nonempty = next((e["visible_ms"] for e in reversed(self._delta_events) if e["text_ids"]), None)
        event = dict(self.meta, type="final", audio_samples=audio_samples, packet_id=packet_id,
                     eof_received_ms=received, kv_before=self.decoder.length, text=self.text,
                     text_ids=list(self.text_ids), chunks=self.chunks, frames=self.frames,
                     raw_eos_hit=None, masked_count=self.masked_count, prompt_ms=self.prompt_ms,
                     tail_encode_ms=tail_encode_ms, tail_frontend_ms=tail_frontend_ms,
                     tail_encoder_ms=tail_encoder_ms,
                     pending_blocks_at_eof=sum(e["visible_ms"] >= received for e in self._delta_events),
                     last_nonempty_ms=last_nonempty,
                     flush_ms=None if flush_start_ms is None else start - flush_start_ms)
        if self.error is None:
            try:
                scores = self.decoder.append(self.model.boundary("audio_end"))
                raw = int(scores.argmax().item())
                event.update(raw_top_id=raw, raw_eos_hit=raw == self.eos)
                vals = scores[[self.wait, self.eos, raw]].float().tolist()
                if not all(math.isfinite(s) for s in vals):
                    raise ValueError("nonfinite_close_logits")
                event["stop_scores"] = dict(wait=vals[0], eos=vals[1], raw=vals[2])
                if raw != self.eos:
                    self.error = "missing_eos"
            except (ValueError, OverflowError, IndexError, RuntimeError) as exc:
                self.error = str(exc)
        if self.error is not None:
            event.update(status="error", stop="aborted", error=self.error)
        else:
            event.update(status="ok", stop="eos")
        event["kv_after"] = self.decoder.length
        self.decoder.close()
        self.mask = None
        done_ms = self.now()
        event["final_committed_ms"] = done_ms
        event["final_ms"] = done_ms
        event["consumer_ms"] = 0.0
        event["close_ms"] = done_ms - start
        return event


def replay(model, acoustic, wave, uid, run_id, *, pace=False, packet_samples=320,
           use_cache=True, max_tokens=32, max_cache=8192, trace_id=None,
           config_sha256=None, checkpoint_sha256=None, decoder=None, fast_engine=None,
           clock=None, requested_backend=None, extra_config=None):
    """Yield consumer events for mono 16 kHz audio. Input arrival is timed by a
    producer independent of model work. Packet sizes may be a fixed int or cycle.
    """
    wave = np.asarray(wave, dtype=np.float32)
    sizes = [packet_samples] if isinstance(packet_samples, int) else list(packet_samples)
    if wave.ndim != 1 or not sizes or any(not isinstance(s, int) or s <= 0 for s in sizes):
        raise ValueError("expected mono PCM and positive integer packet sizes")
    now = clock or _clock()
    stop = threading.Event()
    arrivals = queue.SimpleQueue()

    def packets():
        start = 0
        i = 0
        while True:
            end = min(start + sizes[i % len(sizes)], len(wave))
            if pace and stop.wait(max(0, (end / 16 - now()) / 1000)):
                return
            yield i + 1, wave[start:end], end, end == len(wave), now()
            if end == len(wave):
                return
            start = end
            i += 1

    def produce():
        try:
            for packet in packets():
                arrivals.put(packet)
        finally:
            arrivals.put(None)

    worker = session = None
    if pace:
        worker = threading.Thread(target=produce, name="audio-arrivals", daemon=True)
        worker.start()
    try:
        session = Session(model, uid, run_id, use_cache=use_cache, max_tokens=max_tokens,
                          max_cache=max_cache, pace=pace, trace_id=trace_id, decoder=decoder,
                          config_sha256=config_sha256, checkpoint_sha256=checkpoint_sha256,
                          clock=now, fast_engine=fast_engine, requested_backend=requested_backend,
                          packet_samples=sizes, extra_config=extra_config)
        stream = iter(arrivals.get, None) if pace else packets()
        acoustic_failed = False
        acc_encode_ms = acc_frontend_ms = acc_encoder_ms = 0.0
        for packet_id, pcm, end, final, received in stream:
            start = now()
            blocks = []
            if not acoustic_failed:
                try:
                    with torch.inference_mode():
                        blocks = list(acoustic.push(pcm, is_final=final))
                        if blocks:
                            _sync(session.device)
                except (ValueError, RuntimeError, IndexError, OverflowError) as exc:
                    acoustic_failed = True
                    session.error = session.error or f"acoustic: {exc}"
            pkt_ms = now() - start
            fe_ms = getattr(acoustic, "last_frontend_ms", None)
            en_ms = getattr(acoustic, "last_encoder_ms", None)
            if fe_ms is not None and en_ms is not None:
                acc_frontend_ms += float(fe_ms)
                acc_encoder_ms += float(en_ms)
                acc_encode_ms += pkt_ms
            else:
                if blocks:
                    acc_encoder_ms += pkt_ms
                else:
                    acc_frontend_ms += pkt_ms
                acc_encode_ms += pkt_ms
            for i, block in enumerate(blocks):
                if block.ready_sample > end or (block.is_flush and not final):
                    session.error = session.error or "unavailable_acoustic_context"
                # One encoder invocation can serve several sequential backend calls.
                yield session.commit(
                    block, packet_id=packet_id, received_ms=received, start_ms=start,
                    encode_ms=acc_encode_ms if i == 0 else 0.0,
                    frontend_ms=acc_frontend_ms if i == 0 else 0.0,
                    encoder_ms=acc_encoder_ms if i == 0 else 0.0,
                    batch_index=i,
                )
            if blocks:
                acc_encode_ms = acc_frontend_ms = acc_encoder_ms = 0.0
            if final:
                yield session.finish(
                    end, received, packet_id=packet_id, flush_start_ms=start,
                    tail_encode_ms=acc_encode_ms, tail_frontend_ms=acc_frontend_ms,
                    tail_encoder_ms=acc_encoder_ms,
                )
                return
        raise RuntimeError("audio_input_ended_without_eof")
    finally:
        stop.set()
        if worker:
            worker.join()
        if session is not None and not session.closed:
            session.decoder.close()
