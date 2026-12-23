#!/usr/bin/env python3
"""Online replay, FULL/OFF baseline decoding, and chunk-trajectory demo for TASU-Stream v4.

Only recording IDs and audio paths enter the streaming front-end and decoder.
Optional reference transcripts/words in the manifest are used solely for post-hoc
--demo display and are never passed to the model.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import hashlib
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ONLINE = Path(__file__).resolve().parent
STREAM_ROOT = ONLINE.parent
PHASE_B = STREAM_ROOT / "phase-b"
FULL_TC = STREAM_ROOT / "full-test-clean"

for p in (ONLINE, PHASE_B, FULL_TC / "driver", FULL_TC / "assets", FULL_TC / "runtime/Multitask"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import torch_npu
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch_npu.npu.config.allow_internal_format = False
except ImportError:
    torch_npu = None

from tasu_v31_acoustic import (
    AcousticStream,
    EXPECTED_ACOUSTIC_SHA256,
    StreamingFeatureExtractor,
    load_acoustic,
    read_pcm,
)
from v4_manifest import (
    ACOUSTIC_CKPT,
    INIT_PROJECTOR,
    MULTITASK,
    QWEN_DIR,
    SV_DIR,
    compute_identity,
)
from v4_model import FULL, OFF, PROTOCOL, V4, build_model, build_offline_model
from v4_session import CachedDecoder, _clock, _sync, replay
from v4_train import load_snapshot


def parse_packet_sizes(spec: str) -> int | list[int]:
    parts = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not parts or any(p <= 0 for p in parts):
        raise ValueError(f"Invalid --packet-samples {spec!r}")
    return parts[0] if len(parts) == 1 else parts


def psd_drop_blank(probs: torch.Tensor, blank_id: int = 0, blank_threshold: float = 0.90) -> torch.Tensor:
    """Original TASU PSD: merge adjacent non-blank runs, drop high-confidence blanks."""
    if probs.ndim != 2 or not len(probs):
        raise ValueError("Expected non-empty [T, V] probability matrix")
    ids = probs.argmax(dim=-1).tolist()
    bp = probs[:, blank_id].tolist()
    out = []
    start, n = 0, len(ids)
    while start < n:
        cid = ids[start]
        end = start + 1
        while end < n and ids[end] == cid:
            end += 1
        if cid == blank_id:
            for t in range(start, end):
                if bp[t] < blank_threshold:
                    out.append(probs[t])
        else:
            if sum(bp[start:end]) / (end - start) < blank_threshold:
                out.append(probs[start:end].mean(dim=0))
        start = end
    if not out:
        out.append(probs.mean(dim=0))
    return torch.stack(out, dim=0)


class OfflineSenseVoiceAdapter:
    """Offline whole-utterance SenseVoiceSmall posterior extractor for the OFF baseline."""

    def __init__(self, sv_dir: Path, device: torch.device, psd_mode: str = "original"):
        from funasr.models.sense_voice.model import SenseVoiceSmall
        from funasr.frontends.wav_frontend import WavFrontend
        import yaml

        self.device = device
        self.psd_mode = psd_mode
        cfg = yaml.safe_load((sv_dir / "config.yaml").read_text(encoding="utf-8"))
        fe_conf = dict(cfg["frontend_conf"], cmvn_file=str(sv_dir / "am.mvn"), dither=0.0)
        self.frontend = WavFrontend(**fe_conf)
        model, _ = SenseVoiceSmall.from_pretrained(model=str(sv_dir), device=str(device))
        self.model = model.to(device).eval()
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def compress_detailed(self, wave: np.ndarray) -> dict:
        """Exact Multitask/model/ps-slm.py offline SenseVoice forward with [0, 1, 2, 2] task prefix."""
        from blank_psd import psd_with_compressed_blank

        wav_t = torch.from_numpy(np.asarray(wave, dtype=np.float32)).unsqueeze(0)
        wav_len = torch.tensor([wav_t.size(1)], dtype=torch.int32)
        speech, speech_lengths = self.frontend(wav_t, wav_len)
        speech = speech.to(self.device)
        speech_lengths = speech_lengths.to(self.device)
        # Exact Multitask/model/ps-slm.py (lines 436-448, 569-581) task prefix: [0, 1, 2, 2].
        language_query = self.model.embed(torch.tensor([[0]], device=self.device))
        event_emo_query = self.model.embed(torch.tensor([[1, 2]], device=self.device))
        textnorm_query = self.model.embed(torch.tensor([[2]], device=self.device))
        inp = torch.cat((language_query, event_emo_query, textnorm_query, speech), dim=1)
        inp_len = speech_lengths + 4
        enc_out, enc_len = self.model.encoder(inp, inp_len)
        logits = self.model.ctc.ctc_lo(enc_out[:, 4:])
        valid = int(enc_len[0].item()) - 4
        probs = logits[0, :valid].float().softmax(dim=-1)
        if self.psd_mode == "compressed":
            comp, _ = psd_with_compressed_blank(
                probs[None], torch.tensor([valid], device=probs.device),
                blank_id=0, blank_threshold=0.90, min_blank_run=3, keep_trailing_blank=True,
            )
            compressed = comp[0]
        else:
            compressed = psd_drop_blank(probs)
        return {
            "speech": speech[0],
            "encoder_out": enc_out[0, 4:4 + valid],
            "probs": probs,
            "compressed": compressed,
            "valid": valid,
            "task_prefix_ids": [0, 1, 2, 2],
        }

    @torch.inference_mode()
    def compress(self, wave: np.ndarray) -> tuple[torch.Tensor, int]:
        out = self.compress_detailed(wave)
        return out["compressed"], out["valid"]


def _build_full_mask(tokenizer, eos_id: int, vocab_len: int, device: torch.device) -> torch.Tensor:
    vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    special = set(tokenizer.all_special_ids) | {getattr(tokenizer, "pad_token_id", None)}
    forbidden = sorted(i for i in special if i is not None and 0 <= i < vocab_size)
    mask = torch.arange(vocab_len, device=device) >= vocab_size
    if forbidden:
        mask[forbidden] = True
    mask[eos_id] = False
    return mask


class AsyncJsonlWriter:
    """Dedicated background JSONL writer so disk I/O never stalls online decoding."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="jsonl-writer", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            with self.path.open("w", encoding="utf-8", newline="\n") as out:
                while True:
                    line = self._queue.get()
                    if line is None:
                        out.flush()
                        return
                    out.write(line)
                    out.flush()
        except BaseException as exc:
            self._error = exc

    def write(self, event: dict) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def stream_v4_utterance(
    model,
    acoustic,
    wave: np.ndarray,
    uid: str,
    run_id: str,
    *,
    on_event=None,
    publish=None,
    pace: bool = False,
    packet_samples: int | list[int] = 320,
    use_cache: bool = True,
    max_tokens: int = 32,
    max_cache: int = 8192,
    checkpoint_sha256: str | None = None,
    decoder=None,
    fast_engine=None,
    requested_backend: str | None = None,
    extra_config: dict | None = None,
    collect: bool = False,
) -> list[dict]:
    """Receive committed text, optionally await a synchronous sink, then log via on_event.

    Without a sink, visible_ms measures in-process receipt. A sink must return
    only after accepting the delta or final. Async log writes are outside this interval.
    """
    now = _clock()
    published_text = ""
    published_ids: list[int] = []
    collected: list[dict] = []
    for event in replay(
        model, acoustic, wave, uid, run_id,
        pace=pace, packet_samples=packet_samples, use_cache=use_cache,
        max_tokens=max_tokens, max_cache=max_cache, checkpoint_sha256=checkpoint_sha256,
        decoder=decoder, fast_engine=fast_engine, clock=now, requested_backend=requested_backend,
        extra_config=({**(extra_config or {}), "publication": "sync_sink"} if publish is not None else extra_config),
    ):
        if event["type"] == "delta":
            published_text += event["delta_text"]
            published_ids.extend(event["text_ids"])
            if published_text != event["text"]:
                raise RuntimeError(f"{uid}: consumer received non-appendable prefix at chunk {event['chunk']}")
        if publish is not None:
            publish(event["type"], event.get("delta_text", ""), event["text"])
        if event["type"] == "delta":
            vis = now()
            event["visible_ms"] = vis
            event["consumer_ms"] = max(0.0, vis - event.get("committed_ms", vis))
        elif event["type"] == "final":
            fin = now()
            event["final_ms"] = fin
            event["consumer_ms"] = max(0.0, fin - event.get("final_committed_ms", fin))
        if on_event is not None:
            on_event(event)
        if collect:
            collected.append(event)
    return collected


def _whole_sentence_choice(scores, mask):
    raw_value, raw = scores.max(0)
    value, choice = scores.masked_fill(mask, -torch.inf).max(0)
    raw, choice, raw_value, value = torch.stack(
        (raw.float(), choice.float(), raw_value.float(), value.float())
    ).tolist()
    if not math.isfinite(raw_value) or not math.isfinite(value):
        raise ValueError("nonfinite_logits")
    return int(raw), int(choice)


def repeated_suffix_period(ids):
    """Shortest exact 1..8 token cycle covering at least 12 tokens and four repetitions."""
    for period in range(1, min(8, len(ids) // 4) + 1):
        length = max(12, 4 * period)
        if len(ids) >= length and ids[-length:-period] == ids[-length + period:]:
            return period
    return 0


class _StopRepeatedBeams:
    """A healthy beam may still win. Only stop when every live beam is looping."""

    def __call__(self, input_ids, scores, **kwargs):
        stop = input_ids.size(1) >= 12 and all(
            repeated_suffix_period(row) for row in input_ids[:, -32:].tolist()
        )
        return torch.full((input_ids.size(0),), stop, dtype=torch.bool, device=input_ids.device)


@torch.inference_mode()
def decode_whole_sentence(
    model,
    mode: str,
    wave: np.ndarray,
    uid: str,
    run_id: str,
    *,
    acoustic_factory=None,
    offline_adapter=None,
    pace: bool = False,
    packet_samples: int | list[int] = 320,
    use_cache: bool = True,
    max_tokens: int = 200,
    max_cache: int = 8192,
    checkpoint_sha256: str | None = None,
    fast_engine=None,
    requested_backend: str | None = None,
    allow_backend_fallback: bool = False,
    num_beams: int = 1,
    repeat_guard: bool = False,
    extra_config: dict | None = None,
) -> dict:
    """Whole-sentence publication for FULL and OFF baselines on the same clock."""
    wave = np.asarray(wave, dtype=np.float32)
    sizes = [packet_samples] if isinstance(packet_samples, int) else list(packet_samples)
    now = _clock()
    if num_beams > 1:
        actual_backend = "hf-beam"
    elif fast_engine is not None:
        actual_backend = "fused-ge" if fast_engine.compiled_step_fn else "fused-eager"
    else:
        actual_backend = "native" if use_cache else "reference"
    req_backend = requested_backend or actual_backend
    backend_fallback = req_backend != actual_backend
    cfg = [
        PROTOCOL, mode, int(model.eos_id), max_tokens, max_cache,
        req_backend, actual_backend, pace, sizes, int(num_beams), extra_config,
    ]
    if repeat_guard:
        cfg.append("repeat-guard-v1")
    config_sha256 = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()

    # Pace arrival so EOF wall-clock matches V4-MFA replay identically.
    if pace and len(wave):
        stop = threading.Event()
        arrivals: queue.SimpleQueue = queue.SimpleQueue()

        def produce():
            start = i = 0
            try:
                while True:
                    end = min(start + sizes[i % len(sizes)], len(wave))
                    if stop.wait(max(0, (end / 16 - now()) / 1000)):
                        return
                    arrivals.put((wave[start:end], end, end == len(wave), now()))
                    if end == len(wave):
                        return
                    start, i = end, i + 1
            finally:
                arrivals.put(None)

        worker = threading.Thread(target=produce, name="audio-arrivals-full", daemon=True)
        worker.start()
        stream = iter(arrivals.get, None)
    else:
        worker = None
        stop = None

        def _unpaced():
            start = i = 0
            while True:
                end = min(start + sizes[i % len(sizes)], len(wave))
                yield wave[start:end], end, end == len(wave), now()
                if end == len(wave):
                    return
                start, i = end, i + 1

        stream = _unpaced()

    blocks = []
    eof_received_ms = 0.0
    encode_ms = 0.0
    frames = 0
    error = None
    acoustic = acoustic_factory(uid) if acoustic_factory is not None else None
    frontend_ms = encoder_ms = 0.0
    try:
        for pcm, end, final, received in stream:
            t0 = now()
            if acoustic is not None:
                got = list(acoustic.push(pcm, is_final=final))
                if got:
                    _sync(model.device)
                    blocks.extend(got)
                fe_ms = getattr(acoustic, "last_frontend_ms", None)
                en_ms = getattr(acoustic, "last_encoder_ms", None)
                if fe_ms is not None and en_ms is not None:
                    frontend_ms += float(fe_ms)
                    encoder_ms += float(en_ms)
            encode_ms += now() - t0
            if final:
                eof_received_ms = received
                break
    finally:
        if stop is not None:
            stop.set()
        if worker is not None:
            worker.join()

    t_proj = now()
    text_ids: list[int] = []
    text = ""
    raw_eos_hit = False
    masked_count = 0
    prefill_ms = decode_ms = project_ms = 0.0
    try:
        if offline_adapter is not None:
            if len(wave) < 400:
                raise ValueError("no_acoustic_frames")
            t_off = now()
            comp, frames = offline_adapter.compress(wave)
            _sync(model.device)
            encode_ms += now() - t_off
            t_proj = now()
            audio_embeds = model.project(comp)
        else:
            if not blocks:
                if len(wave) > 0:
                    raise ValueError("no_acoustic_frames")
                audio_embeds = torch.empty((0, model.llm.config.hidden_size), device=model.device, dtype=model.dtype)
            else:
                frames = sum(b.frame_count for b in blocks)
                audio_embeds = model.project(torch.cat([b.compressed_probs for b in blocks], dim=0))
        prefix = torch.cat((model.prompt(), audio_embeds, model.after_prompt()), dim=0)
        _sync(model.device)
        project_ms = now() - t_proj

        t_pre = now()
        eos = int(model.eos_id)
        if num_beams > 1:
            attn = torch.ones((1, len(prefix)), dtype=torch.long, device=model.device)
            generation_options = {}
            if repeat_guard:
                from transformers import StoppingCriteriaList
                generation_options["stopping_criteria"] = StoppingCriteriaList([_StopRepeatedBeams()])
            gen = model.llm.generate(
                **generation_options,
                inputs_embeds=prefix[None],
                attention_mask=attn,
                max_new_tokens=max_tokens,
                num_beams=num_beams,
                do_sample=False,
                min_length=1,
                top_p=1.0,
                repetition_penalty=1.0,
                length_penalty=1.0,
                temperature=1.0,
                bos_token_id=getattr(model.tokenizer, "bos_token_id", None),
                eos_token_id=eos,
                pad_token_id=getattr(model.tokenizer, "pad_token_id", eos),
                use_cache=True,
            )[0].tolist()
            _sync(model.device)
            decode_ms = now() - t_pre
            if gen and gen[-1] == eos:
                raw_eos_hit = True
                text_ids = gen[:-1]
            else:
                text_ids = gen
                if len(gen) >= max_tokens:
                    error = "missing_eos_token_limit"
            # Beam finalization can append EOS after a stopping criterion fires.
            if repeat_guard and repeated_suffix_period(text_ids):
                error = "repeated_token_loop"
                raw_eos_hit = False
        elif fast_engine is not None:
            if len(prefix) + max_tokens > fast_engine.max_cache_len:
                if not allow_backend_fallback:
                    raise OverflowError(
                        f"fast_engine_cache_overflow: need {len(prefix) + max_tokens} > {fast_engine.max_cache_len}"
                    )
                actual_backend = "native" if use_cache else "reference"
                backend_fallback = True
            if not backend_fallback:
                scores = fast_engine.prefill(prefix, broadcast_batch=1)
                _sync(model.device)
                prefill_ms = now() - t_pre
                t_dec = now()
                mask = _build_full_mask(model.tokenizer, eos, len(scores), scores.device)
                pos = len(prefix)
                tok_buf = torch.empty((1, 1), dtype=torch.long, device=model.device)
                for _ in range(max_tokens):
                    raw_id, picked = _whole_sentence_choice(scores, mask)
                    masked_count += int(raw_id != picked)
                    if picked == eos:
                        raw_eos_hit = raw_id == eos
                        break
                    text_ids.append(picked)
                    if repeat_guard and repeated_suffix_period(text_ids):
                        error = "repeated_token_loop"
                        break
                    tok_buf.fill_(picked)
                    scores = fast_engine._run_step(tok_buf, pos)[0]
                    pos += 1
                else:
                    error = "missing_eos_token_limit"
                _sync(model.device)
                decode_ms = now() - t_dec
        if num_beams == 1 and (fast_engine is None or backend_fallback):
            decoder = CachedDecoder(model, use_cache=use_cache, max_cache=max_cache)
            try:
                scores = decoder.append(prefix)
                _sync(model.device)
                prefill_ms = now() - t_pre
                t_dec = now()
                mask = _build_full_mask(model.tokenizer, eos, len(scores), scores.device)
                for _ in range(max_tokens):
                    raw_id, picked = _whole_sentence_choice(scores, mask)
                    masked_count += int(raw_id != picked)
                    if picked == eos:
                        raw_eos_hit = raw_id == eos
                        break
                    text_ids.append(picked)
                    if repeat_guard and repeated_suffix_period(text_ids):
                        error = "repeated_token_loop"
                        break
                    scores = decoder.append(model.embed([picked]))
                else:
                    error = "missing_eos_token_limit"
                _sync(model.device)
                decode_ms = now() - t_dec
            finally:
                decoder.close()
    except (ValueError, OverflowError, RuntimeError, IndexError) as exc:
        error = str(exc)
    try:
        text = model.tokenizer.decode(text_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except (ValueError, OverflowError, RuntimeError, IndexError) as exc:
        error = error or str(exc)

    final_ms = now()
    event = {
        "id": uid,
        "run_id": run_id,
        "protocol": PROTOCOL,
        "trace_id": f"{run_id}/{uid}",
        "config_sha256": config_sha256,
        "paced": pace,
        "replay_paced": pace,
        "use_cache": use_cache,
        "backend": actual_backend,
        "requested_backend": req_backend,
        "actual_backend": actual_backend,
        "backend_fallback": backend_fallback,
        "num_beams": int(num_beams),
        "repeat_guard": repeat_guard,
        "repeat_period": repeated_suffix_period(text_ids) if error == "repeated_token_loop" else None,
        "type": "final",
        "audio_samples": len(wave),
        "eof_received_ms": eof_received_ms,
        "final_committed_ms": final_ms,
        "final_ms": final_ms,
        "consumer_ms": 0.0,
        "text": text,
        "text_ids": text_ids,
        "chunks": len(blocks),
        "frames": frames,
        "raw_eos_hit": raw_eos_hit,
        "masked_count": masked_count,
        "encode_ms": encode_ms,
        "frontend_ms": frontend_ms,
        "encoder_ms": encoder_ms,
        "project_ms": project_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "status": "error" if error else "ok",
        "stop": "aborted" if error else "eos",
    }
    if error:
        event["error"] = error
    if checkpoint_sha256 is not None:
        event["checkpoint_sha256"] = checkpoint_sha256
    return event


def print_demo_trajectory(row: dict, events: list[dict]) -> None:
    """Post-hoc human-readable chunk-by-chunk inspection table (Section 13)."""
    uid = row["key"]
    deltas = [e for e in events if e["type"] == "delta"]
    final = events[-1]
    ref_words = row.get("words") or []
    cores = [d["core_end_sample"] for d in deltas]
    by_chunk: dict[int, list[str]] = {}
    if ref_words and cores:
        for w in ref_words:
            end_s = w.get("end_sample", w["end_ms"] * 16)
            idx = min(bisect_left(cores, end_s), len(cores) - 1)
            by_chunk.setdefault(idx + 1, []).append(w["word"].lower())

    print(f"\n=== Trajectory: {uid} ({final['audio_samples'] / 16.0:.1f} ms, status={final['status']}, stop={final['stop']}) ===")
    if row.get("target"):
        print(f"REF  : {row['target']}")
    print(f"FINAL: {final['text']}")
    if deltas:
        print(f"{'chk':>3} {'core_ms':>13} {'rows':>4} {'kv':>9} {'vis_ms':>8} {'stop':>7} | {'mfa_ref_words':<22} | {'model_delta'}")
        print("-" * 92)
        prev_ms = 0.0
        for d in deltas:
            cur_ms = d["core_end_sample"] / 16.0
            mfa_str = " ".join(by_chunk.get(d["chunk"], []))
            kv_str = f"{d['kv_before']}->{d['kv_after']}"
            print(
                f"{d['chunk']:>3} {prev_ms:6.0f}-{cur_ms:6.0f} {d.get('audio_rows', 0):>4} "
                f"{kv_str:>9} {d['visible_ms']:8.1f} {d['stop']:>7} | {mfa_str:<22} | {d['delta_text']!r}"
            )
            prev_ms = cur_ms
    print(f"EOF->FINAL: {final['final_ms'] - final['eof_received_ms']:.1f} ms | kv: {final.get('kv_before')}->{final.get('kv_after')}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=(V4, FULL, OFF), default=V4)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, default=None, help="v4 snapshot dir step-XXXXXXXX (required for V4-MFA/FULL)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--backend", choices=("native", "reference", "fused-eager", "fused-ge"), default="native")
    ap.add_argument("--pace", action="store_true", help="Pace PCM input at real-time 16 kHz")
    ap.add_argument("--packet-samples", default="320", help="Fixed int or comma-separated cycle")
    ap.add_argument("--max-tokens", type=int, default=None, help="Per-block cap for V4-MFA (32) or total cap for FULL/OFF (200)")
    wait = ap.add_mutually_exclusive_group()
    wait.add_argument("--wait-bias", type=float, default=0.0,
                      help="V4-MFA only: logit offset for WAIT on non-flush blocks")
    wait.add_argument("--dynamic-wait", action="store_true",
                      help="D0 ablation: +1 for a text margin <=1, else +0.5, except on flush")
    ap.add_argument("--max-cache", type=int, default=8192)
    ap.add_argument("--warmup-utterances", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--demo", action="store_true", help="Print chunk-by-chunk inspection table")
    ap.add_argument("--off-psd", choices=("original", "compressed"), default="original")
    ap.add_argument("--num-beams", type=int, default=1,
                    help="Beam width for OFF/FULL whole-sentence baselines (1=greedy, 4=OFF-original)")
    ap.add_argument("--repeat-guard", action="store_true",
                    help="Abort sustained FULL/OFF token loops, retaining all tokens and an explicit failure")
    ap.add_argument("--allow-backend-fallback", action="store_true",
                    help="Allow FULL/OFF fast_engine overflow to fall back to native (explicitly recorded)")
    ap.add_argument("--use-streaming-acoustic", action="store_true",
                    help="In OFF mode, use v3.1 streaming acoustic instead of offline SenseVoiceSmall")
    ap.add_argument("--acoustic-ckpt", type=Path, default=ACOUSTIC_CKPT)
    ap.add_argument("--sv-dir", type=Path, default=SV_DIR)
    ap.add_argument("--qwen-dir", type=Path, default=QWEN_DIR)
    ap.add_argument("--projector-file", type=Path, default=INIT_PROJECTOR)
    ap.add_argument("--multitask", type=Path, default=MULTITASK)
    return ap.parse_args(argv)


def _select_device(requested: str | None) -> torch.device:
    if requested:
        dev = torch.device(requested)
    elif torch_npu is not None and torch.npu.is_available():
        dev = torch.device("npu:0")
    elif torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    if dev.type == "npu":
        torch.npu.set_device(dev)
    elif dev.type == "cuda":
        torch.cuda.set_device(dev)
    return dev


def main(argv=None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.wait_bias) or (args.wait_bias and args.mode != V4):
        raise ValueError("--wait-bias must be finite and only applies to V4-MFA")
    if args.dynamic_wait and args.mode != V4:
        raise ValueError("--dynamic-wait only applies to V4-MFA")
    if args.mode == V4 and args.repeat_guard:
        raise ValueError("--repeat-guard only applies to FULL/OFF, never to committed V4 text")
    if args.num_beams < 1:
        raise ValueError("--num-beams must be positive")
    if args.mode in (V4, FULL) and args.snapshot is None:
        raise ValueError(f"--snapshot is required for mode {args.mode}")
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError(f"Invalid shard {args.shard_id}/{args.num_shards}")
    max_tokens = args.max_tokens if args.max_tokens is not None else (32 if args.mode == V4 else 200)
    packet_sizes = parse_packet_sizes(args.packet_samples)
    device = _select_device(args.device)

    all_rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    shard_rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard_id]
    if args.limit > 0:
        shard_rows = shard_rows[: args.limit]
    if not shard_rows:
        raise ValueError("Selected shard has 0 utterances")

    checkpoint_sha256 = None
    run_id = args.run_id
    if args.mode == OFF:
        identity, _ = compute_identity(
            acoustic_ckpt=args.acoustic_ckpt, sv_dir=args.sv_dir, qwen_dir=args.qwen_dir,
            projector_file=args.projector_file, experiment=OFF,
            verify_acoustic_sha256=EXPECTED_ACOUSTIC_SHA256,
        )
        raw = build_offline_model(args.qwen_dir, args.projector_file, args.multitask, device)
        checkpoint_sha256 = identity["projector_sha256"]
        run_id = run_id or "off-public"
    else:
        identity, _ = compute_identity(
            acoustic_ckpt=args.acoustic_ckpt, sv_dir=args.sv_dir, qwen_dir=args.qwen_dir,
            projector_file=args.projector_file, experiment=args.mode,
            verify_acoustic_sha256=EXPECTED_ACOUSTIC_SHA256,
        )
        raw = build_model(args.qwen_dir, args.projector_file, args.multitask, args.mode, device)
        meta = load_snapshot(args.snapshot, raw, identity)
        checkpoint_sha256 = meta["files"]["weights.pt"]
        run_id = run_id or meta["run_id"]
    raw.eval()

    if args.mode == V4 and args.num_beams != 1:
        raise ValueError("V4-MFA requires greedy decoding (--num-beams 1)")
    fast_engine = None
    use_cache = args.backend != "reference"
    if args.num_beams == 1 and args.backend in ("fused-eager", "fused-ge"):
        from npu_fast_qwen import FastQwenEngine
        raw.merge_lora()
        fast_engine = FastQwenEngine(
            raw.llm, raw.tokenizer, max_batch_size=1, max_cache_len=args.max_cache,
            compile_graph=(args.backend == "fused-ge"),
        )
        fast_engine.warmup(warmup_rescore=False)

    offline_adapter = None
    frontend = encoder = None
    if args.mode == OFF and not args.use_streaming_acoustic:
        offline_adapter = OfflineSenseVoiceAdapter(args.sv_dir, device, psd_mode=args.off_psd)
    else:
        frontend = StreamingFeatureExtractor(str(args.sv_dir / "am.mvn"), dither=0.0)
        encoder = load_acoustic(
            str(args.sv_dir), device, checkpoint=args.acoustic_ckpt,
            freeze=True, verify_sha256=EXPECTED_ACOUSTIC_SHA256,
        )

    extra_cfg = {
        "warmup_utterances": int(args.warmup_utterances),
        "off_psd": args.off_psd if args.mode == OFF else None,
        "use_streaming_acoustic": bool(args.use_streaming_acoustic) if args.mode == OFF else True,
        "off_task_prefix": [0, 1, 2, 2] if (args.mode == OFF and not args.use_streaming_acoustic) else None,
    }

    if args.wait_bias:
        extra_cfg["wait_bias"] = args.wait_bias
    if args.dynamic_wait:
        extra_cfg["ctx_policy"] = "dynamic"

    def run_row(row: dict, *, on_event=None, collect: bool = False) -> list[dict]:
        uid = row["key"]
        wave = read_pcm(row["path"])
        if args.mode == V4:
            stream = AcousticStream(uid, frontend, encoder, device)
            return stream_v4_utterance(
                raw, stream, wave, uid, run_id, on_event=on_event,
                pace=args.pace, packet_samples=packet_sizes, use_cache=use_cache,
                max_tokens=max_tokens, max_cache=args.max_cache,
                checkpoint_sha256=checkpoint_sha256, fast_engine=fast_engine,
                requested_backend=args.backend, extra_config=extra_cfg, collect=collect,
            )
        factory = (lambda k: AcousticStream(k, frontend, encoder, device)) if offline_adapter is None else None
        ev = decode_whole_sentence(
            raw, args.mode, wave, uid, run_id, acoustic_factory=factory,
            offline_adapter=offline_adapter, pace=args.pace, packet_samples=packet_sizes,
            use_cache=use_cache, max_tokens=max_tokens, max_cache=args.max_cache,
            checkpoint_sha256=checkpoint_sha256, fast_engine=fast_engine,
            requested_backend=args.backend if args.num_beams == 1 else "hf-beam",
            allow_backend_fallback=args.allow_backend_fallback,
            num_beams=args.num_beams, repeat_guard=args.repeat_guard, extra_config=extra_cfg,
        )
        if on_event is not None:
            on_event(ev)
        return [ev] if collect else []

    for idx in range(min(args.warmup_utterances, len(shard_rows))):
        _ = run_row(shard_rows[idx], on_event=None, collect=False)

    t0 = time.perf_counter()
    with AsyncJsonlWriter(args.output) as writer:
        for i, row in enumerate(shard_rows, 1):
            events = run_row(row, on_event=writer.write, collect=args.demo)
            if args.demo:
                print_demo_trajectory(row, events)
            if i % 50 == 0 or i == len(shard_rows):
                print(
                    f"[shard {args.shard_id}/{args.num_shards}] {i}/{len(shard_rows)} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
