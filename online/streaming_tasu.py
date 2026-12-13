#!/usr/bin/env python3
"""Stream CTC previews and send one TASU rescored result per audio segment."""

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
import torch_npu
from transformers import LogitsProcessorList

from ctc_stream import PosteriorStream
from final_decoder import CandidateScorer
from kenlm_fusion import KenLMFusion
from live_endpoint import LiveEndpoint
from npu_fast_qwen import FastQwenEngine
from pcm_stream import PCMStream
from subtitles import PartialTranscript

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "full-test-clean/assets"
SENSEVOICE = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/SenseVoiceSmall")
SAMPLE_RATE = 16000
STRIDE = 960


def add_module_paths():
    paths = [ROOT / "phase-a", ROOT / "phase-b", ROOT / "full-test-clean/driver"]
    sys.path[:0] = [str(path) for path in paths]


class SentencePieces:
    def __init__(self, normalize):
        self.pieces = json.loads((SENSEVOICE / "tokens.json").read_text(encoding="utf-8"))
        self.ids = {symbol: i for i, symbol in enumerate(self.pieces)}
        self.processor = spm.SentencePieceProcessor(
            model_file=str(SENSEVOICE / "chn_jpn_yue_eng_ko_spectok.bpe.model")
        )
        self.normalize = normalize

    def decode(self, ids):
        return self.processor.decode([self.pieces[i] for i in ids]).strip()

    def encode(self, text):
        pieces = self.processor.encode_as_pieces(self.normalize(text))
        return [self.ids[piece] for piece in pieces if self.ids.get(piece, 0) > 2]


class FinalDecoder:
    def __init__(self, args, device):
        from blank_psd import psd_with_compressed_blank
        from eval_phase_b import load_phase_b_model
        from eval_streaming import (
            ASR_PROMPT_TEXT, PROMPT_TEMPLATE, build_prompt_merged_embeds,
            PerSampleBudgetAndLoopProcessor, score_candidates_llm, tail_trim_candidate,
        )
        from sweep_rescore import pick_candidate

        self.device = device
        self.speech_compression = psd_with_compressed_blank
        self.merge_prompt = build_prompt_merged_embeds
        self.trim_tail = tail_trim_candidate
        self.pick_candidate = pick_candidate
        self.budget_processor = PerSampleBudgetAndLoopProcessor
        self.llm_attn = getattr(args, "llm_attn", "sdpa")
        self.llm, self.projector, self.tokenizer = load_phase_b_model(
            args.ckpt_dir, device, attn_implementation=self.llm_attn
        )
        self.prompt = torch.tensor(self.tokenizer.encode(PROMPT_TEMPLATE.format(ASR_PROMPT_TEXT)), device=device)
        scores = json.loads(args.rescore_config.read_text(encoding="utf-8"))
        self.weights = scores["best"]["config"] if "best" in scores else scores
        self.beams = args.qwen_beams
        self.max_new_tokens = args.max_new_tokens
        self.dynamic_budget = bool(getattr(args, "generation_guards", False) or getattr(args, "dynamic_budget", False))
        self.loop_guard = bool(getattr(args, "generation_guards", False) or getattr(args, "loop_guard", False))
        self.guards = self.dynamic_budget and self.loop_guard
        self.agree_fast_path = args.agree_fast_path
        self.ctc_speculative = bool(getattr(args, "ctc_speculative", False))
        self.ctc_rescore_only = bool(getattr(args, "ctc_rescore_only", False))
        self.ctc_rescore_topk = int(getattr(args, "ctc_rescore_topk", 8))

        requested_engine = getattr(args, "llm_engine", "fused-ge")
        if self.ctc_rescore_only and requested_engine == "fused-ge":
            requested_engine = "fused-eager"
        if device.type != "npu" and requested_engine == "fused-ge":
            requested_engine = "fused-eager"
        self.llm_engine = requested_engine
        self.fast_engine: FastQwenEngine | None = None
        if requested_engine in ("fused-eager", "fused-ge"):
            cache_len = int(getattr(args, "static_cache_len", 1024))
            compile_graph = (requested_engine == "fused-ge") and (not self.ctc_rescore_only)
            self.fast_engine = FastQwenEngine(
                self.llm,
                self.tokenizer,
                max_batch_size=1 if self.ctc_rescore_only else self.beams,
                max_cache_len=cache_len,
                compile_graph=compile_graph,
            )
            if compile_graph or (not getattr(args, "no_warmup", False) and device.type == "npu"):
                compile_ms = self.fast_engine.warmup(warmup_rescore=True)
                print(
                    f"[FastQwenEngine] engine={requested_engine} attn={self.llm_attn} "
                    f"beams={self.beams} cache={cache_len} warmup_ms={compile_ms:.1f}",
                    file=sys.stderr,
                    flush=True,
                )

        shared_fn = self.fast_engine.score_candidates_shared_prefix if self.fast_engine is not None else None
        self.score_text = CandidateScorer(score_candidates_llm, args.scoring_mode, shared_prefix_fn=shared_fn)

    def _embeddings(self, log_probs):
        frame_probs = torch.from_numpy(log_probs).to(self.device).exp().unsqueeze(0)
        lengths = torch.tensor([len(log_probs)], device=self.device)
        compressed, lengths = self.speech_compression(frame_probs, lengths)
        projected = self.projector(compressed.float())
        return self.merge_prompt(
            projected, lengths, self.prompt, self.tokenizer.default_speech_token,
            self.llm.get_input_embeddings(),
        )

    def endpoint_probabilities(self, log_probs, ctc_text):
        _, _, candidates = self._embeddings(log_probs)
        prefix = candidates[0]
        text_ids = self.tokenizer.encode(ctc_text, add_special_tokens=False)
        text = self.llm.get_input_embeddings()(torch.tensor(text_ids, dtype=torch.long, device=self.device))
        seq = torch.cat((prefix, text), dim=0)
        scores = self.llm(inputs_embeds=seq[None], use_cache=False, logits_to_keep=1).logits[0, -1].float()
        probabilities = scores.softmax(-1)
        result = {"eos_probability": float(probabilities[self.tokenizer.eos_token_id].item())}
        wait_id = getattr(self.tokenizer, "tasu_wait_token_id", None)
        if wait_id is not None:
            result["wait_probability"] = float(probabilities[wait_id].item())
        return result

    def finalize(self, log_probs, greedy_text, beams, pieces):
        started = time.perf_counter()
        embeds, mask, prefixes = self._embeddings(log_probs)
        prefill_input_ms = (time.perf_counter() - started) * 1000
        wait_id = getattr(self.tokenizer, "tasu_wait_token_id", None)
        top_ctc = pieces.decode(beams[0][0])

        # Mode A: CTC N-best single-forward LLM rescoring (zero autoregressive decode).
        if self.ctc_rescore_only:
            started_rr = time.perf_counter()
            pool = {}

            def add_ctc(text, source):
                text = " ".join(text.split())
                pool.setdefault(text, {"text": text, "source": source, "words": len(text.split())})

            add_ctc(greedy_text, "ctc_greedy")
            for i, (ids, _) in enumerate(beams[:self.ctc_rescore_topk]):
                add_ctc(pieces.decode(ids), f"ctc_beam_{i}")
            candidates = list(pool.values())
            timings = {
                "prepare_prompt_ms": round(prefill_input_ms, 3),
                "generate_ms": 0.0,
                "generation_budget": 0,
                "qwen_ctc_top1_agree": False,
                "qwen_unique_text_candidates": 0,
                "ctc_rescore_only": True,
                "candidate_pool_size": len(candidates),
            }
            if len(candidates) == 1:
                return {
                    "text": candidates[0]["text"],
                    "source": candidates[0]["source"],
                    "qwen_top": "",
                    "rerank_ms": 0.0,
                    **timings,
                }
            scores, lengths = self.score_text(
                self.llm, self.tokenizer, prefixes[0], list(pool), self.device,
            )
            acoustic = torch.from_numpy(log_probs)
            for candidate, score, length in zip(candidates, scores, lengths):
                ids = pieces.encode(candidate["text"])
                if not ids:
                    ctc = float(acoustic[:, 0].sum())
                elif len(ids) > len(acoustic):
                    ctc = float("-inf")
                else:
                    ctc = float(-F.ctc_loss(
                        acoustic[:, None], torch.tensor(ids), torch.tensor([len(acoustic)]),
                        torch.tensor([len(ids)]), blank=0, reduction="sum", zero_infinity=False,
                    ))
                candidate.update(ctc_logp=ctc, llm_logp=score, llm_len=length)
            selected = self.pick_candidate(
                {"frames": len(acoustic), "candidates": candidates}, self.weights,
            )
            if self.score_text.last_audit is not None:
                audit = dict(self.score_text.last_audit)
                alternate = [dict(candidate, llm_logp=score)
                             for candidate, score in zip(candidates, audit.pop("alternate_scores"))]
                alternative = self.pick_candidate({"frames": len(acoustic), "candidates": alternate}, self.weights)
                audit["same_final_text"] = alternative["text"] == selected["text"]
                audit["same_final_source"] = alternative["source"] == selected["source"]
                timings["scoring_audit"] = audit
            return {
                "text": selected["text"],
                "source": selected["source"],
                "qwen_top": "",
                "rerank_ms": round((time.perf_counter() - started_rr) * 1000, 3),
                **timings,
            }

        # Mode B: Qwen generation (fast fused-ge / fused-eager / CTC-speculative / HF generate).
        limit = self.max_new_tokens
        if self.dynamic_budget:
            acoustic_tokens = len(self.tokenizer.encode(greedy_text, add_special_tokens=False))
            limit = min(limit, max(12, math.ceil(1.4 * acoustic_tokens + 12)))

        started = time.perf_counter()
        gen_stats = {}
        beam_lengths: list[int] = []
        last_greedy_token: int | None = None

        if self.fast_engine is not None:
            if self.ctc_speculative:
                draft_ids = self.tokenizer.encode(top_ctc, add_special_tokens=False) if top_ctc else []
                seqs, gen_stats = self.fast_engine.generate_speculative(
                    prefixes[0],
                    draft_ids,
                    max_new_tokens=limit,
                    eos_token_id=self.tokenizer.eos_token_id,
                    wait_token_id=wait_id,
                    enable_loop_guard=self.loop_guard,
                )
            else:
                seqs, gen_stats = self.fast_engine.generate(
                    prefixes[0],
                    num_beams=self.beams,
                    max_new_tokens=limit,
                    eos_token_id=self.tokenizer.eos_token_id,
                    wait_token_id=wait_id,
                    length_penalty=1.0,
                    enable_loop_guard=self.loop_guard,
                )
            beam_lengths = [len(s) for s in seqs]
            if seqs and seqs[0]:
                last_greedy_token = int(seqs[0][-1])
            qwen = self.tokenizer.batch_decode(seqs, skip_special_tokens=True)
        else:
            options = {}
            if self.loop_guard:
                guard = self.budget_processor(None, self.beams, self.tokenizer.eos_token_id,
                                              enable_loop_guard=True, wait_token_id=wait_id)
                options["logits_processor"] = LogitsProcessorList([guard])
            stop_ids = self.tokenizer.eos_token_id
            if wait_id is not None:
                stop_ids = [stop_ids, wait_id]
            generated = self.llm.generate(
                inputs_embeds=embeds, attention_mask=mask, do_sample=False, min_length=0,
                num_beams=self.beams, num_return_sequences=self.beams, length_penalty=1.0,
                max_new_tokens=limit, bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=stop_ids, pad_token_id=self.tokenizer.pad_token_id,
                **options,
            )
            pad_id = self.tokenizer.pad_token_id
            stop_set = {self.tokenizer.eos_token_id} | ({wait_id} if wait_id is not None else set())
            for row in generated.tolist():
                # Length up to first terminator (inclusive) for diagnosing slow beam tails.
                end_idx = next((idx + 1 for idx, t in enumerate(row) if t in stop_set), len(row))
                beam_lengths.append(end_idx)
            if generated.numel():
                last_greedy_token = int(generated[0, -1])
            qwen = self.tokenizer.batch_decode(generated, skip_special_tokens=True)

        generate_ms = (time.perf_counter() - started) * 1000
        ctc_normalized = pieces.normalize(top_ctc)
        agreement = bool(ctc_normalized) and pieces.normalize(qwen[0]) == ctc_normalized
        timings = {
            "prepare_prompt_ms": round(prefill_input_ms, 3),
            "generate_ms": round(generate_ms, 3),
            "generation_budget": limit,
            "qwen_beam_lengths": beam_lengths,
            "qwen_ctc_top1_agree": agreement,
            "qwen_unique_text_candidates": len({" ".join(text.split()) for text in qwen}),
            **gen_stats,
        }
        if wait_id is not None and self.beams == 1 and last_greedy_token is not None:
            timings["qwen_greedy_stop"] = {wait_id: "wait", self.tokenizer.eos_token_id: "eos"}.get(last_greedy_token)
        if self.agree_fast_path and agreement:
            return {"text": qwen[0].strip(), "source": "qwen_ctc_agreement", "qwen_top": qwen[0],
                    "rerank_ms": 0.0, **timings}
        started = time.perf_counter()
        pool = {}

        def add(text, source):
            text = " ".join(text.split())
            pool.setdefault(text, {"text": text, "source": source, "words": len(text.split())})

        for i, text in enumerate(qwen):
            add(text, f"qwen_beam_{i}")
        add(greedy_text, "ctc_greedy")
        for i, (ids, _) in enumerate(beams[:2]):
            add(pieces.decode(ids), f"ctc_beam_{i}")
        for i, text in enumerate(qwen):
            trimmed = self.trim_tail(text, greedy_text)
            if trimmed:
                add(trimmed, f"qwen_trimmed_{i}")
        candidates = list(pool.values())
        timings["candidate_pool_size"] = len(candidates)
        scores, lengths = self.score_text(
            self.llm, self.tokenizer, prefixes[0], list(pool), self.device,
        )
        acoustic = torch.from_numpy(log_probs)
        for candidate, score, length in zip(candidates, scores, lengths):
            ids = pieces.encode(candidate["text"])
            if not ids:
                ctc = float(acoustic[:, 0].sum())
            elif len(ids) > len(acoustic):
                ctc = float("-inf")
            else:
                ctc = float(-F.ctc_loss(
                    acoustic[:, None], torch.tensor(ids), torch.tensor([len(acoustic)]),
                    torch.tensor([len(ids)]), blank=0, reduction="sum", zero_infinity=False,
                ))
            candidate.update(ctc_logp=ctc, llm_logp=score, llm_len=length)
        selected = self.pick_candidate(
            {"frames": len(acoustic), "candidates": candidates}, self.weights,
        )
        if self.score_text.last_audit is not None:
            audit = dict(self.score_text.last_audit)
            alternate = [dict(candidate, llm_logp=score)
                         for candidate, score in zip(candidates, audit.pop("alternate_scores"))]
            alternative = self.pick_candidate({"frames": len(acoustic), "candidates": alternate}, self.weights)
            audit["same_final_text"] = alternative["text"] == selected["text"]
            audit["same_final_source"] = alternative["source"] == selected["source"]
            timings["scoring_audit"] = audit
        return {"text": selected["text"], "source": selected["source"], "qwen_top": qwen[0],
                "rerank_ms": round((time.perf_counter() - started) * 1000, 3), **timings}


class StreamingSession:
    """One acoustic state, one decoder state and a monotonic event revision per stream."""

    def __init__(self, model, frontend, pieces, device, args, final_decoder):
        self.model = model
        self.frontend = frontend
        self.pieces = pieces
        self.device = device
        self.args = args
        self.final_decoder = final_decoder
        fusion = getattr(args, "partial_fusion", None)
        self.fusion = fusion.new_session() if fusion is not None else None
        self.started = time.perf_counter()
        self.samples = 0
        self.received_audio_samples = 0
        self.packet_id = 0
        self.packet_received_elapsed_ms = None
        self.packet_encode_ms = 0.0
        self.audio_eof_elapsed_ms = None
        self.segment = 0
        self.revision = 0
        self.closed = False
        self._reset_segment(0)

    def _reset_segment(self, start_sample):
        self.segment_start_sample = start_sample
        self.audio = []
        self.features = self.frontend.new_state()
        self.encoder = self.model.init_state(
            1, tier_frames=self.args.chunk, max_tier_frames=max(16, self.args.chunk),
            device=self.device,
        )
        self.posterior = PosteriorStream(blank_threshold=self.args.blank_probability, vocab_size=len(self.pieces.pieces))
        self.preview_posterior = self.posterior
        if self.fusion is not None:
            self.fusion.reset()
            self.preview_posterior = PosteriorStream(
                blank_threshold=self.args.blank_probability, vocab_size=len(self.pieces.pieces),
                fusion=self.fusion, retain_probabilities=False,
            )
        self.pending_features = None
        self.partial_transcript = PartialTranscript(
            confirm_blocks=getattr(self.args, "stable_confirm_blocks", 2)
        )
        self.last_probe = None

    def _encode(self, pcm, final):
        features, _, self.features = self.frontend.push(pcm, final, self.features)
        if self.args.right:
            return self._encode_block(features, final)
        # The zero-lookahead encoder expects each call to define a whole block.
        if self.pending_features is not None:
            features = np.concatenate((self.pending_features, features))
        tier = self.args.chunk
        count = len(features) if final else len(features) - len(features) % tier
        self.pending_features = None if final else features[count:].copy()
        blocks = [self._encode_block(features[start:min(start + tier, count)], final and start + tier >= count)
                  for start in range(0, count, tier)]
        if blocks:
            return np.concatenate(blocks) if len(blocks) > 1 else blocks[0]
        return self._encode_block(features[:0], final)

    def _encode_block(self, features, final):
        result = self.model.forward_online(
            torch.from_numpy(features)[None].to(self.device), self.encoder, is_final=final,
        )
        length = int(result.out_lens[0])
        return result.ctc_logits[0, :length].float().log_softmax(-1).cpu().numpy()

    def _event(self, kind, **fields):
        self.revision += 1
        return {
            "type": kind, "revision": self.revision, "segment": self.segment,
            "frames": self.posterior.frames, "audio_samples": self.samples,
            "received_audio_samples": self.received_audio_samples,
            "segment_start_sample": self.segment_start_sample, "packet_id": self.packet_id,
            "packet_received_elapsed_ms": self.packet_received_elapsed_ms,
            "packet_encode_ms": round(self.packet_encode_ms, 3),
            "replay_paced": self.args.pace,
            "elapsed_ms": round((time.perf_counter() - self.started) * 1000, 3), **fields,
        }

    def _partials(self, log_probs, *, probe=False):
        top_k = max(1, int(getattr(self.args, "stable_candidates", 3)))
        for start in range(0, len(log_probs), self.args.chunk):
            frame_tokens = self._advance(log_probs[start:start + self.args.chunk])
            candidates = [self.pieces.decode(ids) for ids, _ in self.preview_posterior.nbest()[:top_k]]
            subtitle = self.partial_transcript.update(candidates)
            if getattr(self.args, "ctc_timing_trace", False):
                subtitle["ctc_frame_token_ids"] = frame_tokens.tolist()
            blocks = (self.posterior.frames + self.args.chunk - 1) // self.args.chunk
            ready = self.segment_start_sample + 880 + STRIDE * (blocks * self.args.chunk + self.args.right - 1)
            yield self._event("partial", ready_audio_samples=min(ready, self.samples), **subtitle)
            if probe:
                event = self._probe()
                if event is not None:
                    yield event

    def _final(self, reason, *, suppress_text=False, **fields):
        started = time.perf_counter()
        beams = self.posterior.nbest()
        ctc_text = self.pieces.decode(beams[0][0])
        greedy_text = self.pieces.decode(self.posterior.greedy)
        preview = self.pieces.decode(self.preview_posterior.nbest()[0][0])
        if suppress_text:
            result = {"text": "", "source": "vad_silence_gate"}
        elif self.final_decoder is not None and self.posterior.all_blank:
            result = {"text": "", "source": "ctc_blank_gate", "qwen_top": ""}
        elif self.final_decoder is not None:
            result = self.final_decoder.finalize(
                self.posterior.log_probs(), greedy_text,
                beams, self.pieces,
            )
        else:
            result = {"text": ctc_text, "source": "ctc_beam_0"}
        return self._event(
            "final", reason=reason, preview=preview, ctc_top=ctc_text, ctc_greedy=greedy_text, **result,
            final_decode_ms=round((time.perf_counter() - started) * 1000, 3), **fields,
        )

    def _ingest(self, pcm, final):
        if len(pcm):
            self.audio.append(pcm.copy())
        self.samples += len(pcm)
        started = time.perf_counter()
        output = self._encode(pcm, final)
        self.packet_encode_ms += (time.perf_counter() - started) * 1000
        return output

    def _advance(self, log_probs):
        frame_tokens = self.posterior.push(log_probs)
        if self.preview_posterior is not self.posterior:
            self.preview_posterior.push(log_probs)
        return frame_tokens

    def _cut(self, pcm, cut, reason, suppress_text):
        """Finalize exactly [segment_start, cut) and return already received right-side PCM."""
        if cut >= self.samples:
            left = cut - self.samples
            yield from self._partials(self._ingest(pcm[:left], True))
            tail = pcm[left:]
        else:
            # A late endpoint revises the acoustic prefix already shown. Replaying the
            # two pieces keeps feature windows and lookahead on their respective sides.
            start = self.segment_start_sample
            audio = np.concatenate([*self.audio, pcm])
            offset = cut - start
            self.samples = start
            self._reset_segment(start)
            self._advance(self._ingest(audio[:offset], True))
            tail = audio[offset:]
        yield self._final(reason, cut_audio_samples=cut, suppress_text=suppress_text)
        self.segment += 1
        self._reset_segment(cut)
        return tail

    def _probe(self):
        blank = self.posterior.trailing_blank_frames
        if blank < self.args.minimum_blank_frames:
            return
        run_start = self.posterior.frames - blank
        if self.last_probe is not None and self.last_probe[0] == run_start:
            stride = self.args.probe_stride_frames
            if not stride or blank - self.last_probe[1] < stride:
                return
        text = self.partial_transcript.text
        if not text:
            return
        self.last_probe = (run_start, blank)
        started = time.perf_counter()
        probabilities = self.final_decoder.endpoint_probabilities(self.posterior.log_probs(), text)
        eos = probabilities["eos_probability"]
        wait = probabilities.get("wait_probability")
        return self._event(
            "eos_probe", **probabilities, trailing_blank_frames=blank,
            endpoint_candidate=eos >= self.args.eos_threshold and (wait is None or eos > wait),
            probe_compute_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    @torch.inference_mode()
    def accept(self, pcm, *, is_final=False, endpoint_sample=None, endpoint_reason="external_endpoint",
               suppress_final_text=False):
        """Consume 16 kHz mono PCM with an optional trusted absolute endpoint sample."""
        if self.closed:
            if is_final and not len(pcm):
                return
            raise ValueError("Audio stream is already closed")
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1:
            raise ValueError("StreamingSession accepts mono PCM")
        received_end = self.samples + len(pcm)
        if endpoint_sample is not None and not self.segment_start_sample < endpoint_sample <= received_end:
            raise ValueError("Endpoint must follow the previous cut and lie in received audio")
        self.packet_id += 1
        self.received_audio_samples = received_end
        self.packet_received_elapsed_ms = round((time.perf_counter() - self.started) * 1000, 3)
        self.packet_encode_ms = 0.0
        if is_final:
            self.audio_eof_elapsed_ms = self.packet_received_elapsed_ms
        if endpoint_sample is not None and not (is_final and endpoint_sample == received_end):
            pcm = yield from self._cut(pcm, endpoint_sample, endpoint_reason, suppress_final_text)
        log_probs = self._ingest(pcm, is_final)
        yield from self._partials(log_probs, probe=self.args.endpoint == "probe" and not is_final)
        if is_final:
            self.closed = True
            if self.segment == 0 or self.samples > self.segment_start_sample:
                yield self._final("audio_eos", cut_audio_samples=self.samples, suppress_text=suppress_final_text,
                                  audio_eof_elapsed_ms=self.audio_eof_elapsed_ms)


@torch.inference_mode()
def check_reference(session, wave):
    features, count, _ = session.frontend.push(wave, True, session.frontend.new_state())
    block = session.args.chunk
    lengths = torch.tensor([count])
    blocks = torch.tensor([[min(block, count - i) for i in range(0, count, block)]])
    online = session.posterior.log_probs()
    if len(online) != count:
        raise AssertionError(f"Expected {count} committed frames, got {len(online)}")
    if count == 0:
        return {"type": "parity", "frames": 0, "max_posterior_delta": 0.0, "argmax_differences": 0}
    result = session.model.forward_reference(
        torch.from_numpy(features)[None].to(session.device),
        lengths, blocks, torch.tensor([block]),
    )
    reference = result.ctc_logits[0].float().softmax(-1).cpu().numpy()
    online = np.exp(online)
    return {
        "type": "parity", "frames": count,
        "max_posterior_delta": float(np.abs(online - reference).max()),
        "argmax_differences": int((online.argmax(-1) != reference.argmax(-1)).sum()),
    }


@torch.inference_mode()
def warmup_runtime(acoustic, frontend, pieces, device, args, final_decoder):
    """Run one synthetic utterance end-to-end so acoustic + LLM CANN kernels warm up before utt 0."""
    if device.type != "npu" or getattr(args, "no_warmup", False):
        return 0.0
    started = time.perf_counter()
    # 2.0s synthetic waveform exercises initial, cached-middle, and final-flush acoustic chunks.
    t = np.arange(2 * SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    dummy_wave = (0.02 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    warm_args = argparse.Namespace(**vars(args))
    warm_args.pace = False
    warm_args.endpoint = "audio-eos"
    warm_args.check_reference = False
    warm_session = StreamingSession(acoustic, frontend, pieces, device, warm_args, final_decoder)
    first = warm_args.packet_samples or (880 + STRIDE * (warm_args.chunk + warm_args.right - 1))
    packet_size = warm_args.packet_samples or STRIDE * warm_args.chunk
    ends = sorted(set(range(first, len(dummy_wave), packet_size)).union([len(dummy_wave)]))
    saved_max = final_decoder.max_new_tokens if final_decoder is not None else None
    saved_agree = final_decoder.agree_fast_path if final_decoder is not None else None
    did_full_finalize = False
    try:
        if final_decoder is not None:
            final_decoder.max_new_tokens = min(final_decoder.max_new_tokens, 8)
            final_decoder.agree_fast_path = False
        start = 0
        for end in ends:
            for ev in warm_session.accept(dummy_wave[start:end], is_final=(end == len(dummy_wave))):
                if ev.get("type") == "final" and ev.get("source") not in ("ctc_blank_gate", "vad_silence_gate"):
                    did_full_finalize = True
            start = end
        # Always warm up FinalDecoder.finalize (projector + generate/speculative + rescorer + ctc_loss)
        # if the synthetic sine wave triggered ctc_blank_gate.
        if final_decoder is not None and not did_full_finalize and warm_session.posterior.frames > 0:
            lp = warm_session.posterior.log_probs().copy()
            word_ids = [
                idx for idx, piece in enumerate(pieces.pieces)
                if idx > 3 and any(ch.isalpha() for ch in piece)
            ][:2]
            if len(word_ids) == 2 and lp.shape[0] >= 2:
                lp[0, :] = -20.0
                lp[0, word_ids[0]] = 0.0
                lp[1, :] = -20.0
                lp[1, word_ids[1]] = 0.0
                txt_pair = pieces.decode(tuple(word_ids)) or "a"
                _ = final_decoder.finalize(
                    lp,
                    txt_pair,
                    [(tuple(word_ids), 0.0), ((word_ids[0],), -0.5)],
                    pieces,
                )
    finally:
        if final_decoder is not None:
            if saved_max is not None:
                final_decoder.max_new_tokens = saved_max
            if saved_agree is not None:
                final_decoder.agree_fast_path = saved_agree
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(f"[Warmup] e2e_warmup_ms={elapsed_ms:.1f}", file=sys.stderr, flush=True)
    return elapsed_ms


def load_runtime(args):
    add_module_paths()
    from eval_streaming import normalize_for_sv
    from tasu_v31_acoustic import StreamingFeatureExtractor, load_acoustic

    device = torch.device(args.device)
    if device.type == "npu":
        torch.npu.set_device(device.index or 0)
    acoustic = load_acoustic(SENSEVOICE, device, checkpoint=args.checkpoint, right_context=args.right)
    frontend = StreamingFeatureExtractor(str(SENSEVOICE / "am.mvn"), dither=0.)
    pieces = SentencePieces(normalize_for_sv)
    if args.kenlm is not None:
        args.partial_fusion = KenLMFusion.from_path(
            args.kenlm, pieces.pieces, weight=args.kenlm_weight, word_bonus=args.kenlm_word_bonus,
            word_case=args.kenlm_word_case,
        )
    final = None if args.ctc_only else FinalDecoder(args, device)
    warmup_runtime(acoustic, frontend, pieces, device, args, final)
    return acoustic, frontend, pieces, device, args, final


def write_event(stream, utterance, event):
    stream.write(json.dumps({"id": utterance, **event}, ensure_ascii=False) + "\n")
    stream.flush()


def replay_wave(stream, session, row, wave):
    args = session.args
    cuts = row.get("endpoint_samples", [])
    if any(type(cut) is not int or not 0 < cut < len(wave) for cut in cuts) or cuts != sorted(set(cuts)):
        raise ValueError(f"{row['key']}: endpoint_samples must be increasing interior sample indexes")
    use_segment_policy = bool(getattr(args, "segment_vad", False) or getattr(args, "segment_max_s", None) is not None)
    if (cuts or use_segment_policy) and args.check_reference:
        raise ValueError("Reference parity checks require an unsplit utterance")
    if cuts and use_segment_policy:
        raise ValueError("Cannot combine manifest endpoint_samples with --segment-vad / --segment-max-s")
    detector = None
    if use_segment_policy:
        max_s = args.segment_max_s if args.segment_max_s is not None else args.max_live_segment_s
        detector = LiveEndpoint(
            round(max_s * SAMPLE_RATE),
            vad=bool(args.segment_vad),
            speech_threshold_dbfs=args.vad_threshold_dbfs,
            silence_frames=math.ceil(args.vad_silence_ms / 20),
        )
    first = args.packet_samples or (880 + STRIDE * (args.chunk + args.right - 1))
    packet_size = args.packet_samples or STRIDE * args.chunk
    ends = sorted(set(range(first, len(wave), packet_size)).union(cuts, [len(wave)]))
    cut_samples = set(cuts)
    start = 0
    for end in ends:
        if args.pace:
            wait = end / SAMPLE_RATE - (time.perf_counter() - session.started)
            if wait > 0:
                time.sleep(wait)
        is_last = end == len(wave)
        if detector is not None:
            events = consume_live_samples(session, detector, wave[start:end], is_final=is_last)
        else:
            boundary = end if end in cut_samples else None
            events = session.accept(wave[start:end], is_final=is_last, endpoint_sample=boundary)
        for event in events:
            write_event(stream, row["key"], event)
        start = end
    if args.check_reference:
        write_event(stream, row["key"], check_reference(session, wave))


def consume_live_samples(session, detector, pcm, *, is_final=False):
    start = session.samples
    offset = 0
    for cut in detector.push(pcm, is_final=is_final):
        end = cut.detected_sample - start
        if not offset <= end <= len(pcm):
            raise RuntimeError("Live detector returned a cut outside the packet clock")
        yield from session.accept(
            pcm[offset:end], endpoint_sample=cut.sample, endpoint_reason=cut.reason,
            suppress_final_text=not cut.emit_final,
        )
        offset = end
    if offset < len(pcm) or is_final:
        yield from session.accept(pcm[offset:], is_final=is_final,
                                  suppress_final_text=is_final and detector.vad and not detector.emit_eof_final)


def read_live_pcm(stream, session):
    args = session.args
    adapter = PCMStream(args.input_rate, channels=args.input_channels, sample_format=args.stdin_pcm)
    detector = LiveEndpoint(
        round(args.max_live_segment_s * SAMPLE_RATE), vad=args.live_vad,
        speech_threshold_dbfs=args.vad_threshold_dbfs,
        silence_frames=math.ceil(args.vad_silence_ms / 20),
    )
    samples = args.packet_samples or max(1, args.input_rate // 50)
    bytes_per_sample = 2 if args.stdin_pcm == "pcm16le" else 4
    nbytes = samples * args.input_channels * bytes_per_sample
    while packet := sys.stdin.buffer.read1(nbytes):
        pcm = adapter.push(packet)
        for event in consume_live_samples(session, detector, pcm):
            write_event(stream, args.stream_id, event)
    for event in consume_live_samples(session, detector, adapter.push(is_final=True), is_final=True):
        write_event(stream, args.stream_id, event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--stdin-pcm", choices=("pcm16le", "float32le"))
    parser.add_argument("--input-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--input-channels", type=int, default=1)
    parser.add_argument("--stream-id", default="stdin")
    parser.add_argument("--max-live-segment-s", type=float, default=30.0)
    parser.add_argument("--live-vad", action="store_true", help="Enable energy-based silence cuts for stdin PCM")
    parser.add_argument("--vad-threshold-dbfs", type=float, default=-42.0)
    parser.add_argument("--vad-silence-ms", type=int, default=500)
    parser.add_argument("--output", required=True, type=Path, help="JSONL path, or - for stdout")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=ASSETS / "best_streaming_ctc.pt")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--chunk", type=int, default=11)
    parser.add_argument("--right", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--packet-samples", type=int, help="Use input packets of this many samples per channel")
    parser.add_argument("--ctc-only", action="store_true")
    parser.add_argument("--ckpt-dir", type=Path)
    parser.add_argument("--rescore-config", type=Path)
    parser.add_argument("--qwen-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--llm-attn", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--llm-engine", choices=FastQwenEngine.engines, default="fused-ge")
    parser.add_argument("--static-cache-len", type=int, default=1024)
    parser.add_argument("--generation-guards", action="store_true",
                        help="Enable both dynamic token budget and loop guard")
    parser.add_argument("--dynamic-budget", action="store_true",
                        help="Cap Qwen max_new_tokens from CTC greedy length (without loop guard)")
    parser.add_argument("--loop-guard", action="store_true",
                        help="Enable short/long-period repetition loop guard (without dynamic budget)")
    parser.add_argument("--agree-fast-path", action="store_true")
    parser.add_argument("--ctc-speculative", action="store_true",
                        help="Lossless CTC-draft parallel verification + GE continuation (requires --qwen-beams 1)")
    parser.add_argument("--ctc-rescore-only", action="store_true",
                        help="Skip Qwen generation and rescore CTC N-best in one forward pass")
    parser.add_argument("--ctc-rescore-topk", type=int, default=8)
    parser.add_argument("--scoring-mode", choices=CandidateScorer.modes, default="reference")
    parser.add_argument("--segment-vad", action="store_true",
                        help="Apply energy-based VAD silence cuts during manifest replay")
    parser.add_argument("--segment-max-s", type=float,
                        help="Cap segment duration in seconds during manifest replay")
    parser.add_argument("--stable-candidates", type=int, default=3,
                        help="Number of top CTC candidates required to agree for stable subtitles")
    parser.add_argument("--stable-confirm-blocks", type=int, default=2,
                        help="Consecutive blocks required to confirm stable subtitle words")
    parser.add_argument("--kenlm", type=Path, help="Use this language model for partial subtitles")
    parser.add_argument("--kenlm-weight", type=float, default=0.2)
    parser.add_argument("--kenlm-word-bonus", type=float, default=0.)
    parser.add_argument("--kenlm-word-case", choices=("lower", "upper", "preserve"), default="lower")
    parser.add_argument("--endpoint", choices=["audio-eos", "probe"], default="audio-eos")
    parser.add_argument("--minimum-blank-frames", type=int)
    parser.add_argument("--probe-stride-frames", type=int, default=0)
    parser.add_argument("--blank-probability", type=float, default=.90)
    parser.add_argument("--eos-threshold", type=float)
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--pace", action="store_true", help="Follow the waveform clock during replay")
    parser.add_argument("--ctc-timing-trace", action="store_true", help="Record per-block greedy CTC frame IDs")
    parser.add_argument("--no-warmup", action="store_true", help="Skip synthetic end-to-end NPU startup warmup")
    args = parser.parse_args()
    if min(args.chunk, args.qwen_beams, args.max_new_tokens, args.static_cache_len,
           args.ctc_rescore_topk, args.stable_candidates, args.stable_confirm_blocks) < 1 or args.right < 0:
        parser.error("Chunk, beam, cache, topk, stability and output lengths must be positive; right context may be zero")
    if args.ctc_speculative and args.ctc_rescore_only:
        parser.error("--ctc-speculative and --ctc-rescore-only are mutually exclusive")
    if args.ctc_speculative and args.qwen_beams != 1:
        parser.error("--ctc-speculative requires --qwen-beams 1")
    if args.ctc_speculative and args.llm_engine == "hf":
        parser.error("--ctc-speculative requires --llm-engine fused-ge or fused-eager")
    if args.segment_max_s is not None and (not math.isfinite(args.segment_max_s) or args.segment_max_s < 0.02):
        parser.error("--segment-max-s must be at least 0.02 seconds")
    if (args.segment_vad or args.segment_max_s is not None) and args.stdin_pcm:
        parser.error("Use --live-vad / --max-live-segment-s for stdin PCM input")
    if args.packet_samples is not None and args.packet_samples < 1:
        parser.error("Packet size must be positive")
    if not 0 <= args.shard_id < args.num_shards or (args.limit is not None and args.limit < 1):
        parser.error("Shard indices and manifest limits must be valid")
    if args.stdin_pcm and (args.pace or args.check_reference or args.num_shards != 1 or args.limit is not None):
        parser.error("Pacing, parity checks, limits and sharding require a manifest")
    if args.live_vad and not args.stdin_pcm:
        parser.error("Live VAD requires stdin PCM input")
    if args.stdin_pcm and (not math.isfinite(args.max_live_segment_s) or args.max_live_segment_s < 0.02
                           or not -120 <= args.vad_threshold_dbfs <= 0
                           or args.vad_silence_ms < 20):
        parser.error("Segment cap and silence must be at least 20 ms, with a threshold from -120 to 0 dBFS")
    if args.probe_stride_frames < 0 or not 0 < args.blank_probability <= 1:
        parser.error("Probe stride must be nonnegative and blank probability must be in (0, 1]")
    if not args.ctc_only and not (args.ckpt_dir and args.rescore_config):
        parser.error("Final decoding requires --ckpt-dir and --rescore-config")
    if args.endpoint == "probe" and (
        args.ctc_only or args.minimum_blank_frames is None or args.minimum_blank_frames < 1
        or args.eos_threshold is None or not 0 < args.eos_threshold <= 1
    ):
        parser.error("EOS probes require Qwen, a positive blank run, and an EOS threshold in (0, 1]")
    stdout = args.output == Path("-")
    with redirect_stdout(sys.stderr) if stdout else nullcontext():
        runtime = load_runtime(args)
    with nullcontext(sys.stdout) if stdout else args.output.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
        if args.stdin_pcm:
            read_live_pcm(stream, StreamingSession(*runtime))
            return
        from tasu_v31_acoustic import read_pcm

        rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows[:args.limit][args.shard_id::args.num_shards]:
            replay_wave(stream, StreamingSession(*runtime), row, read_pcm(row["path"]))


if __name__ == "__main__":
    main()
