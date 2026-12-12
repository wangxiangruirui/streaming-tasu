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
        self.score_text = CandidateScorer(score_candidates_llm, args.scoring_mode)
        self.trim_tail = tail_trim_candidate
        self.pick_candidate = pick_candidate
        self.budget_processor = PerSampleBudgetAndLoopProcessor
        self.llm, self.projector, self.tokenizer = load_phase_b_model(args.ckpt_dir, device)
        self.prompt = torch.tensor(self.tokenizer.encode(PROMPT_TEMPLATE.format(ASR_PROMPT_TEXT)), device=device)
        scores = json.loads(args.rescore_config.read_text(encoding="utf-8"))
        self.weights = scores["best"]["config"] if "best" in scores else scores
        self.beams = args.qwen_beams
        self.max_new_tokens = args.max_new_tokens
        self.guards = args.generation_guards
        self.agree_fast_path = args.agree_fast_path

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
        scores = self.llm(inputs_embeds=seq[None], use_cache=False).logits[0, -1].float()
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
        options = {}
        limit = self.max_new_tokens
        wait_id = getattr(self.tokenizer, "tasu_wait_token_id", None)
        if self.guards:
            acoustic_tokens = len(self.tokenizer.encode(greedy_text, add_special_tokens=False))
            limit = min(limit, max(12, math.ceil(1.4 * acoustic_tokens + 12)))
            guard = self.budget_processor(None, self.beams, self.tokenizer.eos_token_id,
                                          enable_loop_guard=True, wait_token_id=wait_id)
            options["logits_processor"] = LogitsProcessorList([guard])
        started = time.perf_counter()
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
        qwen = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        generate_ms = (time.perf_counter() - started) * 1000
        top_ctc = pieces.decode(beams[0][0])
        ctc_normalized = pieces.normalize(top_ctc)
        agreement = bool(ctc_normalized) and pieces.normalize(qwen[0]) == ctc_normalized
        timings = {"prepare_prompt_ms": round(prefill_input_ms, 3),
                   "generate_ms": round(generate_ms, 3), "generation_budget": limit,
                   "qwen_ctc_top1_agree": agreement,
                   "qwen_unique_text_candidates": len({" ".join(text.split()) for text in qwen})}
        if wait_id is not None and self.beams == 1:
            last_token = int(generated[0, -1])
            timings["qwen_greedy_stop"] = {wait_id: "wait", self.tokenizer.eos_token_id: "eos"}.get(last_token)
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
        self.partial_transcript = PartialTranscript()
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
        for start in range(0, len(log_probs), self.args.chunk):
            frame_tokens = self._advance(log_probs[start:start + self.args.chunk])
            candidates = [self.pieces.decode(ids) for ids, _ in self.preview_posterior.nbest()[:3]]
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
    return acoustic, frontend, pieces, device, args, final


def write_event(stream, utterance, event):
    stream.write(json.dumps({"id": utterance, **event}, ensure_ascii=False) + "\n")
    stream.flush()


def replay_wave(stream, session, row, wave):
    args = session.args
    cuts = row.get("endpoint_samples", [])
    if any(type(cut) is not int or not 0 < cut < len(wave) for cut in cuts) or cuts != sorted(set(cuts)):
        raise ValueError(f"{row['key']}: endpoint_samples must be increasing interior sample indexes")
    if cuts and args.check_reference:
        raise ValueError("Reference parity checks require an unsplit utterance")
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
        boundary = end if end in cut_samples else None
        for event in session.accept(wave[start:end], is_final=end == len(wave), endpoint_sample=boundary):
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
    parser.add_argument("--generation-guards", action="store_true")
    parser.add_argument("--agree-fast-path", action="store_true")
    parser.add_argument("--scoring-mode", choices=CandidateScorer.modes, default="reference")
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
    args = parser.parse_args()
    if min(args.chunk, args.qwen_beams, args.max_new_tokens) < 1 or args.right < 0:
        parser.error("Chunk, beam and output lengths must be positive; right context may be zero")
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
