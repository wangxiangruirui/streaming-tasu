"""Numerical acceptance on a real, fully timestamped training utterance."""
from pathlib import Path
import random
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "online", ROOT / "full-test-clean/driver"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from v4_data import make_plan
from v4_model import V4, IGNORE


def compare_logits(model, x, *, fast_engine=None):
    from v4_session import CachedDecoder
    full = model.llm(inputs_embeds=x.inputs_embeds[None], use_cache=False).logits[0]
    positions = (x.labels != IGNORE).nonzero().flatten().tolist()
    results = {}
    for name in ["recompute", "native"] + (["fast"] if fast_engine is not None else []):
        decoder = (fast_engine.open_stream(model.wait_id, max_cache=fast_engine.max_cache_len)
                   if name == "fast" else CachedDecoder(model, use_cache=name == "native"))
        cursor, delta, flips = 0, [], []
        for p in positions:
            y = decoder.append(x.inputs_embeds[cursor:p]).float()
            if decoder.length != p:
                raise RuntimeError("cache offset mismatch")
            expected = full[p-1].float()
            delta.append(float((expected - y).abs().max()))
            if int(expected.argmax()) != int(y.argmax()):
                flips.append(p)
            cursor = p
        decoder.close()
        results[name] = dict(compared=len(delta), max_abs_delta=max(delta), top1_disagreements=len(flips),
                             first_disagreement=next(iter(flips), None))
    return results


@torch.inference_mode()
def check_future_sequence_invariance(model, x):
    """Perturb future embeddings after block 1 and verify all prior logits remain unchanged."""
    if len(x.block_offsets) < 2:
        return {"skipped": True, "reason": "fewer_than_two_blocks"}
    cut = x.block_offsets[0][1]
    base = model.llm(inputs_embeds=x.inputs_embeds[None], use_cache=False).logits[0, :cut].float()
    altered = x.inputs_embeds.clone()
    altered[cut:] = altered[cut:] * -3.0 + 1.0
    pert = model.llm(inputs_embeds=altered[None], use_cache=False).logits[0, :cut].float()
    max_diff = float((base - pert).abs().max())
    torch.testing.assert_close(base, pert, rtol=0, atol=0)
    return {"cut_position": cut, "max_abs_delta": max_diff, "equal": True}


@torch.inference_mode()
def check_real(row, raw, frontend, encoder, fast_engine=None):
    from tasu_v31_acoustic import AcousticStream, read_pcm, reference_batch, FIRST_PACKET
    if raw.experiment != V4:
        raise ValueError("use the interleaved model for the protocol check")
    raw.eval()
    uid, wave = row["key"], read_pcm(row["path"])
    def stream(w, sizes):
        state = AcousticStream(uid, frontend, encoder, raw.device)
        offset, blocks, i = 0, [], 0
        while offset < len(w):
            end = min(len(w), offset + sizes[i % len(sizes)])
            blocks.extend(state.push(w[offset:end], end == len(w)))
            offset, i = end, i + 1
        if state.push(w[:0], True):
            raise RuntimeError("duplicate end produced blocks")
        return blocks
    gold = reference_batch(frontend, encoder, raw.device, [(uid, wave)])[0]
    plan = make_plan(row, raw.tokenizer, [b.frame_count for b in gold], len(wave))
    report = {"id": uid, "num_samples": len(wave), "packets": {}, "plan": []}
    for b, p in zip(gold, plan.block_plans, strict=True):
        if (p.ready_sample, p.core_end_sample) != (b.ready_sample, b.core_end_sample):
            raise ValueError("training and streaming clocks differ")
        report["plan"].append(dict(chunk=b.chunk, frame_start=b.frame_start, count=b.frame_count,
                                   core=b.core_end_sample, ready=b.ready_sample, flush=b.is_flush,
                                   repeat=b.boundary_repeat, compressed=len(b.compressed_probs),
                                   blank_rows=b.blank_rows, text=raw.tokenizer.decode(p.delta_ids)))
    rng = random.Random(42)
    for tag, sizes in [("tiny", [79, 321]), ("regular", [FIRST_PACKET, 10560]),
                       ("random", [rng.randrange(1, 30000) for _ in range(23)]), ("all", [len(wave)])]:
        seen = stream(wave, sizes)
        prob_delta, proj_delta = [], []
        for a, b in zip(gold, seen, strict=True):
            spec = lambda v: (v.chunk, v.frame_start, v.frame_count, v.core_end_sample,
                              v.ready_sample, v.is_flush, len(v.compressed_probs))
            if spec(a) != spec(b):
                raise ValueError(f"{uid} {tag} plan mismatch {spec(a)} {spec(b)}")
            prob_delta.append(float((a.probs-b.probs).abs().max()))
            proj_delta.append(float((raw.project(a.compressed_probs)-raw.project(b.compressed_probs)).abs().max()))
        report["packets"][tag] = {"probs": max(prob_delta), "projected": max(proj_delta)}
    if len(wave) > FIRST_PACKET:
        altered = wave.copy()
        altered[FIRST_PACKET:] = 0
        variants = [stream(w, [FIRST_PACKET, len(w)])[0] for w in (wave, altered)]
        torch.testing.assert_close(variants[0].probs, variants[1].probs, rtol=0, atol=0)
        report["future_audio"] = "equal"
    groups = [b.delta_ids for b in plan.block_plans]
    x = raw.examples([([b.compressed_probs for b in gold], groups)])[0]
    full_logits = raw.llm(inputs_embeds=x.inputs_embeds[None], use_cache=False).logits[0]
    first_chunk_end = x.kinds.index("chunk_end")
    audio_end_pos = x.kinds.index("audio_end")
    report["initial_stop_logits"] = {
        "first_chunk_end": {
            "pos": first_chunk_end,
            "wait": float(full_logits[first_chunk_end, raw.wait_id].float()),
            "eos": float(full_logits[first_chunk_end, raw.eos_id].float()),
            "top_id": int(full_logits[first_chunk_end].argmax()),
        },
        "audio_end": {
            "pos": audio_end_pos,
            "wait": float(full_logits[audio_end_pos, raw.wait_id].float()),
            "eos": float(full_logits[audio_end_pos, raw.eos_id].float()),
            "top_id": int(full_logits[audio_end_pos].argmax()),
        },
    }
    report["future_sequence"] = check_future_sequence_invariance(raw, x)
    report["control_diagnostics"] = raw.control_diagnostics()
    report["sequence_len"] = len(x.labels)
    report["labels"] = x.labels.tolist()
    report["types"] = x.kinds
    report["target_counts"] = x.target_counts
    report["cache"] = compare_logits(raw, x, fast_engine=fast_engine)
    return report
