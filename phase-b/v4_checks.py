"""Numerical acceptance on real, fully timestamped training utterances.

Covers four-way teacher-forced logit parity (full causal forward, recompute,
native KV cache, and FastQwenStream including compiled GE ``append_token`` steps),
four-way free-run chunk decoding parity, packet invariance, and future-context
isolation, with explicit hard pass/fail gates.
"""
from __future__ import annotations

from pathlib import Path
import math
import random
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "online", ROOT / "full-test-clean/driver"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from v4_data import make_plan
from v4_model import V4, IGNORE

DEFAULT_CACHE_THRESHOLDS = {
    "max_recompute_logit_delta": 1.0,
    "max_native_logit_delta": 1.0,
    "max_fast_logit_delta": 4.5,
    "max_fast_mean_logit_delta": 0.25,
    "max_ge_vs_eager_logit_delta": 1.0,
    "tie_margin": 0.5,
    "max_masked_top1_rate": 0.05,
    "max_confident_masked_disagreements": 0,
    "max_confident_wait_disagreements": 0,
    "max_eos_disagreements": 0,
    "require_free_run_final_text_match": True,
    "max_free_run_block_mismatch_rate": 0.20,
}


def _chunk_mask(model, vocab_len: int, device: torch.device) -> torch.Tensor:
    tokenizer = model.tokenizer
    vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    eos_id = int(model.eos_id)
    wait_id = int(model.wait_id)
    special = set(tokenizer.all_special_ids) | {eos_id, getattr(tokenizer, "pad_token_id", None)}
    forbidden = sorted(i for i in special if i is not None and 0 <= i < vocab_size)
    mask = torch.arange(vocab_len, device=device) >= vocab_size
    if forbidden:
        mask[forbidden] = True
    mask[wait_id] = False
    return mask


def _top1_margin(scores: torch.Tensor) -> tuple[int, float]:
    vals, idx = torch.topk(scores.float(), k=2)
    return int(idx[0].item()), float((vals[0] - vals[1]).item())


@torch.inference_mode()
def compare_logits(model, x, *, fast_engine=None, fast_eager_engine=None, tie_margin: float = 0.5):
    """Compare full causal forward against recompute, native KV cache, and FastQwenStream.

    Steps through the exact online write sequence (prompt, [audio, chunk_end],
    single-token ``append_token`` for ordinary text when supported, standalone
    ``wait`` input vector, and ``audio_end``) so compiled GE ``_run_step`` paths
    are exercised directly. When both ``fast_engine`` (compiled GE) and
    ``fast_eager_engine`` are provided, also computes direct GE-vs-eager parity.
    """
    from v4_session import CachedDecoder

    full = model.llm(inputs_embeds=x.inputs_embeds[None], use_cache=False).logits[0]
    positions = (x.labels != IGNORE).nonzero().flatten().tolist()
    mask = _chunk_mask(model, full.size(-1), full.device)
    wait_id = int(model.wait_id)
    eos_id = int(model.eos_id)
    header_len = sum(1 for k in x.kinds if k == "header")
    labels_list = x.labels.tolist()

    results = {}
    saved_logits: dict[str, list[torch.Tensor]] = {}
    names = ["recompute", "native"]
    if fast_eager_engine is not None:
        names.append("fast_eager")
    if fast_engine is not None:
        names.append("fast")

    for name in names:
        if name == "fast":
            decoder = fast_engine.open_stream(wait_id, max_cache=fast_engine.max_cache_len)
            backend = "fused-ge" if fast_engine.compiled_step_fn else "fused-eager"
        elif name == "fast_eager":
            decoder = fast_eager_engine.open_stream(wait_id, max_cache=fast_eager_engine.max_cache_len)
            backend = "fused-eager"
        else:
            decoder = CachedDecoder(model, use_cache=name == "native")
            backend = name

        cursor = 0
        append_token_steps = 0
        deltas, mean_deltas = [], []
        raw_flips, masked_flips = [], []
        confident_masked_flips = []
        wait_flips = confident_wait_flips = eos_flips = 0
        details = []
        pos_outputs: list[torch.Tensor] = []
        try:
            if header_len > 0:
                decoder.append(x.inputs_embeds[:header_len])
                cursor = header_len
            for p in positions:
                while cursor < p and x.kinds[cursor] == "wait":
                    decoder.append(x.inputs_embeds[cursor:cursor + 1])
                    cursor += 1
                prev_kind = x.kinds[p - 1]
                if cursor == p - 1 and prev_kind == "text" and hasattr(decoder, "append_token"):
                    y = decoder.append_token(int(labels_list[p - 1])).float()
                    append_token_steps += 1
                else:
                    y = decoder.append(x.inputs_embeds[cursor:p]).float()
                if decoder.length != p:
                    raise RuntimeError(f"{name}: cache offset mismatch {decoder.length} != {p}")
                cursor = p
                if name in ("fast", "fast_eager"):
                    pos_outputs.append(y.detach().cpu())

                expected = full[p - 1].float()
                diff = (expected - y).abs()
                pos_max = float(diff.max().item())
                if not math.isfinite(pos_max):
                    raise ValueError(f"{name}: non-finite logits at position {p}")
                deltas.append(pos_max)
                mean_deltas.append(float(diff.mean().item()))

                exp_raw = int(expected.argmax().item())
                act_raw = int(y.argmax().item())
                if exp_raw != act_raw:
                    raw_flips.append(p)

                if prev_kind == "audio_end":
                    exp_masked, exp_margin = _top1_margin(expected)
                    act_masked, act_margin = _top1_margin(y)
                    if (exp_raw == eos_id) != (act_raw == eos_id):
                        eos_flips += 1
                else:
                    exp_allowed = expected.masked_fill(mask, -torch.inf)
                    act_allowed = y.masked_fill(mask, -torch.inf)
                    exp_masked, exp_margin = _top1_margin(exp_allowed)
                    act_masked, act_margin = _top1_margin(act_allowed)
                    if (exp_masked == wait_id) != (act_masked == wait_id):
                        wait_flips += 1
                        if exp_margin > tie_margin:
                            confident_wait_flips += 1

                if exp_masked != act_masked:
                    masked_flips.append(p)
                    if exp_margin > tie_margin:
                        confident_masked_flips.append(p)

                if (exp_raw != act_raw or exp_masked != act_masked) and len(details) < 16:
                    details.append({
                        "pos": p,
                        "prev_kind": prev_kind,
                        "label": int(labels_list[p]),
                        "expected_raw": exp_raw,
                        "actual_raw": act_raw,
                        "expected_masked": exp_masked,
                        "actual_masked": act_masked,
                        "expected_margin": round(exp_margin, 6),
                        "actual_margin": round(act_margin, 6),
                        "near_tie": bool(exp_margin <= tie_margin),
                        "max_abs_delta": round(pos_max, 6),
                    })
        finally:
            decoder.close()

        if pos_outputs:
            saved_logits[name] = pos_outputs

        compared = len(deltas)
        results[name] = {
            "backend": backend,
            "compared": compared,
            "append_token_steps": append_token_steps,
            "max_abs_delta": max(deltas) if deltas else 0.0,
            "mean_abs_delta": sum(mean_deltas) / compared if compared else 0.0,
            "top1_disagreements": len(raw_flips),
            "first_disagreement": next(iter(raw_flips), None),
            "masked_top1_disagreements": len(masked_flips),
            "masked_top1_disagreement_rate": len(masked_flips) / compared if compared else 0.0,
            "first_masked_disagreement": next(iter(masked_flips), None),
            "confident_masked_disagreements": len(confident_masked_flips),
            "wait_decision_disagreements": wait_flips,
            "confident_wait_disagreements": confident_wait_flips,
            "eos_decision_disagreements": eos_flips,
            "disagreement_details": details,
        }

    if "fast" in saved_logits and "fast_eager" in saved_logits:
        ge_deltas = [
            float((a - b).abs().max().item())
            for a, b in zip(saved_logits["fast"], saved_logits["fast_eager"], strict=True)
        ]
        results["fast"]["ge_vs_eager_max_abs_delta"] = max(ge_deltas) if ge_deltas else 0.0
    return results


@torch.inference_mode()
def compare_free_run(model, blocks, num_samples: int, *, fast_engine=None, max_tokens: int = 32):
    """Compare autoregressive model-history chunk decoding across native, recompute, and fast."""
    from v4_session import Session

    traces = {}
    specs = [("native", True, None), ("recompute", False, None)]
    if fast_engine is not None:
        specs.append(("fast", True, fast_engine))

    for name, use_cache, engine in specs:
        sess = Session(
            model, blocks[0].id if blocks else "empty", f"check-{name}",
            use_cache=use_cache, max_tokens=max_tokens,
            max_cache=engine.max_cache_len if engine is not None else 8192,
            fast_engine=engine,
        )
        evts = [sess.commit(b) for b in blocks]
        evts.append(sess.finish(num_samples))
        traces[name] = evts

    ref = traces["native"]
    ref_deltas, ref_final = ref[:-1], ref[-1]
    n_chunks = len(blocks)
    paths = {}
    for name, evts in traces.items():
        deltas, final = evts[:-1], evts[-1]
        diff_chunks = []
        for i, (a, b) in enumerate(zip(ref_deltas, deltas, strict=True), 1):
            if a["text_ids"] != b["text_ids"] or a["stop"] != b["stop"]:
                diff_chunks.append({
                    "chunk": i,
                    "native_ids": a["text_ids"],
                    "actual_ids": b["text_ids"],
                    "native_text": a["delta_text"],
                    "actual_text": b["delta_text"],
                    "native_stop": a["stop"],
                    "actual_stop": b["stop"],
                })
        paths[name] = {
            "backend": final["actual_backend"],
            "status": final["status"],
            "stop": final["stop"],
            "raw_eos_hit": final.get("raw_eos_hit"),
            "text": final["text"],
            "final_text_match": final["text"] == ref_final["text"],
            "final_ids_match": final["text_ids"] == ref_final["text_ids"],
            "block_text_id_mismatches": len(diff_chunks),
            "block_mismatch_rate": len(diff_chunks) / n_chunks if n_chunks else 0.0,
            "first_mismatch_chunk": diff_chunks[0]["chunk"] if diff_chunks else None,
            "diff_chunks": diff_chunks,
        }
    return {
        "chunks": n_chunks,
        "native_text": ref_final["text"],
        "native_status": ref_final["status"],
        "paths": paths,
    }


def evaluate_cache_gates(cache_report: dict, free_run_report: dict | None = None,
                         thresholds: dict | None = None) -> dict:
    """Enforce pre-registered tolerances; never silently accept out-of-tolerance drift."""
    limits = dict(DEFAULT_CACHE_THRESHOLDS, **(thresholds or {}))
    failures = []
    if not cache_report:
        failures.append("no cache paths compared")
    for key, value in limits.items():
        if value is None and key == "max_free_run_block_mismatches":
            continue
        if not math.isfinite(value) or value < 0 or (key.endswith("_rate") and value > 1):
            failures.append(f"invalid threshold {key}={value}")
    logit_caps = {
        "recompute": limits["max_recompute_logit_delta"],
        "native": limits["max_native_logit_delta"],
        "fast_eager": limits["max_fast_logit_delta"],
        "fast": limits["max_fast_logit_delta"],
    }
    for name, stats in cache_report.items():
        if stats.get("compared", 0) <= 0:
            failures.append(f"{name}: no positions compared")
        for key, value in stats.items():
            if isinstance(value, float) and not math.isfinite(value):
                failures.append(f"{name}: non-finite {key}")
        cap = logit_caps.get(name)
        if cap is not None and stats["max_abs_delta"] > cap:
            failures.append(f"{name}: max_abs_delta {stats['max_abs_delta']:.4f} > {cap}")
        if name in ("fast", "fast_eager") and stats.get("mean_abs_delta", 0.0) > limits["max_fast_mean_logit_delta"]:
            failures.append(
                f"{name}: mean_abs_delta {stats['mean_abs_delta']:.4f} > {limits['max_fast_mean_logit_delta']}"
            )
        if ("ge_vs_eager_max_abs_delta" in stats
                and stats["ge_vs_eager_max_abs_delta"] > limits["max_ge_vs_eager_logit_delta"]):
            failures.append(
                f"{name}: ge_vs_eager_max_abs_delta {stats['ge_vs_eager_max_abs_delta']:.4f} "
                f"> {limits['max_ge_vs_eager_logit_delta']}"
            )
        if stats["masked_top1_disagreement_rate"] > limits["max_masked_top1_rate"]:
            failures.append(
                f"{name}: masked_top1_disagreement_rate {stats['masked_top1_disagreement_rate']:.4f} "
                f"> {limits['max_masked_top1_rate']}"
            )
        conf_m = stats.get("confident_masked_disagreements", 0)
        if conf_m > limits["max_confident_masked_disagreements"]:
            failures.append(
                f"{name}: confident_masked_disagreements {conf_m} > {limits['max_confident_masked_disagreements']}"
            )
        conf_w = stats.get("confident_wait_disagreements", stats.get("wait_decision_disagreements", 0))
        if conf_w > limits["max_confident_wait_disagreements"]:
            failures.append(
                f"{name}: confident_wait_disagreements {conf_w} > {limits['max_confident_wait_disagreements']}"
            )
        if stats["eos_decision_disagreements"] > limits["max_eos_disagreements"]:
            failures.append(
                f"{name}: eos_decision_disagreements {stats['eos_decision_disagreements']} "
                f"> {limits['max_eos_disagreements']}"
            )
    if free_run_report is not None:
        req_text = bool(limits.get("require_free_run_final_text_match", True))
        max_rate = limits.get("max_free_run_block_mismatch_rate", 0.20)
        max_abs = limits.get("max_free_run_block_mismatches")
        if not free_run_report["paths"]:
            failures.append("no free-run paths compared")
        for name, info in free_run_report["paths"].items():
            metrics = ("block_mismatch_rate", "block_text_id_mismatches")
            invalid = [k for k in metrics if not math.isfinite(info.get(k, math.nan))]
            if invalid:
                failures.append(f"free_run[{name}]: missing or non-finite {invalid}")
                continue
            if info.get("status", "ok") != "ok":
                failures.append(f"free_run[{name}]: status={info.get('status')}")
            if req_text and not info.get("final_text_match", False):
                failures.append(f"free_run[{name}]: final_text_match=False")
            if max_abs is not None and info["block_text_id_mismatches"] > max_abs:
                failures.append(
                    f"free_run[{name}]: block_text_id_mismatches {info['block_text_id_mismatches']} > {max_abs} "
                    f"(first_chunk={info.get('first_mismatch_chunk')})"
                )
            elif info.get("block_mismatch_rate", 0.0) > max_rate:
                failures.append(
                    f"free_run[{name}]: block_mismatch_rate {info['block_mismatch_rate']:.4f} > {max_rate} "
                    f"(first_chunk={info.get('first_mismatch_chunk')})"
                )
    return {"passed": not failures, "thresholds": limits, "failures": failures}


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
def check_real(row, raw, frontend, encoder, fast_engine=None, *,
               fast_eager_engine=None, thresholds: dict | None = None,
               run_free_run: bool = True, max_tokens: int = 32, mfa_delay_ms: int = 0):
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
    plan = make_plan(row, raw.tokenizer, [b.frame_count for b in gold], len(wave),
                     mfa_delay_ms=mfa_delay_ms)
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
            prob_delta.append(float((a.probs - b.probs).abs().max()))
            proj_delta.append(float((raw.project(a.compressed_probs) - raw.project(b.compressed_probs)).abs().max()))
        if not all(map(math.isfinite, prob_delta + proj_delta)):
            raise ValueError(f"{uid} {tag}: non-finite acoustic or projected difference")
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
    tie_margin = (thresholds or {}).get("tie_margin", DEFAULT_CACHE_THRESHOLDS["tie_margin"])
    report["cache"] = compare_logits(
        raw, x, fast_engine=fast_engine, fast_eager_engine=fast_eager_engine, tie_margin=tie_margin
    )
    report["free_run"] = (
        compare_free_run(raw, gold, len(wave), fast_engine=fast_engine, max_tokens=max_tokens)
        if run_free_run else None
    )
    report["gate"] = evaluate_cache_gates(report["cache"], report["free_run"], thresholds)
    return report
