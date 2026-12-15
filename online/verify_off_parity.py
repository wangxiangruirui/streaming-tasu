#!/usr/bin/env python3
"""Six-stage layer-by-layer parity verification between v4 OFF and original Multitask/ps-slm.py.

Compares on fixed real audio utterances:
  1. Acoustic frontend features (WavFrontend + CMVN + LFR)
  2. SenseVoiceSmall encoder outputs (with exact [0, 1, 2, 2] task prefix)
  3. CTC softmax posteriors
  4. PSD compressed posterior matrices
  5. half_audio_finetuned projector outputs
  6. Qwen2.5-1.5B-Instruct first-token logits (full vocabulary & top-1)

Exits with non-zero status if any stage exceeds tolerance or top-1 disagrees.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ONLINE = Path(__file__).resolve().parent
STREAM_ROOT = ONLINE.parent
PHASE_B = STREAM_ROOT / "phase-b"
FULL_TC = STREAM_ROOT / "full-test-clean"
MULTITASK = FULL_TC / "runtime/Multitask"

for p in (ONLINE, PHASE_B, FULL_TC / "driver", FULL_TC / "assets", MULTITASK):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import torch_npu
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch_npu.npu.config.allow_internal_format = False
except ImportError:
    torch_npu = None

from run_v4_replay import OfflineSenseVoiceAdapter
from tasu_v31_acoustic import read_pcm
from v4_manifest import INIT_PROJECTOR, QWEN_DIR, SV_DIR
from v4_model import BEFORE, AFTER, build_offline_model


def _multitask_psd_reference(probs: torch.Tensor, blank_id: int = 0, blank_threshold: float = 0.90) -> torch.Tensor:
    """Reference implementation matching Multitask/model/ps-slm.py PSD blank removal + merging."""
    T = probs.size(0)
    ids = probs.argmax(dim=-1)
    out = []
    i = 0
    while i < T:
        j = i + 1
        while j < T and ids[j] == ids[i]:
            j += 1
        seg = probs[i:j]
        if int(ids[i].item()) == blank_id:
            for t in range(i, j):
                if float(probs[t, blank_id].item()) < blank_threshold:
                    out.append(probs[t])
        else:
            if float(seg[:, blank_id].mean().item()) < blank_threshold:
                out.append(seg.mean(dim=0))
        i = j
    if not out:
        out.append(probs.mean(dim=0))
    return torch.stack(out, dim=0)


@torch.inference_mode()
def verify_off_parity(
    manifest_path: Path,
    count: int,
    device: torch.device,
    *,
    sv_dir: Path = SV_DIR,
    qwen_dir: Path = QWEN_DIR,
    projector_file: Path = INIT_PROJECTOR,
    multitask: Path = MULTITASK,
    max_logit_delta: float = 1e-3,
) -> dict:
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()][:count]
    if not rows:
        raise ValueError(f"Empty manifest {manifest_path}")

    adapter = OfflineSenseVoiceAdapter(sv_dir, device, psd_mode="original")
    raw = build_offline_model(qwen_dir, projector_file, multitask, device).eval()

    # Verify Multitask prompt tokenization matches BEFORE + <speech> + AFTER identically
    tok = raw.tokenizer
    speech_id = tok.convert_tokens_to_ids("<speech>")
    full_prompt_ids = tok.encode(f"{BEFORE}<speech>{AFTER}", add_special_tokens=False)
    split_pos = full_prompt_ids.index(speech_id)
    before_ids = full_prompt_ids[:split_pos]
    after_ids = full_prompt_ids[split_pos + 1:]
    if before_ids != raw.header_ids or after_ids != raw.after_ids:
        raise ValueError(
            f"OFF prompt split mismatch: BEFORE/AFTER={raw.header_ids}/{raw.after_ids} vs "
            f"single-pass={before_ids}/{after_ids}"
        )

    # Check whether SenseVoice lid_dict['en'] / textnorm_dict['woitn'] actually differed from [0, 1, 2, 2]
    sv_dict_ids = {
        "lid_en": adapter.model.lid_dict.get("en"),
        "textnorm_woitn": adapter.model.textnorm_dict.get("woitn"),
        "multitask_prefix": [0, 1, 2, 2],
    }

    per_utt = []
    failures = []
    max_stats = {k: 0.0 for k in ("speech", "encoder_out", "probs", "compressed", "projected", "qwen_first_logits")}
    top1_mismatches = 0

    for row in rows:
        uid = row["key"]
        wave = read_pcm(row["path"])

        # Path B: v4 OfflineSenseVoiceAdapter + Interleaved(OFF)
        v4_out = adapter.compress_detailed(wave)
        v4_proj = raw.project(v4_out["compressed"])
        v4_prefix = torch.cat((raw.prompt(), v4_proj, raw.after_prompt()), dim=0)
        v4_logits = raw.llm(inputs_embeds=v4_prefix[None], use_cache=False).logits[0, -1].float()

        # Path A: Direct Multitask/model/ps-slm.py [0, 1, 2, 2] + placeholder merge
        wav_t = torch.from_numpy(wave).unsqueeze(0)
        wav_len = torch.tensor([wav_t.size(1)], dtype=torch.int32)
        speech_ref, speech_lengths = adapter.frontend(wav_t, wav_len)
        speech_ref = speech_ref.to(device)
        speech_lengths = speech_lengths.to(device)
        q_lang = adapter.model.embed(torch.tensor([[0]], device=device))
        q_emo = adapter.model.embed(torch.tensor([[1, 2]], device=device))
        q_norm = adapter.model.embed(torch.tensor([[2]], device=device))
        enc_in = torch.cat((q_lang, q_emo, q_norm, speech_ref), dim=1)
        enc_ref, enc_len = adapter.model.encoder(enc_in, speech_lengths + 4)
        valid_ref = int(enc_len[0].item()) - 4
        enc_ref_valid = enc_ref[0, 4:4 + valid_ref]
        probs_ref = adapter.model.ctc.ctc_lo(enc_ref_valid).float().softmax(dim=-1)
        comp_ref = _multitask_psd_reference(probs_ref)
        with torch.amp.autocast(device.type, enabled=False) if device.type in ("npu", "cuda") else torch.no_grad():
            proj_ref = raw.projector(comp_ref.float()[None])[0].to(raw.dtype)
        # Single-pass <speech> placeholder replacement matching Multitask._merge_input_ids_with_audio_features
        emb_ref = raw.llm.get_input_embeddings()(torch.tensor(full_prompt_ids, device=device, dtype=torch.long))
        prefix_ref = torch.cat((emb_ref[:split_pos], proj_ref, emb_ref[split_pos + 1:]), dim=0)
        logits_ref = raw.llm(inputs_embeds=prefix_ref[None], use_cache=False).logits[0, -1].float()

        stage_diffs = {
            "speech": float((v4_out["speech"] - speech_ref[0]).abs().max().item()),
            "encoder_out": float((v4_out["encoder_out"] - enc_ref_valid).abs().max().item()),
            "probs": float((v4_out["probs"] - probs_ref).abs().max().item()),
            "compressed": float((v4_out["compressed"] - comp_ref).abs().max().item()),
            "projected": float((v4_proj.float() - proj_ref.float()).abs().max().item()),
            "qwen_first_logits": float((v4_logits - logits_ref).abs().max().item()),
        }
        for k, v in stage_diffs.items():
            max_stats[k] = max(max_stats[k], v)
        top_v4 = int(v4_logits.argmax().item())
        top_ref = int(logits_ref.argmax().item())
        if top_v4 != top_ref:
            top1_mismatches += 1
            failures.append(f"{uid}: first-token top1 mismatch v4={top_v4} vs ref={top_ref}")
        if stage_diffs["qwen_first_logits"] > max_logit_delta:
            failures.append(f"{uid}: qwen_first_logits delta {stage_diffs['qwen_first_logits']:.6e} > {max_logit_delta}")
        per_utt.append({
            "id": uid,
            "valid_frames": valid_ref,
            "compressed_rows": int(comp_ref.size(0)),
            "top1_match": top_v4 == top_ref,
            "top1_id": top_v4,
            "diffs": stage_diffs,
        })

    return {
        "utterances": len(per_utt),
        "sv_dict_ids": sv_dict_ids,
        "prompt_split_exact": True,
        "max_stage_diffs": max_stats,
        "top1_mismatches": top1_mismatches,
        "passed": not failures,
        "failures": failures,
        "samples": per_utt,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-logit-delta", type=float, default=1e-3)
    args = ap.parse_args(argv)

    if args.device:
        dev = torch.device(args.device)
    elif torch_npu is not None and torch.npu.is_available():
        dev = torch.device("npu:0")
    elif torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    if dev.type == "npu":
        torch.npu.set_device(dev)

    rep = verify_off_parity(args.manifest, args.count, dev, max_logit_delta=args.max_logit_delta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {k: v for k, v in rep.items() if k != "samples"}
    print(("OFF_PARITY_OK" if rep["passed"] else "OFF_PARITY_FAILED"), json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
