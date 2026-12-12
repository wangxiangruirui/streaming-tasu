#!/usr/bin/env python3
"""
Phase B: 4-NPU PyTorch DDP (HCCL) streaming TASU adaptation with:
  1. Real 660ms R=1 streaming SenseVoice e32 posteriors on-the-fly
  2. Compressed <blank> preservation (pauses >=180ms + trailing blank + pure-blank silence)
  3. 3-regime supervision:
       ~75% full streaming utterances
       ~18% mid-sentence truncated prefix + trailing <blank> -> immediate <EOS>
       ~7%  pure-blank / silence-waiting segments -> empty string + immediate <EOS>
  4. Joint Projector (initialized from half_audio_finetuned) + Qwen2.5-1.5B LoRA (r=16)
  5. Built-in validation every eval_interval steps: dev-other loss/acc + pure-blank silence rate
     + truncated-prefix stop rate + probe5 live decode!
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_npu

torch_npu.npu.set_compile_mode(jit_compile=False)
torch_npu.npu.config.allow_internal_format = False

from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

STREAM_ROOT = Path(__file__).resolve().parents[1]
FULL_TC = STREAM_ROOT / "full-test-clean"
ASSETS = FULL_TC / "assets"
MULTITASK = FULL_TC / "runtime/Multitask"
PHASE_A = STREAM_ROOT / "phase-a"
PHASE_B = STREAM_ROOT / "phase-b"
SV_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/SenseVoiceSmall")
LLM_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/Qwen2.5-1.5B-Instruct")
INIT_PROJ = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/ckpt/half_audio_finetuned/pytorch_model.bin")

os.environ.setdefault("TASU_STREAM_WORK", str(FULL_TC))
sys.path.insert(0, str(ASSETS))
sys.path.insert(0, str(FULL_TC / "driver"))
sys.path.insert(0, str(MULTITASK))
sys.path.insert(0, str(PHASE_B))

from tasu_v31_acoustic import CHUNK, StreamingFeatureExtractor, features_for_stream, load_acoustic, read_pcm
from blank_psd import (
    DANGLING_WORDS,
    clean_asr_target,
    extract_ctc_word_spans,
    psd_with_compressed_blank,
)
from wait_control import (
    attach_wait_control,
    finish_wait_step,
    generation_terminators,
    observed_terminator,
    save_wait_control,
    snapshot_wait_step,
)

ASR_PROMPT_TEXT = "请识别语音并转写为英文,只生成转写结果:"
PROMPT_TEMPLATE = "<|im_start|>user\n{}<speech><|im_end|>\n<|im_start|>assistant\n"
WAIT_COMPLETE_PAUSE_PROBABILITY = 0.50
WAIT_COMPLETE_PAUSE_FRAMES = (3, 8)
WAIT_COMPLETE_PAUSE_SEED_OFFSET = 0x57414954


def training_regime_counts(wait_mode):
    counts = {"full": 0, "trunc": 0, "blank": 0}
    if wait_mode:
        counts["full_pause_augmented"] = 0
    return counts


class StreamingAudioDataset(Dataset):
    """Loads waveforms and computes exact 660ms streaming fbank features in CPU DataLoader workers."""

    def __init__(self, manifest_path: Path, max_frames: int = 500):
        self.rows = [
            json.loads(l)
            for l in manifest_path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        self.max_frames = max_frames
        self.mvn_path = str(SV_DIR / "am.mvn")
        self._frontend = None

    def _get_frontend(self):
        if self._frontend is None:
            self._frontend = StreamingFeatureExtractor(self.mvn_path, dither=0.0)
        return self._frontend

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        frontend = self._get_frontend()
        wave = read_pcm(r["path"])
        feats, valid = features_for_stream(frontend, wave, add_tail=False)
        if valid > self.max_frames:
            feats = feats[: self.max_frames]
            valid = self.max_frames
        target = clean_asr_target(r["target"])
        return {"key": r["key"], "feats": feats, "valid": valid, "target": target}


def collate_audio(batch):
    feats = [x["feats"] for x in batch]
    valids = torch.tensor([x["valid"] for x in batch], dtype=torch.long)
    lengths = torch.tensor([len(f) for f in feats], dtype=torch.long)
    block_lengths = pad_sequence(
        [torch.tensor([min(CHUNK, len(f) - s) for s in range(0, len(f), CHUNK)]) for f in feats],
        batch_first=True,
    )
    feats_pad = pad_sequence(feats, batch_first=True)
    return {
        "keys": [x["key"] for x in batch],
        "feats": feats_pad,
        "lengths": lengths,
        "valids": valids,
        "block_lengths": block_lengths,
        "targets": [x["target"] for x in batch],
    }


class StreamingBlankTASU(nn.Module):
    """Trainable wrapper holding fp32 Projector + bf16 Qwen2.5-LoRA for clean DDP training."""

    def __init__(self, projector: nn.Module, llm: nn.Module, prompt_ids: torch.Tensor, speech_token_id: int, eos_token_id: int, wait_control=None):
        super().__init__()
        self.projector = projector
        self.llm = llm
        self.register_buffer("prompt_ids", prompt_ids, persistent=False)
        self.speech_token_id = speech_token_id
        self.eos_token_id = eos_token_id
        self.wait_control = wait_control
        self.wait_token_id = None if wait_control is None else wait_control["wait_token_id"]
        self.speech_pos = int((prompt_ids == speech_token_id).nonzero(as_tuple=False).item())

    def project_fp32(self, psd_outs: torch.Tensor) -> torch.Tensor:
        # Keep LayerNorm(25055) + MLP in float32 for precision on sparse probability vectors
        with torch.amp.autocast("npu", enabled=False):
            return self.projector(psd_outs.float())

    def forward(self, psd_outs: torch.Tensor, psd_lens: torch.Tensor, target_id_lists: list[list[int]]):
        proj = self.project_fp32(psd_outs)  # [B, La_max, H] float32
        embed_layer = self.llm.get_input_embeddings()
        pre_emb = embed_layer(self.prompt_ids[: self.speech_pos])       # [P1, H]
        post_emb = embed_layer(self.prompt_ids[self.speech_pos + 1 :])  # [P2, H]
        dtype = pre_emb.dtype
        device = pre_emb.device
        H = pre_emb.size(-1)
        B = proj.size(0)

        seqs = []
        lbls = []
        for b in range(B):
            La = int(psd_lens[b].item())
            t_ids = target_id_lists[b]  # includes the supervised terminal marker
            t_tensor = torch.tensor(t_ids, dtype=torch.long, device=device)
            input_tokens = t_tensor
            if self.wait_token_id is not None:
                # A terminal WAIT has no following label. Keep its independent
                # learned row output-only and embed the final position as EOS.
                input_tokens = t_tensor.masked_fill(t_tensor == self.wait_token_id, self.eos_token_id)
            t_emb = embed_layer(input_tokens)
            seq = torch.cat([pre_emb, proj[b, :La].to(dtype), post_emb, t_emb], dim=0)
            prefix_len = pre_emb.size(0) + La + post_emb.size(0)
            lbl = torch.cat(
                [
                    torch.full((prefix_len,), -100, dtype=torch.long, device=device),
                    t_tensor,
                ],
                dim=0,
            )
            seqs.append(seq)
            lbls.append(lbl)

        max_len = max(s.size(0) for s in seqs)
        inputs_embeds = torch.zeros(B, max_len, H, dtype=dtype, device=device)
        attention_mask = torch.zeros(B, max_len, dtype=torch.long, device=device)
        labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)
        for b, (seq, lbl) in enumerate(zip(seqs, lbls)):
            L = seq.size(0)
            inputs_embeds[b, :L] = seq
            attention_mask[b, :L] = 1
            labels[b, :L] = lbl

        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        with torch.no_grad():
            preds = out.logits[:, :-1].argmax(dim=-1)
            gold = labels[:, 1:]
            mask = gold != -100
            correct = ((preds == gold) & mask).sum().item()
            total = mask.sum().item()
        return out.loss, correct, total

    @torch.inference_mode()
    def generate_from_psd(self, psd_outs: torch.Tensor, psd_lens: torch.Tensor, max_new_tokens: int = 160, num_beams: int = 1):
        proj = self.project_fp32(psd_outs)
        embed_layer = self.llm.get_input_embeddings()
        pre_emb = embed_layer(self.prompt_ids[: self.speech_pos])
        post_emb = embed_layer(self.prompt_ids[self.speech_pos + 1 :])
        dtype = pre_emb.dtype
        device = pre_emb.device
        H = pre_emb.size(-1)
        B = proj.size(0)

        seqs = [torch.cat([pre_emb, proj[b, : int(psd_lens[b].item())].to(dtype), post_emb], dim=0) for b in range(B)]
        max_len = max(s.size(0) for s in seqs)
        inputs_embeds = torch.zeros(B, max_len, H, dtype=dtype, device=device)
        attn_mask = torch.zeros(B, max_len, dtype=torch.long, device=device)
        for b, seq in enumerate(seqs):
            L = seq.size(0)
            inputs_embeds[b, max_len - L :] = seq
            attn_mask[b, max_len - L :] = 1

        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            use_cache=True,
            min_length=0,
            eos_token_id=generation_terminators(self.eos_token_id, self.wait_token_id),
            pad_token_id=self.eos_token_id,
        )


def build_augmented_batch(
    probs: torch.Tensor,
    valids: torch.Tensor,
    targets: list[str],
    tokens: list[str],
    sv_sp,
    tokenizer,
    rng: random.Random,
    pure_blank_prob: float = 0.07,
    trunc_prob: float = 0.18,
    min_blank_run: int = 3,
    wait_token_id: int | None = None,
    complete_pause_rng: random.Random | None = None,
):
    """Apply 3-regime streaming blank/truncation supervision on-the-fly and run compressed-blank PSD."""
    B, T, V = probs.shape
    device = probs.device
    eos_id = tokenizer.eos_token_id
    pause_target_id = eos_id if wait_token_id is None else wait_token_id
    wait_mode = wait_token_id is not None
    if wait_mode and (complete_pause_rng is None or complete_pause_rng is rng):
        raise ValueError("WAIT complete-pause augmentation requires its own random generator")

    mod_probs_list = []
    mod_lens = []
    target_id_lists = []
    regime_counts = training_regime_counts(wait_mode)

    ids_cpu = probs.argmax(dim=-1).cpu().tolist()
    blank_p_cpu = probs[:, :, 0].cpu().tolist()

    for b in range(B):
        L = int(valids[b].item())
        gt = targets[b]
        u = rng.random()

        # Find real high-confidence blank frames in this utterance
        blank_idxs = [t for t in range(L) if blank_p_cpu[b][t] >= 0.95]

        def get_blank_tail(n_frames: int) -> torch.Tensor:
            if len(blank_idxs) >= n_frames:
                sel = blank_idxs[-n_frames:]
                return probs[b, sel]
            elif blank_idxs:
                rep = [blank_idxs[-1]] * n_frames
                return probs[b, rep]
            else:
                bv = probs.new_full((n_frames, V), 1e-6 / max(1, V - 1))
                bv[:, 0] = 1.0 - 1e-6
                return bv

        done = False
        # Regime 1: Pure-blank / silence-waiting -> emit only the pause marker.
        if u < pure_blank_prob:
            n_b = rng.randint(4, 12)
            seg = get_blank_tail(n_b)
            mod_probs_list.append(seg)
            mod_lens.append(seg.size(0))
            target_id_lists.append([pause_target_id])
            regime_counts["blank"] += 1
            done = True

        # Regime 2: Mid-sentence truncated prefix + trailing <blank> -> stop dead at cut!
        elif u < pure_blank_prob + trunc_prob:
            gt_words = gt.split()
            if len(gt_words) >= 6:
                spans = extract_ctc_word_spans(ids_cpu[b][:L], tokens, sv_sp)
                ctc_words = [w for w, _ in spans]
                max_k = min(len(gt_words), len(ctc_words)) - 2
                valid_cuts = []
                weights = []
                match_so_far = 0
                for k in range(1, max_k + 1):
                    if ctc_words[k - 1] == gt_words[k - 1]:
                        match_so_far += 1
                    if k >= 2 and ctc_words[k - 1] == gt_words[k - 1] and (match_so_far / k) >= 0.85:
                        valid_cuts.append((k, spans[k - 1][1]))
                        weights.append(3.0 if gt_words[k - 1] in DANGLING_WORDS else 1.0)
                if valid_cuts:
                    k_sel, end_f = rng.choices(valid_cuts, weights=weights, k=1)[0]
                    cut_len = min(L, end_f + 1)
                    tail_b = get_blank_tail(rng.randint(2, 5))
                    seg = torch.cat([probs[b, :cut_len], tail_b], dim=0)
                    prefix_txt = " ".join(gt_words[:k_sel])
                    t_ids = tokenizer.encode(prefix_txt, add_special_tokens=False) + [pause_target_id]
                    mod_probs_list.append(seg)
                    mod_lens.append(seg.size(0))
                    target_id_lists.append(t_ids)
                    regime_counts["trunc"] += 1
                    done = True

        # Regime 3: Full streaming utterance
        if not done:
            seg = probs[b, :L]
            # Preserve the original RNG calls even when WAIT uses the
            # independent complete-utterance trailing-pause policy.
            legacy_tail = L > 0 and blank_p_cpu[b][L - 1] < 0.90 and rng.random() < 0.30
            if wait_mode and L > 0 and complete_pause_rng.random() < WAIT_COMPLETE_PAUSE_PROBABILITY:
                n = complete_pause_rng.randint(*WAIT_COMPLETE_PAUSE_FRAMES)
                seg = torch.cat([seg, get_blank_tail(n)], dim=0)
                regime_counts["full_pause_augmented"] += 1
            elif not wait_mode and legacy_tail:
                seg = torch.cat([seg, get_blank_tail(2)], dim=0)
            t_ids = (tokenizer.encode(gt, add_special_tokens=False) if gt else []) + [eos_id]
            mod_probs_list.append(seg)
            mod_lens.append(seg.size(0))
            target_id_lists.append(t_ids)
            regime_counts["full"] += 1

    max_T = max(mod_lens)
    padded_probs = probs.new_zeros(B, max_T, V)
    for b, seg in enumerate(mod_probs_list):
        padded_probs[b, : seg.size(0)] = seg
    lens_t = torch.tensor(mod_lens, dtype=torch.long, device=device)

    psd_outs, psd_lens = psd_with_compressed_blank(
        padded_probs, lens_t, blank_id=0, blank_threshold=0.90, min_blank_run=min_blank_run, keep_trailing_blank=True
    )
    return psd_outs, psd_lens, target_id_lists, regime_counts


@torch.inference_mode()
def run_validation_and_probes(
    ddp_model,
    sv_model,
    val_loader,
    probe5_rows,
    dev_clean_rows,
    frontend,
    tokens,
    sv_sp,
    tokenizer,
    device,
    rank,
    world_size,
    min_blank_run: int = 3,
):
    raw_model = ddp_model.module
    raw_model.eval()
    eos_id = tokenizer.eos_token_id
    wait_id = raw_model.wait_token_id

    # 1. Distributed validation loss & acc on dev-other (full utterances, compressed blank)
    loss_sum = 0.0
    n_batches = 0
    tok_correct = 0
    tok_total = 0
    for batch in val_loader:
        feats = batch["feats"].to(device)
        sv_out = sv_model.forward_reference(
            feats, batch["lengths"], batch["block_lengths"], torch.full_like(batch["lengths"], CHUNK)
        )
        probs = sv_out.ctc_logits.float().softmax(dim=-1)
        valids = batch["valids"].to(device)
        psd_outs, psd_lens = psd_with_compressed_blank(
            probs, valids, blank_id=0, blank_threshold=0.90, min_blank_run=min_blank_run, keep_trailing_blank=True
        )
        t_lists = [(tokenizer.encode(t, add_special_tokens=False) if t else []) + [eos_id] for t in batch["targets"]]
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            loss, c, tot = raw_model(psd_outs, psd_lens, t_lists)
        loss_sum += float(loss.item())
        n_batches += 1
        tok_correct += c
        tok_total += tot

    stats_t = torch.tensor([loss_sum, float(n_batches), float(tok_correct), float(tok_total)], dtype=torch.float32, device=device)
    dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
    val_loss = float(stats_t[0].item() / max(1.0, stats_t[1].item()))
    val_acc = float(stats_t[2].item() / max(1.0, stats_t[3].item()))

    diag = {}
    if rank == 0:
        # 2. Batched pure-blank silence test (32 slices) & truncated-prefix test (24 slices)
        blank_segs = []
        trunc_segs = []
        trunc_ks = []
        paused_full_segs = []

        for r in dev_clean_rows[:50]:
            enough_full = wait_id is None or len(paused_full_segs) >= 24
            if len(blank_segs) >= 32 and len(trunc_segs) >= 24 and enough_full:
                break
            feats, valid = features_for_stream(frontend, read_pcm(r["path"]), add_tail=False)
            lengths = torch.tensor([len(feats)])
            bl = torch.tensor([[min(CHUNK, len(feats) - s) for s in range(0, len(feats), CHUNK)]])
            sv_out = sv_model.forward_reference(feats.unsqueeze(0).to(device), lengths, bl, torch.full_like(lengths, CHUNK))
            probs = sv_out.ctc_logits[0, :valid].float().softmax(dim=-1)
            bp = probs[:, 0].cpu().tolist()
            b_idxs = [t for t in range(valid) if bp[t] >= 0.95]
            if len(blank_segs) < 32 and len(b_idxs) >= 4:
                blank_segs.append(probs[b_idxs[:6]])
            if (
                wait_id is not None and len(paused_full_segs) < 24 and len(bp) >= min_blank_run
                and min(bp[-min_blank_run:]) >= 0.90 and min(bp) < 0.90
            ):
                # Annotated complete recordings with a natural trailing blank run.
                paused_full_segs.append(probs)
            if len(trunc_segs) < 24:
                gt_w = clean_asr_target(r["target"]).split()
                spans = extract_ctc_word_spans(probs.argmax(dim=-1).cpu().tolist(), tokens, sv_sp)
                ctc_w = [w for w, _ in spans]
                k = min(len(gt_w), len(ctc_w)) // 2
                if k >= 3 and len(gt_w) >= k + 3 and ctc_w[k - 1] == gt_w[k - 1]:
                    end_f = spans[k - 1][1]
                    b_tail = probs[b_idxs[-3:]] if len(b_idxs) >= 3 else probs.new_zeros(2, probs.size(-1))
                    if len(b_idxs) < 3:
                        b_tail[:, 0] = 1.0
                    trunc_segs.append(torch.cat([probs[: end_f + 1], b_tail], dim=0))
                    trunc_ks.append(k)

        def decode_batched(segs, max_toks, bs=8, terminals=None):
            outs = []
            for s0 in range(0, len(segs), bs):
                sub = segs[s0 : s0 + bs]
                lens_b = torch.tensor([x.size(0) for x in sub], dtype=torch.long, device=device)
                pad_b = pad_sequence(sub, batch_first=True)
                p_o, p_l = psd_with_compressed_blank(pad_b, lens_b, min_blank_run=min_blank_run)
                gen = raw_model.generate_from_psd(p_o, p_l, max_new_tokens=max_toks, num_beams=1)
                outs.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
                if terminals is not None:
                    terminals.extend(observed_terminator(seq, eos_id, wait_id) for seq in gen.tolist())
            return outs

        blank_terminals = [] if wait_id is not None else None
        trunc_terminals = [] if wait_id is not None else None
        blank_txts = decode_batched(blank_segs, max_toks=20, bs=8, terminals=blank_terminals)
        blank_total = len(blank_txts)
        blank_silent = sum(1 for t in blank_txts if t.strip() == "")

        trunc_txts = decode_batched(trunc_segs, max_toks=64, bs=8, terminals=trunc_terminals)
        trunc_total = len(trunc_txts)
        trunc_exact_stop = 0
        trunc_extra_words_sum = 0
        for txt, k in zip(trunc_txts, trunc_ks):
            extra = max(0, len(clean_asr_target(txt).split()) - k)
            trunc_extra_words_sum += extra
            if extra == 0:
                trunc_exact_stop += 1

        # 3. Probe5 live greedy decode in 1 batch!
        p5_segs = []
        for r in probe5_rows:
            feats, valid = features_for_stream(frontend, read_pcm(r["path"]), add_tail=False)
            lengths = torch.tensor([len(feats)])
            bl = torch.tensor([[min(CHUNK, len(feats) - s) for s in range(0, len(feats), CHUNK)]])
            sv_out = sv_model.forward_reference(feats.unsqueeze(0).to(device), lengths, bl, torch.full_like(lengths, CHUNK))
            p5_segs.append(sv_out.ctc_logits[0, :valid].float().softmax(dim=-1))
        p5_txts = decode_batched(p5_segs, max_toks=120, bs=5)
        probe_out = {r["key"]: t.replace("\n", " ").strip() for r, t in zip(probe5_rows, p5_txts)}

        diag = {
            "val_loss": val_loss,
            "val_acc": val_acc,
            "pure_blank_silence_rate": blank_silent / max(1, blank_total),
            "pure_blank_tested": blank_total,
            "trunc_exact_stop_rate": trunc_exact_stop / max(1, trunc_total),
            "trunc_avg_extra_words": trunc_extra_words_sum / max(1, trunc_total),
            "trunc_tested": trunc_total,
            "probe5_greedy": probe_out,
        }
        if wait_id is not None:
            full_terminals = []
            decode_batched(paused_full_segs, max_toks=160, bs=8, terminals=full_terminals)
            diag.update(
                pure_blank_wait_rate=blank_terminals.count(wait_id) / max(1, len(blank_terminals)),
                trunc_wait_rate=trunc_terminals.count(wait_id) / max(1, len(trunc_terminals)),
                full_pause_eos_rate=full_terminals.count(eos_id) / max(1, len(full_terminals)),
                full_pause_eos_tested=len(full_terminals),
            )

    dist.barrier()
    raw_model.train()
    return val_loss, val_acc, diag


def save_checkpoint(out_dir: Path, name: str, raw_model: StreamingBlankTASU, optimizer, scheduler, state: dict):
    ckpt_dir = out_dir / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(raw_model.projector.state_dict(), ckpt_dir / "projector.pt")
    if raw_model.wait_control is None:
        raw_model.llm.save_pretrained(str(ckpt_dir / "lora"))
    else:
        raw_model.llm.save_pretrained(str(ckpt_dir / "lora"), save_embedding_layers=False)
        save_wait_control(ckpt_dir, raw_model.llm.get_base_model(), raw_model.wait_control)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "state": state,
        },
        ckpt_dir / "trainer_state.pt",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--val-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--lr-proj", type=float, default=5e-5)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--eval-interval", type=int, default=750)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--pure-blank-prob", type=float, default=0.07)
    ap.add_argument("--trunc-prob", type=float, default=0.18)
    ap.add_argument("--min-blank-run", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help=">0 caps total optimizer steps (for smoke test)")
    ap.add_argument("--wait-eos", action="store_true", help="Train separate WAIT and EOS terminal markers")
    args = ap.parse_args()

    dist.init_process_group(backend="hccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    rng = random.Random(seed)
    complete_pause_rng = (
        random.Random(seed ^ WAIT_COMPLETE_PAUSE_SEED_OFFSET) if args.wait_eos else None
    )

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if args.wait_eos:
            config.update(
                complete_pause_probability=WAIT_COMPLETE_PAUSE_PROBABILITY,
                complete_pause_frames=WAIT_COMPLETE_PAUSE_FRAMES,
                complete_pause_seed_xor=WAIT_COMPLETE_PAUSE_SEED_OFFSET,
            )
        (args.out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # Load frozen streaming SenseVoice v3.1 non-distilled
    tokens = json.loads((SV_DIR / "tokens.json").read_text(encoding="utf-8"))
    sv_sp = spm.SentencePieceProcessor(model_file=str(SV_DIR / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
    sv_model = load_acoustic(SV_DIR, device)
    for p in sv_model.parameters():
        p.requires_grad = False

    # Load tokenizer + Qwen2.5-1.5B + LoRA + Projector
    from aispeech_asr_config import ModelConfig
    from model.projector import EncoderProjectorLinearSiLU
    from utils.npu_flash_attn import patch_npu_flash_attn

    tokenizer = AutoTokenizer.from_pretrained(str(LLM_DIR))
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.add_special_tokens({"additional_special_tokens": ["<speech>"]})
    speech_tok_id = tokenizer.convert_tokens_to_ids("<speech>")

    llm = AutoModelForCausalLM.from_pretrained(
        str(LLM_DIR),
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
    )
    llm.config.use_cache = False
    for p in llm.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"],
    )
    llm = get_peft_model(llm, lora_cfg)
    wait_control = attach_wait_control(llm.get_base_model(), tokenizer) if args.wait_eos else None
    patch_npu_flash_attn()

    mcfg = ModelConfig(
        llm_name="Qwen2.5-1.5B-Instruct", llm_path=str(LLM_DIR), llm_dim=1536,
        encoder_name="sensevoice", encoder_path=str(SV_DIR), encoder_dim=25055,
        encoder_projector="linear-silu", encoder_projector_ds_rate=1,
    )
    projector = EncoderProjectorLinearSiLU(mcfg)
    ckpt = torch.load(str(INIT_PROJ), map_location="cpu")
    proj_state = {k[len("encoder_projector.") :]: v for k, v in ckpt.items() if k.startswith("encoder_projector.")}
    projector.load_state_dict(proj_state, strict=True)
    del ckpt

    prompt_str = PROMPT_TEMPLATE.format(ASR_PROMPT_TEXT)
    prompt_ids = torch.tensor(tokenizer.encode(prompt_str), dtype=torch.long)

    model = StreamingBlankTASU(
        projector, llm, prompt_ids, speech_tok_id, tokenizer.eos_token_id, wait_control,
    ).to(device)
    wait_head = model.llm.get_base_model().get_output_embeddings() if args.wait_eos else None
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    if rank == 0:
        n_proj = sum(p.numel() for p in projector.parameters() if p.requires_grad)
        n_lora = sum(p.numel() for p in llm.parameters() if p.requires_grad)
        print(f"[Phase B] Trainable params: projector={n_proj/1e6:.2f}M, lora={n_lora/1e6:.2f}M, world_size={world_size}", flush=True)

    train_ds = StreamingAudioDataset(args.train_manifest, max_frames=500)
    val_ds = StreamingAudioDataset(args.val_manifest, max_frames=500)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=args.num_workers, collate_fn=collate_audio, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, sampler=val_sampler,
        num_workers=2, collate_fn=collate_audio, pin_memory=False, drop_last=False,
    )

    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.projector.parameters() if p.requires_grad], "lr": args.lr_proj},
            {"params": [p for p in model.llm.parameters() if p.requires_grad], "lr": args.lr_lora},
        ],
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=0.01,
    )

    def lr_lambda(step):
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Probe datasets on rank 0
    frontend = StreamingFeatureExtractor(str(SV_DIR / "am.mvn"), dither=0.0) if rank == 0 else None
    probe5_rows = [json.loads(l) for l in (PHASE_A / "data/probe5/multitask.jsonl").read_text().splitlines() if l.strip()] if rank == 0 else []
    dev_clean_rows = [json.loads(l) for l in (PHASE_A / "data/dev-clean/multitask.jsonl").read_text().splitlines() if l.strip()] if rank == 0 else []

    status_file = args.out_dir / "STATUS.md"
    metrics_file = args.out_dir / "metrics.jsonl"

    def write_status(msg: str):
        if rank == 0:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            line = f"[{ts}] {msg}"
            print(line, flush=True)
            with status_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    write_status(
        f"Phase B Training Started | epochs={args.epochs}, steps_per_epoch={steps_per_epoch}, "
        f"total_steps={total_steps}, global_batch={args.batch_size * args.grad_accum * world_size}"
    )
    if wait_head is not None:
        write_status(
            f"WAIT init | wait_id={model.wait_token_id} eos_id={model.eos_token_id} "
            f"input_embedding=frozen_eos output_dtype={wait_head.wait_row.dtype} "
            f"{wait_head.init_diagnostics}"
        )

    # Step 0 baseline probe before any weight updates!
    val_loss0, val_acc0, diag0 = run_validation_and_probes(
        ddp_model, sv_model, val_loader, probe5_rows, dev_clean_rows,
        frontend, tokens, sv_sp, tokenizer, device, rank, world_size, min_blank_run=args.min_blank_run,
    )
    if rank == 0:
        write_status(
            f"STEP 0 (Init) | val_loss={val_loss0:.4f} val_acc={val_acc0:.4f} | "
            f"blank_silent={diag0['pure_blank_silence_rate']*100:.1f}% ({diag0['pure_blank_tested']}) | "
            f"trunc_exact={diag0['trunc_exact_stop_rate']*100:.1f}% avg_extra={diag0['trunc_avg_extra_words']:.2f}"
        )
        if wait_head is not None:
            diag0["wait_init"] = wait_head.init_diagnostics
            write_status(
                f"STEP 0 terminal probes | blank_wait={diag0['pure_blank_wait_rate']:.2%} "
                f"trunc_wait={diag0['trunc_wait_rate']:.2%} "
                f"natural_full_pause_eos={diag0['full_pause_eos_rate']:.2%} "
                f"(n={diag0['full_pause_eos_tested']})"
            )
        with metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 0, "epoch": 0, **diag0}, ensure_ascii=False) + "\n")

    # The WAIT variant selects from trained checkpoints; the initialization
    # has never learned the newly assigned control token.
    best_val_loss = float("inf") if args.wait_eos else val_loss0
    global_step = 0
    t_start = time.time()
    ddp_model.train()
    optimizer.zero_grad(set_to_none=True)

    run_loss = 0.0
    run_corr = 0
    run_tot = 0
    run_regimes = training_regime_counts(args.wait_eos)
    full_seen = full_pause_augmented = 0
    micro = 0

    stop_early = False
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        for batch in train_loader:
            with torch.no_grad():
                feats = batch["feats"].to(device)
                sv_out = sv_model.forward_reference(
                    feats, batch["lengths"], batch["block_lengths"], torch.full_like(batch["lengths"], CHUNK)
                )
                probs = sv_out.ctc_logits.float().softmax(dim=-1)
                valids = batch["valids"].to(device)
                psd_outs, psd_lens, t_lists, rc = build_augmented_batch(
                    probs, valids, batch["targets"], tokens, sv_sp, tokenizer, rng,
                    pure_blank_prob=args.pure_blank_prob, trunc_prob=args.trunc_prob, min_blank_run=args.min_blank_run,
                    wait_token_id=model.wait_token_id,
                    complete_pause_rng=complete_pause_rng,
                )

            for k in run_regimes:
                run_regimes[k] += rc[k]
            if wait_head is not None:
                full_seen += rc["full"]
                full_pause_augmented += rc["full_pause_augmented"]

            micro += 1
            sync_ctx = ddp_model.no_sync() if (micro % args.grad_accum != 0) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    loss, corr, tot = ddp_model(psd_outs, psd_lens, t_lists)
                    scaled_loss = loss / args.grad_accum
                scaled_loss.backward()

            run_loss += float(loss.item())
            run_corr += corr
            run_tot += tot

            if micro % args.grad_accum == 0:
                next_step = global_step + 1
                wait_snapshot = None
                if wait_head is not None and (next_step == 1 or next_step % args.log_interval == 0):
                    wait_snapshot = snapshot_wait_step(wait_head, next_step)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0,
                    error_if_nonfinite=args.wait_eos,
                )
                optimizer.step()
                if wait_snapshot is not None:
                    wait_update = finish_wait_step(wait_head, next_step, wait_snapshot)
                    write_status(f"WAIT update step={next_step} | {wait_update}")
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_interval == 0 and rank == 0:
                    avg_l = run_loss / (args.log_interval * args.grad_accum)
                    avg_a = run_corr / max(1, run_tot)
                    elapsed = time.time() - t_start
                    sps = global_step / max(1e-6, elapsed)
                    eta_h = (total_steps - global_step) / max(1e-6, sps) / 3600.0
                    write_status(
                        f"step {global_step}/{total_steps} (ep {epoch+1}/{args.epochs}) | "
                        f"loss={avg_l:.4f} acc={avg_a:.4f} lr_lora={scheduler.get_last_lr()[1]:.2e} | "
                        f"regimes={run_regimes} | elapsed={elapsed/60:.1f}m ETA={eta_h:.2f}h"
                    )
                    run_loss = 0.0
                    run_corr = 0
                    run_tot = 0
                    run_regimes = training_regime_counts(args.wait_eos)

                if global_step % args.eval_interval == 0 or global_step == total_steps:
                    vl, va, diag = run_validation_and_probes(
                        ddp_model, sv_model, val_loader, probe5_rows, dev_clean_rows,
                        frontend, tokens, sv_sp, tokenizer, device, rank, world_size, min_blank_run=args.min_blank_run,
                    )
                    if wait_head is not None:
                        augmentation = torch.tensor(
                            [float(full_seen), float(full_pause_augmented)], dtype=torch.float32, device=device,
                        )
                        dist.all_reduce(augmentation, op=dist.ReduceOp.SUM)
                        total_full, total_augmented = (int(round(v)) for v in augmentation.tolist())
                        diag.update(
                            train_full=total_full,
                            train_full_pause_augmented=total_augmented,
                            train_full_pause_augmented_rate=total_augmented / max(1, total_full),
                        )
                    if rank == 0:
                        is_best = vl < best_val_loss
                        if is_best:
                            best_val_loss = vl
                        write_status(
                            f"EVAL step {global_step}/{total_steps} | val_loss={vl:.4f} (best={best_val_loss:.4f}) val_acc={va:.4f} | "
                            f"blank_silent={diag['pure_blank_silence_rate']*100:.1f}% | "
                            f"trunc_exact={diag['trunc_exact_stop_rate']*100:.1f}% avg_extra={diag['trunc_avg_extra_words']:.2f}"
                        )
                        if wait_head is not None:
                            write_status(
                                f"EVAL terminal probes | blank_wait={diag['pure_blank_wait_rate']:.2%} "
                                f"trunc_wait={diag['trunc_wait_rate']:.2%} "
                                f"natural_full_pause_eos={diag['full_pause_eos_rate']:.2%} "
                                f"(n={diag['full_pause_eos_tested']}) "
                                f"training_augmented_full={total_augmented}/{total_full}"
                            )
                        for pk, pv in diag["probe5_greedy"].items():
                            write_status(f"  probe5[{pk}]: {pv[:140]}")
                        with metrics_file.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"step": global_step, "epoch": epoch + 1, **diag}, ensure_ascii=False) + "\n")
                        state = {"step": global_step, "epoch": epoch + 1, "best_val_loss": best_val_loss}
                        save_checkpoint(args.out_dir, "latest", model, optimizer, scheduler, state)
                        if is_best:
                            save_checkpoint(args.out_dir, "best", model, optimizer, scheduler, state)
                    dist.barrier()

                if global_step >= total_steps:
                    stop_early = True
                    break
        if stop_early:
            break

    write_status(f"=== Phase B Training Complete at step {global_step} (best_val_loss={best_val_loss:.4f}) ===")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
