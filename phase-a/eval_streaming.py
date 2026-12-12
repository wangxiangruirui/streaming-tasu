#!/usr/bin/env python3
"""Streaming SenseVoice (660ms R=1) x TASU evaluator with decoding hygiene & exact CTC-LLM dual scoring."""

import argparse
import difflib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
import torch_npu
from torch.nn.utils.rnn import pad_sequence
from transformers import LogitsProcessor, LogitsProcessorList

STREAM_ROOT = Path(__file__).resolve().parents[1]
FULL_TC = STREAM_ROOT / "full-test-clean"
ASSETS = FULL_TC / "assets"
MULTITASK = FULL_TC / "runtime/Multitask"
SV_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/SenseVoiceSmall")
LLM_DIR = Path("/aistor/sjtu/hpc_stor01/home/yangyi/model/Qwen2.5-1.5B-Instruct")
PROJ_CKPT = Path("/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/ckpt/half_audio_finetuned/pytorch_model.bin")

os.environ.setdefault("TASU_STREAM_WORK", str(FULL_TC))
sys.path.insert(0, str(ASSETS))
sys.path.insert(0, str(FULL_TC / "driver"))
sys.path.insert(0, str(MULTITASK))

from tasu_v31_acoustic import CHUNK, StreamingFeatureExtractor, features_for_stream, load_acoustic, read_pcm

ASR_PROMPT_TEXT = "请识别语音并转写为英文,只生成转写结果:"
PROMPT_TEMPLATE = "<|im_start|>user\n{}<speech><|im_end|>\n<|im_start|>assistant\n"


def normalize_for_sv(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9'\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_word_token(word: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", word.lower())


def ctc_prefix_beam_search(log_probs_np: np.ndarray, beam_size: int = 10, top_k: int = 15, blank_id: int = 0):
    """Fast CTC prefix beam search returning top beam sequences (as list of token IDs)."""
    T, V = log_probs_np.shape
    neg_inf = -1e30

    def logaddexp(a, b):
        if a <= neg_inf / 2:
            return b
        if b <= neg_inf / 2:
            return a
        if a < b:
            a, b = b, a
        return a + math.log1p(math.exp(b - a))

    # prefix (tuple of token ids) -> (p_blank, p_nonblank)
    beams = {(): (0.0, neg_inf)}
    for t in range(T):
        row = log_probs_np[t]
        p_blank_t = float(row[blank_id])
        # Fast path: if frame is overwhelmingly blank, only advance blank probs
        if p_blank_t > -0.005:  # exp(-0.005) ~= 0.995
            new_beams = {}
            for pref, (pb, pnb) in beams.items():
                ptot = logaddexp(pb, pnb)
                new_beams[pref] = (ptot + p_blank_t, neg_inf)
            beams = new_beams
            continue

        # Top-k candidate tokens at frame t
        if top_k < V:
            cand_ids = np.argpartition(row, -top_k)[-top_k:]
        else:
            cand_ids = np.arange(V)

        next_beams = {}
        for pref, (pb, pnb) in beams.items():
            ptot = logaddexp(pb, pnb)
            # Extend with blank
            nb_pb, nb_pnb = next_beams.get(pref, (neg_inf, neg_inf))
            next_beams[pref] = (logaddexp(nb_pb, ptot + p_blank_t), nb_pnb)

            last_tok = pref[-1] if pref else None
            for cid in cand_ids:
                cid = int(cid)
                if cid == blank_id or cid in (1, 2):
                    continue
                lp = float(row[cid])
                if cid == last_tok:
                    # Stay in same prefix from non-blank
                    nb_pb, nb_pnb = next_beams.get(pref, (neg_inf, neg_inf))
                    next_beams[pref] = (nb_pb, logaddexp(nb_pnb, pnb + lp))
                    # Extend same token only from blank
                    if pb > neg_inf / 2:
                        npref = pref + (cid,)
                        nb_pb2, nb_pnb2 = next_beams.get(npref, (neg_inf, neg_inf))
                        next_beams[npref] = (nb_pb2, logaddexp(nb_pnb2, pb + lp))
                else:
                    npref = pref + (cid,)
                    nb_pb2, nb_pnb2 = next_beams.get(npref, (neg_inf, neg_inf))
                    next_beams[npref] = (nb_pb2, logaddexp(nb_pnb2, ptot + lp))

        # Prune
        scored = sorted(
            next_beams.items(),
            key=lambda kv: logaddexp(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_size]
        beams = dict(scored)

    final = sorted(
        ((pref, logaddexp(pb, pnb)) for pref, (pb, pnb) in beams.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    return final


def tail_trim_candidate(qwen_text: str, ctc_text: str) -> str | None:
    """If Qwen text extends past the aligned end of CTC text, return trimmed prefix."""
    q_raw = qwen_text.strip().split()
    c_raw = ctc_text.strip().split()
    if not q_raw or not c_raw:
        return None
    q_norm = [clean_word_token(w) for w in q_raw]
    c_norm = [clean_word_token(w) for w in c_raw]
    if len(q_norm) <= len(c_norm):
        return None

    # Direct prefix match check
    if q_norm[: len(c_norm)] == c_norm:
        return " ".join(q_raw[: len(c_norm)]).rstrip(" ,;:-")

    sm = difflib.SequenceMatcher(None, q_norm, c_norm, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
    if not blocks:
        return None
    # Find rightmost match that reaches near the end of CTC (within last 2 words)
    end_blocks = [b for b in blocks if b.b + b.size >= len(c_norm) - 2]
    if not end_blocks:
        return None
    last = end_blocks[-1]
    remaining_ctc = len(c_norm) - (last.b + last.size)
    cut = last.a + last.size + remaining_ctc
    if 0 < cut < len(q_raw):
        return " ".join(q_raw[:cut]).rstrip(" ,;:-")
    return None


class PerSampleBudgetAndLoopProcessor(LogitsProcessor):
    """Per-sample dynamic token budget + token-level short-cycle loop guard for batched beam search."""

    def __init__(
        self,
        budgets: list[int] | None,
        num_beams: int,
        eos_token_id: int,
        enable_loop_guard: bool = False,
        short_period_max: int = 2,
        short_repeat_limit: int = 3,
        long_period_max: int = 20,
        wait_token_id: int | None = None,
    ):
        self.budgets = budgets
        self.num_beams = num_beams
        self.eos_token_id = eos_token_id
        self.stop_ids = [eos_token_id] if wait_token_id is None else [eos_token_id, wait_token_id]
        self.enable_loop_guard = enable_loop_guard
        self.short_period_max = short_period_max
        self.short_repeat_limit = short_repeat_limit
        self.long_period_max = long_period_max
        self.init_len = None
        self.budget_hits = set()
        self.loop_hits = set()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.init_len is None:
            self.init_len = input_ids.shape[1]
        gen_len = input_ids.shape[1] - self.init_len
        n_rows = scores.shape[0]

        if self.budgets is not None:
            last_toks = input_ids[:, -1].tolist() if gen_len > 0 else [None] * n_rows
            for r in range(n_rows):
                b = r // self.num_beams
                if gen_len >= self.budgets[b]:
                    if last_toks[r] not in self.stop_ids and last_toks[r] != 151643:
                        self.budget_hits.add(b)
                    stop_scores = scores[r, self.stop_ids] if len(self.stop_ids) > 1 else None
                    scores[r, :] = -float("inf")
                    if stop_scores is None:
                        scores[r, self.eos_token_id] = 0.0
                    else:
                        scores[r, self.stop_ids] = stop_scores

        if self.enable_loop_guard and gen_len >= 3:
            gen_tokens = input_ids[:, self.init_len :].tolist()
            for r in range(n_rows):
                seq = gen_tokens[r]
                b = r // self.num_beams
                if not seq or seq[-1] in self.stop_ids:
                    continue
                L = len(seq)
                banned = set()
                # 1) Short-period token loops (p=1..2, e.g. ft ft ft -> ban 4th ft)
                for p in range(1, self.short_period_max + 1):
                    need = p * self.short_repeat_limit
                    if L >= need:
                        unit = seq[L - p : L]
                        if all(seq[L - (k + 1) * p : L - k * p] == unit for k in range(1, self.short_repeat_limit)):
                            banned.add(unit[0])
                # 2) Phrase loops (p=3..20): after 2 full copies + >=2 tokens of 3rd copy, ban continuing token
                # Never touches legitimate 2x repeats like "a nottingham a nottingham" or "they they"!
                max_p = min(self.long_period_max, (L - 2) // 2)
                for p in range(self.short_period_max + 1, max_p + 1):
                    # Check if suffix of length (2*p + 2) is periodic with period p
                    seg_len = 2 * p + 2
                    if L >= seg_len:
                        ok = True
                        start = L - seg_len
                        for i in range(start + p, L):
                            if seq[i] != seq[i - p]:
                                ok = False
                                break
                        if ok:
                            banned.add(seq[L - p])
                if banned:
                    self.loop_hits.add(b)
                    for tok in banned:
                        if tok not in self.stop_ids:
                            scores[r, tok] = -float("inf")
        return scores


def load_tasu_model(device: torch.device):
    from aispeech_asr_config import ModelConfig, TrainConfig
    from model.projector import EncoderProjectorLinearSiLU
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.npu_flash_attn import patch_npu_flash_attn

    tokenizer = AutoTokenizer.from_pretrained(str(LLM_DIR))
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.add_special_tokens({"additional_special_tokens": ["<speech>"]})
    tokenizer.default_ignore_token = -100
    tokenizer.default_speech_token = tokenizer.convert_tokens_to_ids("<speech>")

    llm = AutoModelForCausalLM.from_pretrained(
        str(LLM_DIR),
        attn_implementation="eager",
    )
    for p in llm.parameters():
        p.requires_grad = False
    llm.eval()

    model_cfg = ModelConfig(
        llm_name="Qwen2.5-1.5B-Instruct",
        llm_path=str(LLM_DIR),
        llm_dim=1536,
        encoder_name="sensevoice",
        encoder_path=str(SV_DIR),
        encoder_dim=25055,
        encoder_projector="linear-silu",
        encoder_projector_ds_rate=1,
    )
    projector = EncoderProjectorLinearSiLU(model_cfg)
    patch_npu_flash_attn()

    ckpt = torch.load(str(PROJ_CKPT), map_location="cpu")
    proj_state = {
        k[len("encoder_projector.") :]: v
        for k, v in ckpt.items()
        if k.startswith("encoder_projector.")
    }
    assert proj_state, "No encoder_projector keys found in checkpoint"
    projector.load_state_dict(proj_state, strict=True)
    for p in projector.parameters():
        p.requires_grad = False
    projector.eval()

    llm.to(device)
    projector.to(device)
    return llm, projector, tokenizer


def run_psd(ctc_probs: torch.Tensor, lens: torch.Tensor, blank_id: int = 0, blank_threshold: float = 0.90):
    """Exact replica of ps-slm.py psd() with configurable blank_threshold."""
    B, T, V = ctc_probs.shape
    device = ctc_probs.device
    keep_frames, new_lens = [], []
    for b in range(B):
        L = int(lens[b].item())
        if L == 0:
            keep_frames.append(ctc_probs.new_zeros(0, V))
            new_lens.append(0)
            continue
        ids = ctc_probs[b, :L].argmax(dim=-1)
        merged_feats, merged_blank_probs = [], []
        start = 0
        ids_list = ids.tolist()
        for end in range(1, L + 1):
            if end == L or ids_list[end] != ids_list[start]:
                char_id = ids_list[start]
                if char_id == blank_id:
                    for t in range(start, end):
                        merged_feats.append(ctc_probs[b, t])
                        merged_blank_probs.append(ctc_probs[b, t, blank_id])
                else:
                    merged_feats.append(ctc_probs[b, start:end].mean(dim=0))
                    merged_blank_probs.append(ctc_probs[b, start:end, blank_id].mean())
                start = end
        merged_feats = torch.stack(merged_feats, dim=0)
        merged_blank_probs = torch.stack(merged_blank_probs, dim=0)
        keep = (merged_blank_probs < blank_threshold).nonzero(as_tuple=False).squeeze(-1)
        feats_after = merged_feats[keep]
        keep_frames.append(feats_after)
        new_lens.append(feats_after.size(0))

    max_len = max(new_lens) if new_lens else 0
    if max_len == 0:
        return ctc_probs.new_zeros(B, 0, V), torch.zeros(B, dtype=torch.long, device=device)
    padded = []
    for feat in keep_frames:
        pad_len = max_len - feat.size(0)
        if pad_len > 0:
            feat = F.pad(feat, (0, 0, 0, pad_len), value=0.0)
        padded.append(feat)
    return torch.stack(padded, dim=0), torch.tensor(new_lens, dtype=torch.long, device=device)


def build_prompt_merged_embeds(
    projector_outs: torch.Tensor,
    projector_lens: torch.Tensor,
    prompt_ids: torch.Tensor,
    speech_token_id: int,
    llm_embed_layer: torch.nn.Module,
):
    """Build left-padded merged inputs_embeds and attention_mask for a batch of ASR utterances."""
    B = projector_outs.size(0)
    device = projector_outs.device
    speech_pos = (prompt_ids == speech_token_id).nonzero(as_tuple=False).item()
    pre_embeds = llm_embed_layer(prompt_ids[:speech_pos].to(device))       # [P1, H]
    post_embeds = llm_embed_layer(prompt_ids[speech_pos + 1 :].to(device)) # [P2, H]
    H = pre_embeds.size(-1)

    seqs = []
    for b in range(B):
        La = int(projector_lens[b].item())
        seq = torch.cat([pre_embeds, projector_outs[b, :La].to(pre_embeds.dtype), post_embeds], dim=0)
        seqs.append(seq)
    max_len = max(s.size(0) for s in seqs)
    inputs_embeds = torch.zeros(B, max_len, H, dtype=pre_embeds.dtype, device=device)
    attention_mask = torch.zeros(B, max_len, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        L = seq.size(0)
        inputs_embeds[b, max_len - L :] = seq
        attention_mask[b, max_len - L :] = 1
    return inputs_embeds, attention_mask, seqs


@torch.inference_mode()
def score_candidates_llm(
    llm,
    tokenizer,
    prefix_embed: torch.Tensor,  # [P, H]
    candidates: list[str],
    device: torch.device,
):
    """Teacher-force text, then marginalize the permitted stop tokens."""
    eos_id = tokenizer.eos_token_id
    wait_id = getattr(tokenizer, "tasu_wait_token_id", None)
    embed_layer = llm.get_input_embeddings()
    P, H = prefix_embed.shape
    M = len(candidates)

    cand_id_lists = []
    for txt in candidates:
        ids = tokenizer.encode(txt, add_special_tokens=False) if txt else []
        ids = ids + [eos_id]
        cand_id_lists.append(ids)

    max_y = max(len(x) for x in cand_id_lists)
    total_len = P + max_y
    inputs_embeds = torch.zeros(M, total_len, H, dtype=prefix_embed.dtype, device=device)
    attn_mask = torch.zeros(M, total_len, dtype=torch.long, device=device)

    for i, ids in enumerate(cand_id_lists):
        Ly = len(ids)
        inputs_embeds[i, :P] = prefix_embed
        y_emb = embed_layer(torch.tensor(ids, dtype=torch.long, device=device))
        inputs_embeds[i, P : P + Ly] = y_emb
        attn_mask[i, : P + Ly] = 1

    # Position ids for right-padded batch
    outputs = llm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False)
    logits = outputs.logits  # [M, P + max_y, V]

    scores = []
    lens = []
    for i, ids in enumerate(cand_id_lists):
        Ly = len(ids)
        # Token ids[k] is predicted at position (P - 1 + k)
        pred_logits = logits[i, P - 1 : P - 1 + Ly].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        tgt = torch.tensor(ids, dtype=torch.long, device=device)
        tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        if wait_id is not None:
            tok_lp[-1] = torch.logaddexp(tok_lp[-1], log_probs[-1, wait_id])
        scores.append(float(tok_lp.sum().item()))
        lens.append(Ly)
    return scores, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="npu:0")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--num-return-sequences", type=int, default=4)
    ap.add_argument("--length-penalty", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--budget-alpha", type=float, default=0.0, help=">0 enables per-sample dynamic budget")
    ap.add_argument("--budget-beta", type=float, default=12.0)
    ap.add_argument("--min-budget", type=int, default=12)
    ap.add_argument("--loop-guard", action="store_true")
    ap.add_argument("--pure-blank-gate", action="store_true")
    ap.add_argument("--psd-blank-threshold", type=float, default=0.90)
    ap.add_argument("--dump-candidates", action="store_true")
    ap.add_argument("--ctc-beam-top", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
    torch.npu.set_device(dev_idx)
    device = torch.device(args.device)

    all_rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        all_rows = all_rows[: args.limit]
    # Strided sharding preserves length balance across shards
    shard_rows = [r for idx, r in enumerate(all_rows) if idx % args.num_shards == args.shard_id]
    print(f"[shard {args.shard_id}/{args.num_shards} on {args.device}] total={len(all_rows)}, shard={len(shard_rows)}", flush=True)

    # Load acoustic streaming model
    frontend = StreamingFeatureExtractor(str(SV_DIR / "am.mvn"), dither=0.0)
    tokens = json.loads((SV_DIR / "tokens.json").read_text(encoding="utf-8"))
    tok2id = {tok: idx for idx, tok in enumerate(tokens)}
    sv_sp = spm.SentencePieceProcessor(model_file=str(SV_DIR / "chn_jpn_yue_eng_ko_spectok.bpe.model"))

    def decode_sv_ids(frame_ids):
        return sv_sp.decode([
            tokens[v] for i, v in enumerate(frame_ids)
            if v not in (0, 1, 2) and (i == 0 or v != frame_ids[i - 1])
        ])

    def decode_sv_seq(seq_ids):
        return sv_sp.decode([tokens[v] for v in seq_ids if v not in (0, 1, 2)])

    def encode_sv_text(text: str):
        norm = normalize_for_sv(text)
        if not norm:
            return []
        pieces = sv_sp.encode_as_pieces(norm)
        return [tok2id[p] for p in pieces if p in tok2id and tok2id[p] not in (0, 1, 2)]

    def score_ctc_cpu(log_probs_cpu: torch.Tensor, valid_T: int, text: str):
        ids = encode_sv_text(text)
        if not ids:
            return float(log_probs_cpu[:valid_T, 0].sum().item()), 0
        if len(ids) > valid_T:
            return float("-inf"), len(ids)
        lp = log_probs_cpu[:valid_T].unsqueeze(1)
        tgt = torch.tensor(ids, dtype=torch.long)
        loss = F.ctc_loss(
            lp, tgt,
            torch.tensor([valid_T]), torch.tensor([len(ids)]),
            blank=0, reduction="sum", zero_infinity=False,
        )
        val = float(-loss.item())
        return (val if torch.isfinite(loss) else float("-inf")), len(ids)

    sv_model = load_acoustic(SV_DIR, device)

    llm, projector, tokenizer = load_tasu_model(device)
    prompt_str = PROMPT_TEMPLATE.format(ASR_PROMPT_TEXT)
    prompt_ids = torch.tensor(tokenizer.encode(prompt_str), dtype=torch.long)

    # Pre-extract features and sort by length for fast batching (output will preserve shard order!)
    feat_items = []
    for orig_idx, r in enumerate(shard_rows):
        feats, valid = features_for_stream(frontend, read_pcm(r["path"]), add_tail=False)
        feat_items.append((valid, orig_idx, r, feats))
    feat_items.sort(key=lambda x: x[0])

    preds_map = {}
    ctc_map = {}
    cands_map = {}
    stats = {
        "shard_id": args.shard_id,
        "utterances": len(shard_rows),
        "pure_blank_gated": 0,
        "budget_hits": 0,
        "loop_hits": 0,
    }

    n_return = min(args.num_return_sequences, args.num_beams)
    t_inf = time.time()

    with torch.inference_mode():
        for bstart in range(0, len(feat_items), args.batch_size):
            chunk = feat_items[bstart : bstart + args.batch_size]
            valids = [x[0] for x in chunk]
            rows_b = [x[2] for x in chunk]
            feats_b = [x[3] for x in chunk]
            B = len(chunk)

            # 1. Streaming SenseVoice forward
            lengths = torch.tensor([len(f) for f in feats_b])
            block_lengths = pad_sequence(
                [torch.tensor([min(CHUNK, len(f) - s) for s in range(0, len(f), CHUNK)]) for f in feats_b],
                batch_first=True,
            )
            feat_pad = pad_sequence(feats_b, batch_first=True).to(device)
            sv_out = sv_model.forward_reference(feat_pad, lengths, block_lengths, torch.full_like(lengths, CHUNK))
            log_probs_gpu = F.log_softmax(sv_out.ctc_logits.float(), dim=-1)
            probs_gpu = log_probs_gpu.exp()
            ids_batch = probs_gpu.argmax(dim=-1).cpu().tolist()
            log_probs_cpu = log_probs_gpu.cpu()

            ctc_greedys = []
            for i in range(B):
                ctc_greedys.append(decode_sv_ids(ids_batch[i][: valids[i]]).strip())

            # 2. PSD + Projector
            valid_lens_gpu = torch.tensor(valids, dtype=torch.long, device=device)
            psd_outs, psd_lens = run_psd(probs_gpu, valid_lens_gpu, blank_id=0, blank_threshold=args.psd_blank_threshold)

            # Pure-blank gating mask
            active_indices = []
            for i in range(B):
                uid = rows_b[i]["key"]
                ctc_map[uid] = ctc_greedys[i]
                if (args.pure_blank_gate and (not ctc_greedys[i] or int(psd_lens[i].item()) == 0)) or int(psd_lens[i].item()) == 0:
                    stats["pure_blank_gated"] += 1
                    preds_map[uid] = ""
                    if args.dump_candidates:
                        c_lp, c_len = score_ctc_cpu(log_probs_cpu[i], valids[i], "")
                        cands_map[uid] = {
                            "key": uid,
                            "frames": valids[i],
                            "ctc_greedy": "",
                            "pure_blank_gated": True,
                            "hit_budget": False,
                            "hit_loop": False,
                            "candidates": [
                                {"text": "", "source": "pure_blank_gate", "ctc_logp": c_lp, "ctc_len": c_len, "llm_logp": 0.0, "llm_len": 1}
                            ],
                        }
                else:
                    active_indices.append(i)

            if not active_indices:
                continue

            act_psd = psd_outs[active_indices]
            act_psd_lens = psd_lens[active_indices]
            proj_outs = projector(act_psd)
            inputs_embeds, attn_mask, prefix_seqs = build_prompt_merged_embeds(
                proj_outs, act_psd_lens, prompt_ids, tokenizer.default_speech_token, llm.get_input_embeddings()
            )

            # Build LogitsProcessor for dynamic budget & loop guard
            budgets = None
            max_new = args.max_new_tokens
            if args.budget_alpha > 0:
                budgets = []
                for idx_i in active_indices:
                    ctc_toks = len(tokenizer.encode(ctc_greedys[idx_i], add_special_tokens=False))
                    cap = max(args.min_budget, int(math.ceil(args.budget_alpha * ctc_toks + args.budget_beta)))
                    cap = min(cap, args.max_new_tokens)
                    budgets.append(cap)
                max_new = max(budgets) + 2

            proc = None
            lp_list = LogitsProcessorList()
            if budgets is not None or args.loop_guard:
                proc = PerSampleBudgetAndLoopProcessor(
                    budgets=budgets,
                    num_beams=args.num_beams,
                    eos_token_id=tokenizer.eos_token_id,
                    enable_loop_guard=args.loop_guard,
                )
                lp_list.append(proc)

            gen_kwargs = dict(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                max_new_tokens=max_new,
                num_beams=args.num_beams,
                num_return_sequences=n_return,
                do_sample=False,
                min_length=1,
                top_p=1.0,
                repetition_penalty=1.0,
                length_penalty=args.length_penalty,
                temperature=1.0,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            if len(lp_list) > 0:
                gen_kwargs["logits_processor"] = lp_list

            gen_out = llm.generate(**gen_kwargs)
            seqs_out = gen_out.sequences  # [len(active) * n_return, gen_len]
            seq_scores = getattr(gen_out, "sequences_scores", None)
            decoded_all = tokenizer.batch_decode(seqs_out, add_special_tokens=False, skip_special_tokens=True)

            budget_hits_set = proc.budget_hits if proc is not None else set()
            loop_hits_set = proc.loop_hits if proc is not None else set()

            for loc_b, idx_i in enumerate(active_indices):
                uid = rows_b[idx_i]["key"]
                hit_b = loc_b in budget_hits_set
                hit_l = loc_b in loop_hits_set
                if hit_b:
                    stats["budget_hits"] += 1
                if hit_l:
                    stats["loop_hits"] += 1

                q_beams = [
                    decoded_all[loc_b * n_return + k].replace("\n", " ").strip()
                    for k in range(n_return)
                ]
                preds_map[uid] = q_beams[0]

                if args.dump_candidates:
                    pool = []
                    seen = set()

                    def add_cand(txt, src, bscore=None):
                        t = " ".join(txt.replace("\n", " ").split())
                        if t not in seen:
                            seen.add(t)
                            pool.append({"text": t, "source": src, "beam_score": bscore})

                    for k, qt in enumerate(q_beams):
                        bs = float(seq_scores[loc_b * n_return + k].item()) if seq_scores is not None else None
                        add_cand(qt, f"qwen_beam_{k}", bs)

                    add_cand(ctc_greedys[idx_i], "ctc_greedy", None)

                    if args.ctc_beam_top > 0:
                        lp_np = log_probs_cpu[idx_i, : valids[idx_i]].numpy()
                        cb = ctc_prefix_beam_search(lp_np, beam_size=10, top_k=15, blank_id=0)
                        for k, (seq_ids, _) in enumerate(cb[: args.ctc_beam_top]):
                            add_cand(decode_sv_seq(seq_ids), f"ctc_beam_{k}", None)

                    for k, qt in enumerate(q_beams):
                        trimmed = tail_trim_candidate(qt, ctc_greedys[idx_i])
                        if trimmed:
                            add_cand(trimmed, f"qwen_trimmed_{k}", None)

                    cand_texts = [c["text"] for c in pool]
                    llm_lps, llm_lens = score_candidates_llm(llm, tokenizer, prefix_seqs[loc_b], cand_texts, device)
                    for c, llp, llen in zip(pool, llm_lps, llm_lens):
                        clp, clen = score_ctc_cpu(log_probs_cpu[idx_i], valids[idx_i], c["text"])
                        c["ctc_logp"] = clp
                        c["ctc_len"] = clen
                        c["llm_logp"] = llp
                        c["llm_len"] = llen
                        c["words"] = len(c["text"].split())

                    cands_map[uid] = {
                        "key": uid,
                        "frames": valids[idx_i],
                        "psd_rows": int(act_psd_lens[loc_b].item()),
                        "ctc_greedy": ctc_greedys[idx_i],
                        "pure_blank_gated": False,
                        "hit_budget": hit_b,
                        "hit_loop": hit_l,
                        "candidates": pool,
                    }

            done_cnt = min(bstart + B, len(feat_items))
            if done_cnt % 160 < B or done_cnt == len(feat_items):
                dt = time.time() - t_inf
                print(
                    f"[shard {args.shard_id}] {done_cnt}/{len(feat_items)} ({dt:.1f}s, "
                    f"budget_hits={stats['budget_hits']}, loop_hits={stats['loop_hits']})",
                    flush=True,
                )

    # Write shard outputs in original shard manifest order
    suffix = f".shard{args.shard_id}" if args.num_shards > 1 else ""
    with (args.out_dir / f"hyp_pred{suffix}").open("w", encoding="utf-8", newline="\n") as fp, \
         (args.out_dir / f"hyp_ctc{suffix}").open("w", encoding="utf-8", newline="\n") as fc:
        for r in shard_rows:
            k = r["key"]
            fp.write(f"{k}\t{preds_map[k]}\n")
            fc.write(f"{k}\t{ctc_map[k]}\n")

    if args.dump_candidates:
        with (args.out_dir / f"candidates{suffix}.jsonl").open("w", encoding="utf-8", newline="\n") as fcand:
            for r in shard_rows:
                fcand.write(json.dumps(cands_map[r["key"]], ensure_ascii=False) + "\n")

    stats["elapsed_sec"] = round(time.time() - t0, 2)
    (args.out_dir / f"stats{suffix}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[shard {args.shard_id}] DONE in {stats['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
