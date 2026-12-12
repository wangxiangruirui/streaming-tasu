#!/usr/bin/env python3
"""Compressed-blank PSD and CTC word-boundary prefix utilities shared by Phase B training and evaluation."""
import re
import torch
import torch.nn.functional as F


DANGLING_WORDS = {
    "a", "an", "the", "in", "of", "to", "and", "or", "but", "with", "for",
    "at", "by", "on", "as", "is", "are", "was", "were", "that", "which",
    "whether", "who", "this", "his", "her", "their", "my", "our", "not",
    "into", "from", "upon", "about", "than", "then", "if", "when", "where",
}


def clean_asr_target(text: str) -> str:
    return re.sub(r"[^A-Za-z\s.,!?']+", "", text).lower().strip()


def psd_with_compressed_blank(
    ctc_probs: torch.Tensor,
    lens: torch.Tensor,
    blank_id: int = 0,
    blank_threshold: float = 0.90,
    min_blank_run: int = 3,
    keep_trailing_blank: bool = True,
):
    """
    Compress streaming CTC posteriors while preserving explicit <blank> signals:
      - Adjacent identical non-blank frames: merged by mean, kept if avg_blank_prob < blank_threshold.
      - Ambiguous blank frames (p_blank < blank_threshold): kept individually (original TASU behavior).
      - High-confidence blank runs (p_blank >= blank_threshold):
          * Short mid-speech runs (< min_blank_run) are dropped (avoids 4-5x bloat).
          * Sustained pauses (>= min_blank_run), trailing end-of-utterance blanks (when keep_trailing_blank=True),
            or pure-blank segments are collapsed into ONE merged <blank> posterior vector and KEPT!
    Always returns at least 1 row per utterance.
    """
    B, T, V = ctc_probs.shape
    device = ctc_probs.device
    keep_frames, new_lens = [], []

    for b in range(B):
        L = int(lens[b].item())
        if L <= 0:
            bv = ctc_probs.new_zeros(1, V)
            bv[0, blank_id] = 1.0
            keep_frames.append(bv)
            new_lens.append(1)
            continue

        row_probs = ctc_probs[b, :L]
        ids_list = row_probs.argmax(dim=-1).tolist()
        blank_p_list = row_probs[:, blank_id].tolist()

        out_vecs = []
        start = 0
        while start < L:
            cid = ids_list[start]
            end = start + 1
            while end < L and ids_list[end] == cid:
                end += 1

            if cid != blank_id:
                avg_bp = sum(blank_p_list[start:end]) / (end - start)
                if avg_bp < blank_threshold:
                    out_vecs.append(row_probs[start:end].mean(dim=0))
            else:
                # Split blank segment into high-conf blank sub-runs (>= thresh) and low-conf individual frames (< thresh)
                t = start
                while t < end:
                    if blank_p_list[t] < blank_threshold:
                        out_vecs.append(row_probs[t])
                        t += 1
                    else:
                        sub_s = t
                        while t < end and blank_p_list[t] >= blank_threshold:
                            t += 1
                        sub_len = t - sub_s
                        is_trailing = (t == L)
                        is_all_blank = (sub_s == 0 and t == L)
                        if is_all_blank or (keep_trailing_blank and is_trailing) or (sub_len >= min_blank_run):
                            out_vecs.append(row_probs[sub_s:t].mean(dim=0))
            start = end

        if not out_vecs:
            # Fallback: keep mean of all frames (pure blank)
            out_vecs.append(row_probs.mean(dim=0))

        stacked = torch.stack(out_vecs, dim=0)
        keep_frames.append(stacked)
        new_lens.append(stacked.size(0))

    max_len = max(new_lens)
    padded = []
    for feat in keep_frames:
        pad_len = max_len - feat.size(0)
        if pad_len > 0:
            feat = F.pad(feat, (0, 0, 0, pad_len), value=0.0)
        padded.append(feat)
    return torch.stack(padded, dim=0), torch.tensor(new_lens, dtype=torch.long, device=device)


def extract_ctc_word_spans(frame_ids: list[int], tokens: list[str], sv_sp):
    """
    Collapse CTC greedy frame IDs into words with their exact ending frame index.
    Returns list of (word_str_lower, end_frame_idx).
    """
    pieces = []
    prev = None
    for t, vid in enumerate(frame_ids):
        if vid in (0, 1, 2):
            prev = vid
            continue
        if vid == prev:
            if pieces:
                pieces[-1] = (pieces[-1][0], t)
            continue
        pieces.append((tokens[vid], t))
        prev = vid

    if not pieces:
        return []

    words = []
    cur_pieces = []
    cur_end = 0
    for tok, end_t in pieces:
        if tok.startswith("▁") and cur_pieces:
            w = sv_sp.decode(cur_pieces).strip().lower()
            if w:
                words.append((w, cur_end))
            cur_pieces = [tok]
            cur_end = end_t
        else:
            cur_pieces.append(tok)
            cur_end = end_t
    if cur_pieces:
        w = sv_sp.decode(cur_pieces).strip().lower()
        if w:
            words.append((w, cur_end))
    return words
