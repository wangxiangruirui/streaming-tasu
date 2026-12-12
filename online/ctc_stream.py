"""Incremental equivalent of the Phase A connectionist temporal classification search."""

import math

import numpy as np

NEG_INF = -1e30


def logaddexp(a, b):
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def beam_score(item):
    return logaddexp(*item[1])


class PosteriorStream:
    """Maintain acoustic hypotheses and keep original posterior rows for final scoring."""

    def __init__(self, beam_size=10, top_k=15, blank_threshold=0.9, vocab_size=None,
                 fusion=None, retain_probabilities=True):
        if (beam_size < 1 or top_k < 1 or not 0 < blank_threshold <= 1
                or (vocab_size is not None and vocab_size < 3)):
            raise ValueError("Invalid CTC search or blank configuration")
        self.beam_size = beam_size
        self.top_k = top_k
        self.blank_log_threshold = math.log(blank_threshold)
        self.vocab_size = vocab_size
        self.fusion = fusion
        self.retain_probabilities = retain_probabilities
        self.beams = {(): (0.0, NEG_INF)}
        self.greedy = []
        self.previous = None
        self.trailing_blank_frames = 0
        self.all_blank = True
        self.blocks = []
        self.frames = 0

    def push(self, log_probs):
        if log_probs.ndim != 2 or log_probs.shape[1] < 3:
            raise ValueError("Expected frame by vocabulary log probability")
        if self.vocab_size is None:
            self.vocab_size = log_probs.shape[1]
        elif log_probs.shape[1] != self.vocab_size:
            raise ValueError("CTC vocabulary size changed mid-stream")
        if not len(log_probs):
            return
        if self.retain_probabilities:
            self.blocks.append(log_probs.copy())
        self.frames += len(log_probs)
        frame_tokens = log_probs.argmax(axis=1)
        for row, frame_token in zip(log_probs, frame_tokens):
            token = int(frame_token)
            if token not in (0, 1, 2) and token != self.previous:
                self.greedy.append(token)
            self.previous = token
            blank = float(row[0])
            if blank >= self.blank_log_threshold:
                self.trailing_blank_frames += 1
            else:
                self.trailing_blank_frames = 0
                self.all_blank = False
            self._advance_beam(row, blank)
        return frame_tokens

    def _advance_beam(self, row, blank):
        # Match the high-confidence fast path in phase-a/eval_streaming.py.
        if blank > -0.005:
            self.beams = {
                prefix: (logaddexp(*scores) + blank, NEG_INF)
                for prefix, scores in self.beams.items()
            }
            return
        candidates = (
            np.argpartition(row, -self.top_k)[-self.top_k:]
            if self.top_k < len(row) else np.arange(len(row))
        )
        next_beams = {}
        for prefix, (pb, pnb) in self.beams.items():
            total = logaddexp(pb, pnb)
            next_pb, next_pnb = next_beams.get(prefix, (NEG_INF, NEG_INF))
            next_beams[prefix] = (logaddexp(next_pb, total + blank), next_pnb)
            last = prefix[-1] if prefix else None
            for candidate in candidates:
                token = int(candidate)
                if token in (0, 1, 2):
                    continue
                probability = float(row[token])
                if token == last:
                    next_pb, next_pnb = next_beams.get(prefix, (NEG_INF, NEG_INF))
                    next_beams[prefix] = (next_pb, logaddexp(next_pnb, pnb + probability))
                    source = pb
                    if source <= NEG_INF / 2:
                        continue
                else:
                    source = total
                extended = (*prefix, token)
                next_pb, next_pnb = next_beams.get(extended, (NEG_INF, NEG_INF))
                next_beams[extended] = (next_pb, logaddexp(next_pnb, source + probability))
        self.beams = dict(sorted(next_beams.items(), key=self._ranking, reverse=True)[:self.beam_size])

    def _ranking(self, item):
        return beam_score(item) + (self.fusion.score(item[0]) if self.fusion is not None else 0.0)

    def nbest(self):
        return [
            (prefix, logaddexp(*scores))
            for prefix, scores in sorted(self.beams.items(), key=self._ranking, reverse=True)
        ]

    def log_probs(self):
        return np.concatenate(self.blocks) if self.blocks else np.empty((0, self.vocab_size or 0), dtype=np.float32)
