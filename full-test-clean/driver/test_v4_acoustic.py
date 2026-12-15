"""CPU regression tests for chunk-level acoustic posterior splitting and compression."""
from pathlib import Path
import sys
import unittest

import torch

DRIVER = Path(__file__).resolve().parent
PHASE_B = DRIVER.parents[1] / "phase-b"
for p in (DRIVER, PHASE_B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import tasu_v31_acoustic as ac


def _make_logits(token_ids, vocab=25055, peak=12.0):
    logits = torch.full((len(token_ids), vocab), -8.0, dtype=torch.float32)
    for t, tid in enumerate(token_ids):
        logits[t, tid] = peak
    return logits


class TestV4Acoustic(unittest.TestCase):
    def test_commit_lengths(self):
        self.assertEqual(ac.commit_lengths(0), [])
        self.assertEqual(ac.commit_lengths(1), [1])
        self.assertEqual(ac.commit_lengths(11), [11])
        self.assertEqual(ac.commit_lengths(25), [11, 11, 3])

    def test_posterior_blocks_logits_and_log_probs_match(self):
        # 25 frames => [11, 11, 3]; boundary repeat token 7 at frame 10->11, blank-separated 7 at 21->22.
        seq = [0, 0, 0, 5, 5, 0, 6, 6, 0, 0, 7] + [7, 0, 0, 0, 8, 8, 0, 0, 0, 9, 0] + [7, 0, 0]
        logits = _make_logits(seq)
        log_probs = logits.log_softmax(dim=-1)
        samples = 24000
        blocks_a, prev_a = ac.posterior_blocks("u1", logits, samples, final=True)
        blocks_b, prev_b = ac.posterior_blocks("u1", log_probs, samples, final=True, is_log_probs=True)
        self.assertEqual(len(blocks_a), 3)
        self.assertEqual(prev_a, 0)
        self.assertEqual(prev_b, 0)
        self.assertEqual([b.chunk for b in blocks_a], [1, 2, 3])
        self.assertEqual([b.frame_start for b in blocks_a], [0, 11, 22])
        self.assertEqual([b.frame_count for b in blocks_a], [11, 11, 3])
        self.assertEqual([b.core_end_sample for b in blocks_a], [10560, 21120, 24000])
        self.assertEqual([b.ready_sample for b in blocks_a], [11440, 22000, 24000])
        self.assertEqual([b.is_flush for b in blocks_a], [False, False, True])
        self.assertEqual([b.boundary_repeat for b in blocks_a], [False, True, False])
        for a, b in zip(blocks_a, blocks_b, strict=True):
            torch.testing.assert_close(a.probs, b.probs, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(a.compressed_probs, b.compressed_probs, rtol=1e-5, atol=1e-6)

    def test_all_blank_block_keeps_one_row(self):
        logits = _make_logits([0] * 11)
        blocks, prev = ac.posterior_blocks("sil", logits, 12000, final=True)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0].compressed_probs), 1)
        self.assertEqual(blocks[0].blank_rows, 1)
        self.assertEqual(prev, 0)

    def test_empty_and_validation_guards(self):
        empty = torch.empty((0, 25055))
        blocks, prev = ac.posterior_blocks("e", empty, 0, final=True, previous=7)
        self.assertEqual(blocks, [])
        self.assertEqual(prev, 7)
        # Non-final partial commit rejected
        with self.assertRaisesRegex(ValueError, "nonfinal"):
            ac.posterior_blocks("p", _make_logits([5] * 4), 20000, final=False)
        # Premature commit rejected
        with self.assertRaisesRegex(ValueError, "premature"):
            ac.posterior_blocks("pre", _make_logits([5] * 11), 10560, final=False)
        # Non-finite logits rejected
        bad = _make_logits([5] * 11)
        bad[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid acoustic probabilities"):
            ac.posterior_blocks("nan", bad, 12000, final=True)
        # Wrong vocab size rejected
        with self.assertRaisesRegex(ValueError, "layout"):
            ac.posterior_blocks("v", torch.zeros(11, 100), 12000, final=True)


if __name__ == "__main__":
    unittest.main()
