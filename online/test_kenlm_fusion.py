"""Exercise the incremental language scoring contract without KenLM installed."""

import math
import unittest

from kenlm_fusion import KenLMFusion


PIECES = (
    "<unk>", "<s>", "</s>", "▁New", "▁Yo", "rk", "▁day", "▁night", "▁", "▁old▁town",
    "<|EN|>",
)


class State:
    word = ""


class LanguageModel:
    def __init__(self):
        self.calls = []

    def BeginSentenceWrite(self, state):
        state.word = "<s>"

    def BaseScore(self, state, word, next_state):
        self.calls.append((state.word, word))
        next_state.word = word
        return {
            ("<s>", "NEW"): -0.2,
            ("NEW", "YORK"): -0.5,
        }.get((state.word, word), -5.0)


class KenLMFusionTest(unittest.TestCase):
    def test_word_boundaries_use_completed_words_and_no_end_token(self):
        model = LanguageModel()
        fusion = KenLMFusion(model, State, PIECES, weight=0.7, word_bonus=0.4, word_case="upper")
        self.assertEqual(fusion.score((3, 10)), 0.0)
        self.assertEqual(model.calls, [])
        self.assertAlmostEqual(fusion.score((3, 10, 4)), -0.2 * math.log(10) * 0.7 + 0.4)
        self.assertAlmostEqual(fusion.score((3, 10, 4, 5)), -0.2 * math.log(10) * 0.7 + 0.4)
        expected = -0.7 * math.log(10) * 0.7 + 0.8
        self.assertAlmostEqual(fusion.score((3, 10, 4, 5, 6)), expected)
        self.assertAlmostEqual(fusion.score((3, 10, 4, 5, 7)), expected)
        self.assertEqual(model.calls, [("<s>", "NEW"), ("NEW", "YORK")])

    def test_empty_boundaries_and_word_bonus_do_not_call_kenlm(self):
        model = LanguageModel()
        fusion = KenLMFusion(model, State, PIECES, weight=0.0, word_bonus=0.5)
        self.assertEqual(fusion.score((8, 8, 9)), 0.5)
        self.assertEqual(fusion.score((8, 8, 9, 6)), 1.0)
        self.assertEqual(model.calls, [])

    def test_bounded_caches_recompute_the_same_score_after_eviction_and_reset(self):
        model = LanguageModel()
        fusion = KenLMFusion(model, State, PIECES, weight=1.0, cache_size=2, word_case="upper")
        first = (3, 4, 5, 6)
        expected = fusion.score(first)
        self.assertAlmostEqual(expected, -0.7 * math.log(10))
        fusion.score((9, 7, 6, 4, 8))
        self.assertNotIn(first, fusion.states)
        self.assertLessEqual(len(fusion.states), 2)
        self.assertLessEqual(len(fusion.transitions), 2)
        self.assertEqual(fusion.score(first), expected)
        fusion.reset()
        self.assertFalse(fusion.states)
        self.assertFalse(fusion.transitions)
        self.assertEqual(fusion.score(first), expected)
        self.assertEqual(model.calls[-2:], [("<s>", "NEW"), ("NEW", "YORK")])

    def test_case_convention_is_explicit(self):
        model = LanguageModel()
        KenLMFusion(model, State, PIECES, weight=1.0).score((3, 6))
        KenLMFusion(model, State, PIECES, weight=1.0, word_case="preserve").score((3, 6))
        self.assertEqual(model.calls, [("<s>", "new"), ("<s>", "New")])


if __name__ == "__main__":
    unittest.main()
