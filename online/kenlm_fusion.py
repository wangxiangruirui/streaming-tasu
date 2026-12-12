"""Optional word-level KenLM scores for streaming CTC previews."""

import math
from collections import OrderedDict
from copy import copy
from numbers import Integral
from typing import NamedTuple


class _PrefixState(NamedTuple):
    language_state: object
    unfinished_word: str
    score: float


class KenLMFusion:
    """Return a natural-log score adjustment for a SentencePiece prefix.

    A word is scored once the next SentencePiece boundary confirms that it
    is complete. The current unfinished word and sentence end contribute no
    score. Match the language model's training corpus casing and punctuation.
    """

    def __init__(
        self, model, state_factory, pieces, *, weight,
        word_bonus=0.0, cache_size=2048, word_case="lower",
    ):
        if not math.isfinite(weight) or weight < 0 or not math.isfinite(word_bonus):
            raise ValueError("KenLM weight must be finite and nonnegative and word bonus must be finite")
        if isinstance(cache_size, bool) or not isinstance(cache_size, Integral) or cache_size < 1:
            raise ValueError("KenLM cache_size must be a positive integer")
        if word_case not in ("lower", "upper", "preserve"):
            raise ValueError("KenLM word_case must be lower, upper or preserve")

        self.model = model
        self.state_factory = state_factory
        self.word_case = word_case
        self.word_bonus = word_bonus
        self.log10_weight = weight * math.log(10)
        self.cache_size = cache_size
        self.piece_parts = tuple(
            ("",) if i < 3 or (piece.startswith("<|") and piece.endswith("|>")) else tuple(piece.split("▁"))
            for i, piece in enumerate(pieces)
        )
        sentence_start = state_factory()
        model.BeginSentenceWrite(sentence_start)
        self.initial = _PrefixState(sentence_start, "", 0.0)
        self.states = OrderedDict()
        self.transitions = OrderedDict()

    @classmethod
    def from_path(cls, path, pieces, **kwargs):
        """Load an ARPA or binary model only when the feature is enabled."""
        try:
            import kenlm
        except ImportError as exc:
            raise RuntimeError("KenLM previews require the optional kenlm Python package") from exc
        return cls(kenlm.Model(str(path)), kenlm.State, pieces, **kwargs)

    def reset(self):
        """Clear the prefix cache at the start of a new speech segment."""
        self.states.clear()
        self.transitions.clear()

    def new_session(self):
        """Share immutable model resources without sharing mutable memo tables."""
        session = copy(self)
        session.states = OrderedDict()
        session.transitions = OrderedDict()
        return session

    def _word_score(self, language_state, word):
        key = language_state, word
        transition = self.transitions.get(key)
        if transition is None:
            next_state = self.state_factory()
            score = self.model.BaseScore(language_state, word, next_state)
            transition = next_state, self.log10_weight * score
            self.transitions[key] = transition
            if len(self.transitions) > self.cache_size:
                self.transitions.popitem(last=False)
        else:
            self.transitions.move_to_end(key)
        return transition

    def _advance(self, prefix_state, token):
        language_state, pending, total = prefix_state
        parts = self.piece_parts[token]
        pending += parts[0]
        for following in parts[1:]:
            if pending:
                if self.word_case == "lower":
                    pending = pending.lower()
                elif self.word_case == "upper":
                    pending = pending.upper()
                if self.log10_weight:
                    language_state, score = self._word_score(language_state, pending)
                    total += score
                total += self.word_bonus
            pending = following
        return _PrefixState(language_state, pending, total)

    def score(self, prefix):
        """Get the additive score for these already-CTC-collapsed token IDs."""
        if not self.log10_weight and not self.word_bonus:
            return 0.0
        remaining = tuple(prefix)
        missing = []
        state = self.initial
        while remaining:
            cached = self.states.get(remaining)
            if cached is not None:
                self.states.move_to_end(remaining)
                state = cached
                break
            missing.append(remaining[-1])
            remaining = remaining[:-1]
        for token in reversed(missing):
            remaining = (*remaining, token)
            state = self._advance(state, token)
            self.states[remaining] = state
            if len(self.states) > self.cache_size:
                self.states.popitem(last=False)
        return state.score
