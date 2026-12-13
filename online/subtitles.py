"""Split a live text hypothesis at a conservative, whole-word boundary."""


def common_prefix(rows):
    words = []
    for column in zip(*rows):
        if any(word != column[0] for word in column[1:]):
            break
        words.append(column[0])
    return words


class PartialTranscript:
    def __init__(self, confirm_blocks=2):
        if confirm_blocks < 1:
            raise ValueError("confirm_blocks must be >= 1")
        self.confirm_blocks = int(confirm_blocks)
        self.text = None
        self.consensus = []
        self.history = []
        self.stable = []

    def update(self, candidates):
        best = candidates[0]
        words = best.split()
        # The last visible word may still acquire more SentencePiece tokens.
        current = common_prefix([candidate.split()[:-1] for candidate in candidates])
        self.history.append(current)
        if len(self.history) > self.confirm_blocks:
            self.history.pop(0)
        if self.confirm_blocks == 1:
            confirmed = current
        elif len(self.history) < self.confirm_blocks:
            confirmed = []
        else:
            confirmed = common_prefix(self.history)
        retained = common_prefix([self.stable, words[:-1]])
        stable = confirmed if len(confirmed) >= len(retained) else retained
        revoked = len(self.stable) - len(common_prefix([self.stable, stable]))
        event = {
            "text": best,
            "changed": best != self.text,
            "stable_text": " ".join(stable),
            "unstable_text": " ".join(words[len(stable):]),
            "stable_revoked_words": revoked,
        }
        self.text, self.consensus, self.stable = best, current, stable
        return event
