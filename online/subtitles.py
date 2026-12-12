"""Split a live text hypothesis at a conservative, whole-word boundary."""


def common_prefix(rows):
    words = []
    for column in zip(*rows):
        if any(word != column[0] for word in column[1:]):
            break
        words.append(column[0])
    return words


class PartialTranscript:
    def __init__(self):
        self.text = None
        self.consensus = []
        self.stable = []

    def update(self, candidates):
        best = candidates[0]
        words = best.split()
        # The last visible word may still acquire more SentencePiece tokens.
        current = common_prefix([candidate.split()[:-1] for candidate in candidates])
        confirmed = common_prefix([self.consensus, current])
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
