"""Verify chunk boundaries do not change the Phase A prefix-search result."""

import ast
import math
import sys
from pathlib import Path

import numpy as np

from ctc_stream import PosteriorStream


def batch_decoder(path):
    source = ast.parse(path.read_text(encoding="utf-8"))
    old_ctc = next(
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == "ctc_prefix_beam_search"
    )
    namespace = {"np": np, "math": math}
    exec(compile(ast.Module(body=[old_ctc], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["ctc_prefix_beam_search"]


def main():
    previous = Path(sys.argv[1])
    reference = batch_decoder(previous)
    rng = np.random.default_rng(725)
    for num_frames in (1, 17, 73):
        row = rng.random((num_frames, 35))
        row[::7, 0] = 1e5  # Include the high-confidence blank shortcut.
        logp = np.log(row / row.sum(axis=1, keepdims=True)).astype(np.float32)
        expected = reference(logp)
        for split in (1, 5, 11, 23):
            online = PosteriorStream()
            for i in range(0, len(logp), split):
                online.push(logp[i:i + split])
            assert online.nbest() == expected, (num_frames, split)
            np.testing.assert_array_equal(online.log_probs(), logp)

    logp = np.log(np.array([
        [.01, .001, .001, .987, .001],
        [.01, .001, .001, .987, .001],
        [.996, .001, .001, .001, .001],
        [.01, .001, .001, .987, .001],
        [.996, .001, .001, .001, .001],
        [.996, .001, .001, .001, .001],
    ], dtype=np.float32))
    online = PosteriorStream()
    online.push(logp[:1])
    online.push(logp[1:3])
    assert online.greedy == [3] and online.trailing_blank_frames == 1
    online.push(logp[3:5])
    online.push(logp[5:])
    assert online.greedy == [3, 3] and online.trailing_blank_frames == 2
    print("CTC whole-utterance vs incremental parity passed; repeated labels and blank runs passed.")


if __name__ == "__main__":
    main()
