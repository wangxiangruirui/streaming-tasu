"""Small, CPU-only checks for the archived recipes and diagnostics."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import report
import score
import verify


class ReproductionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_restore_exact_or_do_not_publish(self):
        original = b'{"key":"a","audio_transform":{"type":"proven_trailing_trim"}}\n'
        current = original.replace(b'}}', b',"verification":"observed_length_rule"}}')
        names = verify.MANIFESTS
        for name in names:
            (self.root / name).write_bytes(current)
        hashes = dict.fromkeys(names, hashlib.sha256(original).hexdigest())
        dest = self.root / "restored"
        with patch.dict(verify.LOCK, manifests=hashes):
            last = self.root / names[-1]
            for bad in (current.replace(b'"a"', b'"b"'), current.replace(b"observed_length_rule", b"pcm_prefix_sha256")):
                last.write_bytes(bad)
                with self.assertRaises(ValueError):
                    verify.restore(self.root, dest)
                self.assertFalse(dest.exists())
            last.write_bytes(current)
            verify.restore(self.root, dest)
            self.assertEqual(last.read_bytes(), current)
            self.assertEqual((dest / names[-1]).read_bytes(), original)
            with self.assertRaises(FileExistsError):
                verify.restore(self.root, dest)

    def test_delayed_snapshot_and_checksum(self):
        weights = self.root / "weights.pt"
        weights.write_bytes(b"example")
        meta = dict(experiment="V4-MFA", epochs=2, world=4, batch=4, accum=6, seed=42, warmup=200,
                    manifest=verify.LOCK["manifests"]["train.jsonl"], mfa_delay_ms=60,
                    progress=dict(step=5860, sentences=562480), files={"weights.pt": verify.sha256(weights)})
        (self.root / "snapshot.json").write_text(json.dumps(meta))
        self.assertEqual(verify.snapshot("d60", self.root), meta["files"]["weights.pt"])
        for arm in ("full", "d0", "d120"):
            with self.assertRaises(ValueError):
                verify.snapshot(arm, self.root)
        with self.assertRaises(ValueError):
            verify.snapshot("d60", self.root, archived=True)
        weights.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify.snapshot("d60", self.root)

    def test_strict_prefix_and_common_reference_positions(self):
        rows = [dict(id="a", counts={"C": 1, "S": 3})]
        words = [dict(id="a", op="S", ref="FATHERS", hyp=h) for h in ("FATHER", "F", "FATHERX")]
        words.append(dict(id="a", op="C", ref_index=3, ref="CAT", end_ms=300, last_chunk=2, visible_ms=143))
        path = self.root / "words.jsonl"
        path.write_text("".join(json.dumps(w) + "\n" for w in words))
        prefix, now = report.word_stats(self.root, rows, True)
        self.assertEqual(prefix, 1)
        prior = {("a", 3): ("CAT", 300, 1, 100), ("b", 3): ("CAT", 300, 4, 50)}
        self.assertEqual(report.paired_words(now, prior),
                         {"n": 1, "chunk_delta": {1: 1}, "mean_visible_delta_ms": 43})
        prior["a", 3] = ("CAT", 301, 1, 100)
        with self.assertRaises(ValueError):
            report.paired_words(now, prior)
        with self.assertRaises(ValueError):
            report.word_stats(self.root, [], False)

    def test_failed_sentence_retained_in_pooled_wer(self):
        rows = [dict(N=9, counts={"C": 9}, errors=[]), dict(N=1, counts={"D": 1}, errors=["limit"])]
        result = report.totals(rows)
        self.assertEqual((result["failures"], result["reference_words"], result["wer_percent"]), (1, 10, 10))

    def test_scorer_rejects_duplicate_ids_and_keeps_empty_hypotheses(self):
        path = self.root / "hyp.tsv"
        path.write_text("one\t\ntwo\tword\n")
        self.assertEqual(score.read_transcripts(path), {"one": "", "two": "word"})
        path.write_text("one\tword\none\tword\n")
        with self.assertRaises(ValueError):
            score.read_transcripts(path)


if __name__ == "__main__":
    unittest.main()
