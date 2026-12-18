"""CPU-only alignment contract tests. No weights or access to evaluation audio."""
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import v4_data as data


class CharacterTokenizer:
    def __init__(self):
        self.calls = 0

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        self.calls += 1
        return dict(input_ids=list(map(ord, text)), offset_mapping=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def fixture(text, words, n=24960):
    return dict(key="11-22-0001", subset="train-clean-100", path="example.ark:123", target=text,
                num_samples=n, words=[dict(word=t, start_ms=a, end_ms=b) for t, a, b in words])


class TestV4Data(unittest.TestCase):
    def test_real_mfa_words(self):
        tok = CharacterTokenizer()
        sizes = {"5808-48608-0028": (266, 54), "8422-283572-0028": (274, 33),
                 "5979-42002-0008": (255, 33), "26-496-0017": (255, 31)}
        for row in data._pilot_rows():
            expected_frames, expected_words = sizes.pop(row["key"])
            n = row["num_samples"]
            plan = data.make_plan(row, tok, data.planned_lengths(n), n)
            blocks = plan.block_plans
            self.assertEqual(sum(b.frame_count for b in blocks), expected_frames)
            self.assertEqual(blocks[-1].word_span[1], expected_words)
            self.assertEqual(blocks[-1].core_end_sample, n)
            self.assertEqual(blocks[-1].ready_sample, n)
            self.assertEqual(tok.decode([t for b in blocks for t in b.delta_ids]), row["target"].lower())
            if row["key"] == "8422-283572-0028":
                self.assertEqual([tok.decode(b.delta_ids) for b in blocks[8:12]],
                                 [" so i", "", " supposed", " said mother"])
                self.assertEqual(blocks[9].word_span, (6, 6))
                self.assertEqual(blocks[10].word_span, (6, 7))
        self.assertFalse(sizes)
        self.assertEqual(tok.calls, 4)

    def test_boundary_equality_and_one_sample_after(self):
        items = [dict(end_sample=10560), dict(end_sample=10561), dict(end_sample=24000)]
        self.assertEqual(data.assign_words([11, 11, 3], 24000, items), [[w] for w in items])
        r = fixture("Very very GOOD!", [("VERY", 10, 660), ("VERY", 660, 810), ("GOOD!", 900, 1510)])
        r["words"][1]["timing_method"] = "phone_split"
        tok = CharacterTokenizer()
        plan = data.make_plan(r, tok, [11, 11, 4], r["num_samples"])
        self.assertEqual(plan.words[1]["timing_method"], "phone_split")
        self.assertEqual([tok.decode(b.delta_ids) for b in plan.block_plans], ["very", " very", " good!"])
        self.assertEqual([b.ready_sample for b in plan.block_plans], [11440, 22000, 24960])
        self.assertEqual([b.core_end_sample for b in plan.block_plans], [10560, 21120, 24960])
        self.assertEqual([b.frame_start for b in plan.block_plans], [0, 11, 22])

    def test_mfa_delay_preserves_word_times_and_clips_last_block(self):
        row = fixture("one two end", [("one", 5, 600), ("two", 601, 660), ("end", 1350, 1560)])
        for delay, expected in [(0, [1, 1, 3]), (60, [1, 2, 3]), (120, [2, 2, 3])]:
            tok = CharacterTokenizer()
            p = data.make_plan(row, tok, [11, 11, 4], 24960, mfa_delay_ms=delay)
            self.assertEqual([w["mfa_chunk"] for w in p.words], [1, 1, 3])
            self.assertEqual([w["emit_chunk"] for w in p.words], expected)
            self.assertEqual([w["end_ms"] for w in p.words], [600, 660, 1560])
            self.assertEqual(tok.decode([t for b in p.block_plans for t in b.delta_ids]), "one two end")
        with self.assertRaises(ValueError):
            data.make_plan(row, tok, [11, 11, 4], 24960, mfa_delay_ms=-1)

    def test_first_two_empty_and_long_word(self):
        r = fixture("  we’re  ALL-RIGHT. ", [("we're", 20, 1340), ("all-right.", 1380, 1540)])
        p = data.make_plan(r, CharacterTokenizer(), [11, 11, 4], 24960)
        self.assertEqual(p.normalized_text, "we're all right.")
        self.assertEqual([b.word_span for b in p.block_plans], [(0, 0), (0, 0), (0, 2)])
        self.assertEqual(p.words[1]["text_start"], 6)

    def test_multiword_token_moves_whole_word(self):
        class CrossWord:
            def __call__(self, text, **opts):
                return dict(input_ids=[5, 6, 7], offset_mapping=[(0, 2), (2, 6), (6, 9)])

            def decode(self, ids, **opts):
                return "".join({5: "go", 6: "od l", 7: "uck"}[i] for i in ids)

        r = fixture("good luck", [("good", 20, 660), ("luck", 720, 970)], n=16000)
        p = data.make_plan(r, CrossWord(), [11, 6], 16000)
        self.assertEqual([b.delta_ids for b in p.block_plans], [[], [5, 6, 7]])
        self.assertEqual((p.words[0]["mfa_chunk"], p.words[0]["emit_chunk"]), (1, 2))
        self.assertEqual(p.cross_word_tokens, [1])

    def test_no_clipping_and_invalid_examples(self):
        self.assertGreater(sum(data.planned_lengths(800000)), 500)
        for lengths, n in [([], 0), ([0], 1000), ([11, 2], 10560), ([1, 11], 16000), ([12], 16000)]:
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                data.boundaries(lengths, n)
        for row in [fixture("word", [("word", 0, 300)], 24959),
                    fixture("word", [("word", 0, 1561)]),
                    fixture("one two", [("one", 0, 600), ("two", 500, 830)]),
                    fixture("not", [("no", 0, 700)])]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                data.make_plan(row, CharacterTokenizer(), [11, 11, 4], 24960)
        empty = data.make_plan(fixture("", []), CharacterTokenizer(), [11, 11, 4], 24960)
        self.assertTrue(all(not b.delta_ids for b in empty.block_plans))

    def test_join_archive_keys_by_id_not_order(self):
        examples = list(data._pilot_rows())
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            rows = [dict(key=f"LibriSpeech-other-naven-{r['key']}-M-180513",
                         path=str(r["num_samples"]), target=r["target"]) for r in reversed(examples)]
            manifest = path / "manifest"
            manifest.write_text("\n".join(json.dumps(item) for item in rows), encoding="utf-8")
            report = {"header_rows": {"V4-MFA": 32, "FULL": 20}}
            data.audit(SimpleNamespace(pilot=True, train_manifest=manifest, seed=42, out=path),
                       report, CharacterTokenizer(), lambda ref: range(int(ref) + int(ref == "255120")))
            written = [json.loads(s) for s in (path / "train.jsonl").read_text().splitlines()]
            self.assertEqual([r["key"] for r in written], [e["key"] for e in examples[1:]])
            self.assertEqual(written[0]["source_key"], rows[-2]["key"])
            self.assertEqual(report["training_rows"], 3)
            stats = report["splits"]["pilot"]
            self.assertEqual(stats["delta_token_histogram"][0], 14)
            self.assertEqual(sum(stats["delta_token_histogram"].values()), 73)
            self.assertEqual(stats["V4-MFA_max_train_rows_upper_bound"],
                             max(h + f + 2 * k + 34 for h, f, k in
                                 zip(map(lambda r: len(r["target"]), written), [274, 255, 255], [25, 24, 24])))
            self.assertEqual(json.loads((path / "issues.jsonl").read_text())["key"], examples[0]["key"])
            with self.assertRaisesRegex(ValueError, "overlapping"):
                data._manifest(manifest, {examples[0]["key"]})

    def test_indexed_training_access_and_split_guard(self):
        rows = [dict(r, timing_valid=True) for r in data._pilot_rows()]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "train.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            index = data.IndexedManifest(path)
            self.assertEqual(len(index), 4)
            self.assertEqual(index.keys, [r["key"] for r in rows])
            self.assertEqual(index[-1], rows[-1])
            worker = pickle.loads(pickle.dumps(index))
            self.assertEqual(worker[:2], rows[:2])
            self.assertEqual(index[2], rows[2])
            worker.close()
            index.close()
            for bad in (dict(rows[0], subset="test-other"), dict(rows[0], timing_valid=False)):
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "training subset"):
                    data.IndexedManifest(path)

    def test_full_export_stream(self):
        header = dict(subset="train-clean-100", time_unit="ms", time_origin="start_of_audio_file",
                      interval_convention="[start_ms,end_ms)")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mock.json"
            row = json.dumps(dict(utterance_id="11-22-0001", subset=header["subset"]))
            path.write_text(json.dumps(header)[:-1] + ',"utterances":[\n' + row + ',\n' + row +
                            '\n]}\n', encoding="utf-8")
            self.assertEqual(list(data._aligned(path, header["subset"])), [json.loads(row)] * 2)
            with self.assertRaisesRegex(ValueError, "header"):
                list(data._aligned(path, "dev-other"))

    def test_stratified_sample_deterministic_and_balanced(self):
        rows = [{"key": f"1-1-{i:04d}", "num_samples": 10000 + i * 500} for i in range(40)]
        a = data.stratified_sample(rows, 8, seed=42, strata=4)
        b = data.stratified_sample(rows, 8, seed=42, strata=4)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 8)
        self.assertEqual(len({r["key"] for r in a}), 8)
        # Every quartile represented twice
        buckets = [(r["num_samples"] - 10000) // 5000 for r in a]
        self.assertEqual(sorted(buckets), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_apostrophe_stripped_manifest_matches_mfa(self):
        tok = CharacterTokenizer()
        row = fixture("SOLD THE DAYS YARN", [("SOLD", 10, 200), ("THE", 200, 300),
                                             ("DAY'S", 300, 660), ("YARN", 700, 1100)])
        alignment = dict(transcript="SOLD THE DAY'S YARN", words=row["words"],
                         num_samples=row["num_samples"], sample_rate=16000, channels=1)
        plan = data._check_row(row, alignment, tok, lambda ref: range(row["num_samples"]))
        self.assertTrue(row["apostrophe_normalized"])
        self.assertTrue(plan.words[2]["apostrophe_stripped"])
        self.assertEqual([tok.decode(b.delta_ids) for b in plan.block_plans], ["sold the days", " yarn", ""])
        # Real word differences still rejected
        bad = dict(row, target="SOLD THE NIGHTS YARN")
        with self.assertRaisesRegex(ValueError, "disagreement"):
            data._check_row(bad, alignment, tok, lambda ref: range(bad["num_samples"]))

    def test_parallel_workers_and_allow_missing_train_manifest(self):
        examples = list(data._pilot_rows())
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            # Drop the last pilot utterance from the training manifest -> 1 train_no_manifest_entry
            rows = [dict(key=r["key"], path=str(r["num_samples"]), target=r["target"]) for r in examples[:-1]]
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(item) for item in rows), encoding="utf-8")

            # Strict default (allow_missing_train_manifest=0) must fail
            strict_dir = root / "strict"
            strict_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "train_no_manifest_entry"):
                data.audit(
                    SimpleNamespace(pilot=True, train_manifest=manifest, seed=42, out=strict_dir,
                                    workers=1, allow_missing_train_manifest=0),
                    {"header_rows": {"V4-MFA": 32, "FULL": 20}},
                    CharacterTokenizer(),
                    lambda ref: range(int(ref)),
                )

            # Allowed (allow_missing_train_manifest=1) succeeds identically for workers=1 and workers=4
            outputs = {}
            for workers in (1, 4):
                out_dir = root / f"w{workers}"
                out_dir.mkdir()
                rep = {"header_rows": {"V4-MFA": 32, "FULL": 20}}
                data.audit(
                    SimpleNamespace(pilot=True, train_manifest=manifest, seed=42, out=out_dir,
                                    workers=workers, allow_missing_train_manifest=1),
                    rep,
                    CharacterTokenizer(),
                    lambda ref: range(int(ref)),
                )
                outputs[workers] = (
                    (out_dir / "train.jsonl").read_text(encoding="utf-8"),
                    (out_dir / "issues.jsonl").read_text(encoding="utf-8"),
                    rep["training_rows"],
                    rep["key_defects"],
                )
            self.assertEqual(outputs[1], outputs[4])
            self.assertEqual(outputs[1][2], 3)
            self.assertEqual(outputs[1][3], {"train_no_manifest_entry": 1})
            issue = json.loads(outputs[1][1].strip())
            self.assertEqual(issue["key"], examples[-1]["key"])
            self.assertEqual(issue["reason"], "no_manifest_entry")
            self.assertTrue(issue["excluded_from_training"])

    def test_proven_trailing_trim_recorded_and_non_tail_rejected(self):
        tok = CharacterTokenizer()
        # Diff in (1, 15, 16) with decoded % 16 == 0 accepted and explicitly logged
        for mfa_n, dec_n, end_ms, expect_clamp in [
            (24961, 24960, 1500, 0),
            (24975, 24960, 1500, 0),
            (24976, 24960, 1561, 1),  # last word ends at 24976 -> clamped 1ms to 1560 (24960)
        ]:
            row = fixture("hello world", [("HELLO", 10, 600), ("WORLD", 700, end_ms)], n=mfa_n)
            alignment = dict(transcript="HELLO WORLD", words=row["words"],
                             num_samples=mfa_n, sample_rate=16000, channels=1)
            plan = data._check_row(row, alignment, tok, lambda ref: range(dec_n))
            self.assertEqual(row["num_samples"], dec_n)
            self.assertEqual(row["mfa_num_samples"], mfa_n)
            self.assertEqual(row["audio_transform"]["type"], "proven_trailing_trim")
            self.assertEqual(row["audio_transform"]["start_shift_samples"], 0)
            self.assertEqual(row["audio_transform"]["trimmed_tail_samples"], mfa_n - dec_n)
            self.assertEqual(row["audio_transform"]["last_word_end_clamped_ms"], expect_clamp)
            self.assertEqual(plan.num_samples, dec_n)
            if expect_clamp:
                self.assertEqual(row["words"][-1]["end_ms"], dec_n // 16)
                self.assertEqual(row["words"][-1]["orig_end_ms"], end_ms)

        # Unobserved diff (e.g. 7), diff > 16, negative diff, or non-16-aligned decoded length MUST fail strictly
        for mfa_n, dec_n in [(24967, 24960), (24977, 24960), (24960, 24961), (24962, 24961)]:
            row = fixture("hello", [("HELLO", 10, 600)], n=mfa_n)
            alignment = dict(transcript="HELLO", words=row["words"],
                             num_samples=mfa_n, sample_rate=16000, channels=1)
            with self.assertRaisesRegex(ValueError, "untrusted audio length"):
                data._check_row(row, alignment, tok, lambda ref: range(dec_n))

        # Explicit per-utterance proof manifest rejects unlisted keys and pins prefix_sha256 when listed
        row = fixture("hello", [("HELLO", 10, 600)], n=24961)
        alignment = dict(transcript="HELLO", words=row["words"],
                         num_samples=24961, sample_rate=16000, channels=1)
        with self.assertRaisesRegex(ValueError, "untrusted audio length"):
            data._check_row(dict(row), alignment, tok, lambda ref: range(24960), trim_proofs={})
        import hashlib
        import numpy as np

        pcm = np.arange(-12480, 12480, dtype="<i2")
        pcm[:2] = [-32768, 32767]
        wave = pcm.astype(np.float32) / 32768
        digest = hashlib.sha256(pcm.tobytes()).hexdigest()
        proof = dict(mfa_num_samples=24961, decoded_num_samples=24960,
                     start_shift_samples=0, prefix_sha256=digest)
        for n in (None, 24960):
            def verify(record, samples=wave):
                checked = dict(row)
                data._check_row(checked, alignment, tok, lambda ref: samples, decoded_samples=n,
                                trim_proofs={row["key"]: record})
                return checked["audio_transform"]
            self.assertEqual(verify(proof)["prefix_sha256"], digest)
            self.assertEqual(verify(proof, pcm)["verification"], "pcm_prefix_sha256")
            for invalid in ("deadbeef", "0" * 64, None):
                with self.assertRaisesRegex(ValueError, "prefix_sha256"):
                    verify(dict(proof, prefix_sha256=invalid))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify(proof, wave[::-1])
            with self.assertRaisesRegex(ValueError, "untrusted audio length"):
                verify(dict(proof, start_shift_samples=1))


if __name__ == "__main__":
    unittest.main()
