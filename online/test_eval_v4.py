import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import eval_v4 as ev


def example(uid="demo", parts=("we", "", " know"), paced=True):
    row = {"key": uid, "target": "WE KNOW", "num_samples": 32000, "words": [
        {"word": "WE", "start_ms": 30, "end_ms": 590},
        {"word": "KNOW", "start_ms": 1460, "end_ms": 1850}]}
    events, text = [], ""
    for i, delta in enumerate(parts):
        text += delta
        events.append(dict(id=uid, type="delta", chunk=i + 1, frames=(i + 1) * 11,
                           core_end_sample=[10560, 21120, 32000][i],
                           ready_sample=[11440, 22000, 32000][i], is_flush=i == 2,
                           received_ms=[720, 1380, 2005][i], start_ms=[730, 1400, 2010][i],
                           visible_ms=[915, 1530, 2100][i], text_ids=[101 + i] if delta else [],
                           delta_text=delta, text=text, stop="wait", status="ok", replay_paced=paced))
    events.append(dict(id=uid, type="final", audio_samples=32000, eof_received_ms=2005,
                       final_ms=2180, text=text, stop="eos", status="ok", replay_paced=paced))
    return row, events


class TestMetrics(unittest.TestCase):
    def test_hand_worked_clocks(self):
        u, w = ev.score_one(*example())
        self.assertEqual((w[0]["audio_ms"], w[0]["visible_ms"]), (125, 325))
        b = u["blocks"][0]
        self.assertEqual((b["transport"], b["queue"], b["compute_to_visible"]), (5, 10, 185))
        t = u["utterance_ms"]
        self.assertEqual((t["eof_to_final"], t["audio_end_to_final"],
                          t["last_reference_word_to_final"]), (175, 180, 330))
        s = ev.summarize([u], w)
        self.assertEqual(s["coverage"]["correct_before_eof_rate"], .5)
        self.assertEqual(s["coverage"]["correct_before_eof_opportunity_rate"], 1)
        self.assertEqual(s["empty_block_rate"], {"speech": 0, "empty": 1})
        self.assertEqual(s["word_ms"]["visible_ms"]["p50"], 287.5)
        self.assertEqual(s["pending_blocks_at_eof"]["p50"], 1)

    def test_deletion_improves_latency_only(self):
        u, w = ev.score_one(*example(parts=("", "", "know")))
        s = ev.summarize([u], w)
        self.assertEqual(s["wer"]["deletions"], 1)
        self.assertEqual(s["coverage"]["correct_commit_coverage"], .5)
        self.assertEqual(s["coverage"]["within_500ms"], .5)
        self.assertEqual(s["word_ms"]["visible_ms"]["p50"], 250)
        self.assertEqual(s["coverage"]["only_after_eof_utterance_rate"], 1)

    def test_ambiguous_repeats_follow_wenet(self):
        u, w = ev.score_one(*example(parts=("we", " we", " know")))
        self.assertEqual([x["op"] for x in w], ["C", "I", "C"])
        self.assertEqual(u["counts"]["repeated_insertions"], 1)
        self.assertEqual(w[0]["last_chunk"], 1)
        self.assertEqual(ev.align(["VERY", "VERY"], ["VERY"]), [("C", 0, 0), ("D", 1, None)])

    def test_half_word_and_early_guess(self):
        u, w = ev.score_one(*example(parts=("w", "e", " know")))
        self.assertEqual(u["counts"]["split_words"], 1)
        self.assertEqual((w[0]["first_chunk"], w[0]["last_chunk"]), (1, 2))
        self.assertEqual(w[0]["visible_ms"], 940)
        self.assertEqual(w[0]["model_wait_ms"], 660)
        u, w = ev.score_one(*example(parts=("we know", "", "")))
        self.assertEqual(w[1]["visible_ms"], -935)
        s = ev.summarize([u], w)
        self.assertEqual(s["coverage"]["early_rate"], .5)
        self.assertEqual(s["coverage"]["within_1000ms"], .5)

    def test_reference_mismatch_does_not_hide_errors(self):
        row, events = example(parts=("", "", ""))
        row["num_samples"] += 1
        u, w = ev.score_one(row, events)
        s = ev.summarize([u], w)
        self.assertEqual(s["wer"]["wer_percent"], 100)
        self.assertEqual(s["word_counts"]["reliable"], 0)
        self.assertEqual(s["alignment_failures"], {"audio_mismatch": 1})
        self.assertEqual(s["word_ms"]["visible_ms"]["n"], 0)

    def test_shorter_trace_than_audited_pcm_is_a_decode_failure(self):
        row, events = example(parts=("we", "", " know"))
        row.update(timing_valid=True, num_samples=40000)
        u, w = ev.score_one(row, events)
        self.assertIn("audio_mismatch", u["errors"])
        s = ev.summarize([u], w)
        self.assertEqual(s["decode_failures"], 1)
        self.assertEqual(s["wer"]["reference_words"], 2)

    def test_status_and_cumulative_contract(self):
        row, events = example(parts=("we", "", ""))
        events[-1].update(status="error", error="missing_eos", raw_eos_hit=False)
        u, w = ev.score_one(row, events)
        self.assertEqual(u["errors"], ["missing_eos"])
        self.assertEqual(ev.summarize([u], w)["wer"]["deletions"], 1)
        for mutation in ({"text": "different"}, {"text_ids": [202]}, {"final_ms": 2000}):
            with self.assertRaises(ValueError):
                ev.score_one(row, events[:-1] + [dict(events[-1], **mutation)])
        with self.assertRaises(ValueError):
            ev.score_one(row, events + [events[-1]])
        events[0]["text"] = "rewritten"
        with self.assertRaises(ValueError):
            ev.score_one(row, events)

    def test_full_common_and_unpaced(self):
        row, events = example()
        u, w = ev.score_one(row, [events[-1]], "FULL")
        self.assertEqual([x["visible_ms"] for x in w], [1590, 330])
        with tempfile.TemporaryDirectory() as folder:
            other = Path(folder) / "other.jsonl"
            ev.write_rows(other, ev.score_one(*example(parts=("", "", "know")))[1])
            common = ev.compare(w, [other])
            self.assertEqual(common["n"], 1)
            self.assertEqual(common["systems"]["current"]["visible_ms"]["p50"], 330)
        u, w = ev.score_one(*example(paced=False))
        s = ev.summarize([u], w)
        self.assertEqual(s["word_ms"]["visible_ms"]["n"], 0)
        self.assertEqual(s["unpaced_rtf"], 1.09)
        self.assertEqual(s["coverage"], {})

    def test_cli_merge_and_diagnostic(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            a, x = example("a")
            b, y = example("b", parts=("we", "", ""))
            ev.write_rows(root / "refs", [b, a])
            ev.write_rows(root / "x", x)
            ev.write_rows(root / "y", y)
            opts = ["--manifest", str(root / "refs"), "--output-dir", str(root / "out"),
                    "--events", str(root / "x")]
            with self.assertRaisesRegex(ValueError, "missing final"):
                ev.main(opts)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                ev.main(opts + [str(root / "x")])
            result = ev.main(opts + [str(root / "y")])
            self.assertEqual(result["wer"]["wer_percent"], 25)
            self.assertEqual((root / "out/hyp.tsv").read_text(encoding="utf-8"), "b\twe\na\twe know\n")
            opts[3] = str(root / "diagnostic")
            diag = ev.main(opts + ["--diagnostic"])
            self.assertEqual(diag["wer"]["wer_percent"], 50)
            self.assertEqual(diag["decode_failures"], 1)
            self.assertEqual((root / "diagnostic/hyp.tsv").read_text(encoding="utf-8"), "b\t\na\twe know\n")

    def test_empty_stream_and_cache_arithmetic(self):
        row, events = example()
        final = dict(events[-1], text="", audio_samples=320)
        u, _ = ev.score_one(row, [final])
        self.assertEqual(u["counts"]["D"], 2)
        for d, start, end, rows in zip(events[:-1], [32, 37, 40], [37, 40, 45], [2, 1, 2]):
            d.update(kv_before=start, kv_after=end, audio_rows=rows)
        events[-1].update(kv_before=45, kv_after=46)
        ev.score_one(row, events)
        events[1]["kv_before"] -= 1
        with self.assertRaisesRegex(ValueError, "cache offset"):
            ev.score_one(row, events)

    def test_preview_does_not_claim_commits(self):
        row, _ = example()
        partial = dict(type="partial", id="demo", text="we", stable_text="", elapsed_ms=915, replay_paced=True)
        events = [partial, dict(partial, text="we know", stable_text="we", elapsed_ms=2100),
                  dict(id="demo", type="final", reason="audio_eos", replay_paced=True,
                       elapsed_ms=3200, audio_eof_elapsed_ms=2005, audio_samples=32000,
                       text="we now", preview="we know", ctc_greedy="we")]
        u, w = ev.score_one(row, events, "CTC")
        s = ev.summarize([u], w)
        self.assertEqual(s["wer"]["wer_percent"], 0)
        self.assertEqual(s["greedy_wer"]["wer_percent"], 50)
        self.assertEqual(s["coverage"], {})
        self.assertEqual(s["word_ms"]["visible_ms"]["n"], 0)
        self.assertEqual(w[0]["preview_first_ms"], 325)
        self.assertEqual(w[0]["preview_stable_ms"], 1510)
        b, words = ev.score_one(row, events, "B-REF")
        self.assertEqual(b["counts"]["S"], 1)
        self.assertEqual(words[0]["visible_ms"], 2610)

    def test_unmeasured_and_paired_same_reference(self):
        row, events = example()
        old, records = ev.score_one(row, [dict(type="final", id="demo", text="we")], "OFF")
        report = ev.summarize([old], records)
        self.assertEqual(report["unmeasured_utterances"], 1)
        self.assertIsNone(report["unpaced_rtf"])
        self.assertEqual(report["word_ms"]["visible_ms"]["n"], 0)
        current, _ = ev.score_one(row, events)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "compare.jsonl"
            ev.write_rows(path, [old])
            comparison = ev.paired_wer([current], path, 20, 42)
            self.assertEqual(comparison["ci95"], [-50, -50])
            self.assertEqual(current["paired_error_delta"], -1)
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                ev.paired_wer([dict(current, ref_sha256="wrong")], path, 20, 42)

    def test_same_id_coverage_cannot_mix_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events"
            _, a = example("a")
            _, b = example("b")
            a[-1]["checkpoint_sha256"] = "earlier"
            b[-1]["checkpoint_sha256"] = "later"
            ev.write_rows(path, a + b)
            with self.assertRaisesRegex(ValueError, "checkpoints"):
                ev.merge([path], {"a", "b"})

    def test_selection_gates_and_test_rejection(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(folder)
            opts = ["select-dev", "--max-queue-p95-ms", "200", "--max-last-chunk-rate", "0.3",
                    "--min-before-eof-rate", "0.6", "--max-failure-rate", "0.01"]

            def candidate(name, sub, queue, corrupt=False):
                args = ["--candidate", name]
                for split in ("dev-clean", "dev-other"):
                    path = root / f"{name}-{split}"
                    m, n = ev.SPLITS[split]
                    report = dict(subset=split, mode="V4-MFA", full_split=True, utterances=m, paced_utterances=m,
                                  official_wer=dict(reference_words=n, substitutions=sub, deletions=1, insertions=2),
                                  aligned_manifest_sha256=split, run_id=name, checkpoint_sha256=split if corrupt else name,
                                  block_ms={"queue": {"p95": queue}}, last_chunk_word_rate=.2,
                                  coverage={"correct_before_eof_rate": .8}, decode_failures=0,
                                  word_ms={"visible_ms": {"p95": 400}})
                    path.write_text(json.dumps(report), encoding="utf-8")
                    args.append(str(path))
                return args

            good = candidate("A", 1700, 110)
            bad = candidate("B", 100, 350)
            mixed = candidate("C", 50, 110, corrupt=True)
            s = ev.main(opts + good + bad + mixed + ["--output", str(root / "all")])
            self.assertEqual(s["selected"], "A")
            self.assertEqual(s["candidates"]["A"]["combined_N"], 105350)
            self.assertAlmostEqual(s["candidates"]["A"]["combined_wer_percent"], 3406 * 100 / 105350)
            with self.assertRaisesRegex(SystemExit, "No eligible"):
                ev.main(opts + bad + mixed + ["--output", str(root / "fail")])
            self.assertIsNone(json.loads((root / "fail").read_text())["selected"])
            Path(good[2]).write_text('{"subset":"test-clean"}', encoding="utf-8")
            with self.assertRaises(SystemExit):
                ev.main(opts + good + ["--output", str(root / "never")])
            self.assertFalse((root / "never").exists())

            # Backend fallback or mismatched config_sha256 across dev splits must be rejected
            fb_args = candidate("FB", 100, 100)
            p_fb = Path(fb_args[2])
            d_fb = json.loads(p_fb.read_text(encoding="utf-8"))
            d_fb["backend_fallbacks"] = 1
            p_fb.write_text(json.dumps(d_fb), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "No eligible"):
                ev.main(opts + fb_args + ["--output", str(root / "fail_fb")])
            self.assertTrue(any("backend_fallbacks" in r
                                for r in json.loads((root / "fail_fb").read_text())["candidates"]["FB"]["rejected"]))

    def test_rejects_truncated_tail_frames_and_tracks_wait_chunks_and_committed_ms(self):
        # Exact P1-4 counterexample: 16000 samples => planned_lengths == [11, 6],
        # dropping trailing 6 frames while reporting frames=11 and status=ok MUST raise ValueError!
        row = {"key": "trunc", "target": "WE", "num_samples": 16000,
               "words": [{"word": "WE", "start_ms": 30, "end_ms": 590}]}
        bad_events = [
            dict(id="trunc", type="delta", chunk=1, frames=11, frame_start=0, frame_count=11,
                 core_end_sample=10560, ready_sample=11440, is_flush=False,
                 received_ms=720, start_ms=730, committed_ms=900, visible_ms=905,
                 text_ids=[101], delta_text="we", text="we", stop="wait", status="ok", replay_paced=True),
            dict(id="trunc", type="final", audio_samples=16000, frames=11, eof_received_ms=1005,
                 final_ms=1100, text="we", stop="eos", status="ok", replay_paced=True),
        ]
        with self.assertRaisesRegex(ValueError, "acoustic block plan mismatch"):
            ev.score_one(row, bad_events, mode="V4-MFA")

        # Committed after visible must raise ValueError
        row2, ev2 = example()
        ev2[0]["committed_ms"] = 920
        ev2[0]["visible_ms"] = 915
        with self.assertRaisesRegex(ValueError, "committed/visible"):
            ev.score_one(row2, ev2, mode="V4-MFA")

        # Model extra wait chunks d_j = e_j - a_j histogram
        row3, ev3 = example(parts=("", "we", " know"))
        ev3[0]["committed_ms"] = 910
        ev3[1]["committed_ms"] = 1525
        ev3[2]["committed_ms"] = 2095
        u3, w3 = ev.score_one(row3, ev3, mode="V4-MFA")
        self.assertEqual([w["wait_chunks"] for w in w3], [1, 0])
        s3 = ev.summarize([u3], w3)
        self.assertEqual(s3["model_wait_chunks"]["wait_1"], 1)
        self.assertEqual(s3["model_wait_chunks"]["exact_0"], 1)
        self.assertEqual(s3["block_ms"]["consumer_publish"]["p50"], 5.0)

    def test_paired_wer_accepts_generator_from_read_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref_sha = ev.hashlib.sha256(b"hello world").hexdigest()
            u1_path = root / "mfa_utterances.jsonl"
            u2_path = root / "full_utterances.jsonl"
            ev.write_rows(u1_path, [
                {"id": "u1", "N": 2, "ref_sha256": ref_sha, "counts": {"C": 1, "S": 1, "D": 0, "I": 0}},
                {"id": "u2", "N": 2, "ref_sha256": ref_sha, "counts": {"C": 2, "S": 0, "D": 0, "I": 0}},
            ])
            ev.write_rows(u2_path, [
                {"id": "u1", "N": 2, "ref_sha256": ref_sha, "counts": {"C": 2, "S": 0, "D": 0, "I": 0}},
                {"id": "u2", "N": 2, "ref_sha256": ref_sha, "counts": {"C": 2, "S": 0, "D": 0, "I": 0}},
            ])
            gen = ev.read_rows(u1_path)
            pw = ev.paired_wer(gen, u2_path, 1000, 42)
            self.assertEqual(pw["utterances"], 2)
            self.assertEqual(pw["valid_draws"], 1000)
            self.assertAlmostEqual(pw["delta"], 25.0)
            rows = list(ev.read_rows(u1_path))
            with self.assertRaisesRegex(ValueError, "Duplicate paired"):
                ev.paired_wer(iter(rows + [rows[-1]]), u2_path, 10, 42)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                ev.paired_wer(iter(()), u2_path, 10, 42)
            self.assertIsNotNone(pw["ci95"])


if __name__ == "__main__":
    unittest.main()
