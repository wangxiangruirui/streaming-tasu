"""CPU parity & correctness tests for FastQwenEngine (greedy, beam search, speculative, rescore)."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from eval_online_metrics import score as score_online_metrics
from final_decoder import score_candidates_shared_prefix
from npu_fast_qwen import FastQwenEngine, banned_loop_tokens
import run_full_online_eval
from subtitles import PartialTranscript


class FastQwenEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        config = Qwen2Config(
            vocab_size=31,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            max_position_embeddings=128,
            eos_token_id=3,
            pad_token_id=0,
        )
        config._attn_implementation = "eager"
        cls.model = Qwen2ForCausalLM(config).eval()
        cls.eos = 3
        cls.wait = 4
        cls.prefix = cls.model.get_input_embeddings()(torch.tensor([11, 12, 13, 14, 15, 16])).detach()
        cls.text_ids = {"": [], "a": [6], "ab": [7, 8], "abc": [9, 10, 11, 12]}
        cls.tokenizer = SimpleNamespace(
            eos_token_id=cls.eos,
            bos_token_id=1,
            pad_token_id=0,
            encode=lambda text, **_: cls.text_ids[text],
        )

    @torch.inference_mode()
    def test_prefill_and_greedy_match_hf_exactly(self):
        engine = FastQwenEngine(self.model, self.tokenizer, max_batch_size=1, max_cache_len=64, compile_graph=False)
        ref_out = self.model.generate(
            inputs_embeds=self.prefix.unsqueeze(0),
            attention_mask=torch.ones(1, len(self.prefix), dtype=torch.long),
            do_sample=False,
            num_beams=1,
            max_new_tokens=12,
            eos_token_id=self.eos,
            pad_token_id=0,
        )[0].tolist()
        fast_seqs, stats = engine.generate(
            self.prefix,
            num_beams=1,
            max_new_tokens=12,
            eos_token_id=self.eos,
        )
        self.assertEqual(fast_seqs[0], ref_out)
        self.assertFalse(stats["used_fallback"])

    @torch.inference_mode()
    def test_beam_search_matches_hf_top1_and_scores(self):
        for num_beams in (2, 4):
            engine = FastQwenEngine(
                self.model, self.tokenizer, max_batch_size=num_beams, max_cache_len=64, compile_graph=False
            )
            ref_out = self.model.generate(
                inputs_embeds=self.prefix.unsqueeze(0),
                attention_mask=torch.ones(1, len(self.prefix), dtype=torch.long),
                do_sample=False,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                length_penalty=1.0,
                max_new_tokens=10,
                eos_token_id=self.eos,
                pad_token_id=0,
            ).tolist()
            fast_seqs, _ = engine.generate(
                self.prefix,
                num_beams=num_beams,
                max_new_tokens=10,
                eos_token_id=self.eos,
                length_penalty=1.0,
            )
            # Strip trailing pad tokens from HF beam output before comparing.
            ref_clean = [[t for t in row if t != 0] for row in ref_out]
            self.assertEqual(fast_seqs[0], ref_clean[0])
            self.assertEqual(len(fast_seqs), num_beams)

    @torch.inference_mode()
    def test_speculative_decoding_is_lossless_across_draft_cases(self):
        engine = FastQwenEngine(self.model, self.tokenizer, max_batch_size=1, max_cache_len=64, compile_graph=False)
        for enable_loop in (False, True):
            for wait_id in (None, self.wait):
                ref_seqs, _ = engine.generate(
                    self.prefix,
                    num_beams=1,
                    max_new_tokens=12,
                    eos_token_id=self.eos,
                    wait_token_id=wait_id,
                    enable_loop_guard=enable_loop,
                )
                ref = ref_seqs[0]
                stop_set = {self.eos} | ({wait_id} if wait_id is not None else set())
                ref_body = [t for t in ref if t not in stop_set]

                # 1. Exact draft -> 0 autoregressive decode steps!
                if ref_body:
                    spec_exact, st_exact = engine.generate_speculative(
                        self.prefix,
                        ref_body,
                        max_new_tokens=12,
                        eos_token_id=self.eos,
                        wait_token_id=wait_id,
                        enable_loop_guard=enable_loop,
                    )
                    self.assertEqual(spec_exact[0], ref)
                    self.assertEqual(st_exact["decode_steps"], 0)
                    if ref[-1] in stop_set:
                        self.assertTrue(st_exact["spec_full_accept"])

                # 2. Partial matching prefix + wrong tail -> lossless continuation
                if len(ref_body) >= 3:
                    mutated = list(ref_body)
                    mutated[2] = (mutated[2] + 1) % 20 + 5
                    spec_part, st_part = engine.generate_speculative(
                        self.prefix,
                        mutated,
                        max_new_tokens=12,
                        eos_token_id=self.eos,
                        wait_token_id=wait_id,
                        enable_loop_guard=enable_loop,
                    )
                    self.assertEqual(spec_part[0], ref)
                    self.assertEqual(st_part["spec_accepted_tokens"], 2)
                    self.assertFalse(st_part["spec_full_accept"])

                # 3. Completely wrong draft (diverge at k=0) -> still lossless!
                wrong = [((ref[0] + 3) % 20) + 5, 19, 20]
                spec_wrong, st_wrong = engine.generate_speculative(
                    self.prefix,
                    wrong,
                    max_new_tokens=12,
                    eos_token_id=self.eos,
                    wait_token_id=wait_id,
                    enable_loop_guard=enable_loop,
                )
                self.assertEqual(spec_wrong[0], ref)
                self.assertEqual(st_wrong["spec_accepted_tokens"], 0)

                # 4. Empty draft -> lossless fallback
                spec_empty, _ = engine.generate_speculative(
                    self.prefix,
                    [],
                    max_new_tokens=12,
                    eos_token_id=self.eos,
                    wait_token_id=wait_id,
                    enable_loop_guard=enable_loop,
                )
                self.assertEqual(spec_empty[0], ref)

    @torch.inference_mode()
    def test_shared_prefix_rescoring_matches_reference_with_kv_reuse(self):
        for wait_id in (None, self.wait):
            tok = SimpleNamespace(
                eos_token_id=self.eos,
                bos_token_id=1,
                pad_token_id=0,
                encode=lambda text, **_: self.text_ids[text],
            )
            if wait_id is not None:
                tok.tasu_wait_token_id = wait_id
            engine = FastQwenEngine(self.model, tok, max_batch_size=2, max_cache_len=64, compile_graph=False)
            # First run generate_speculative to populate prefix KV cache (including draft tokens past prefix).
            engine.generate_speculative(self.prefix, [6, 7], max_new_tokens=6, eos_token_id=self.eos, wait_token_id=wait_id)
            for cands in ([""], ["", "a", "ab", "abc"], ["abc"]):
                ref_scores, ref_lens = score_candidates_shared_prefix(
                    self.model, tok, self.prefix, cands, torch.device("cpu")
                )
                fast_scores, fast_lens = engine.score_candidates_shared_prefix(self.prefix, cands)
                self.assertEqual(fast_lens, ref_lens)
                torch.testing.assert_close(torch.tensor(fast_scores), torch.tensor(ref_scores), rtol=0, atol=2e-5)

    def test_loop_guard_and_subtitle_confirm_blocks(self):
        self.assertEqual(banned_loop_tokens([7, 7, 7], {self.eos}), {7})
        self.assertEqual(banned_loop_tokens([5, 6, 5, 6, 5, 6], {self.eos}), {5})
        self.assertEqual(banned_loop_tokens([5, 6, 7, 5, 6, 7, 5, 6], {self.eos}), {7})

        pt1 = PartialTranscript(confirm_blocks=1)
        ev = pt1.update(["hello world foo", "hello world bar"])
        self.assertEqual(ev["stable_text"], "hello world")

    def test_eval_online_metrics_reports_stable_and_preview_word_latency(self):
        events = [
            {
                "id": "utt1", "type": "partial", "segment": 0, "revision": 1,
                "replay_paced": True, "audio_samples": 16000, "received_audio_samples": 16000,
                "ready_audio_samples": 16000, "elapsed_ms": 1100.0,
                "text": "hello", "stable_text": "", "stable_revoked_words": 0,
            },
            {
                "id": "utt1", "type": "partial", "segment": 0, "revision": 2,
                "replay_paced": True, "audio_samples": 32000, "received_audio_samples": 32000,
                "ready_audio_samples": 32000, "elapsed_ms": 2150.0,
                "text": "hello world", "stable_text": "hello", "stable_revoked_words": 0,
            },
            {
                "id": "utt1", "type": "final", "segment": 0, "revision": 3,
                "reason": "audio_eos", "replay_paced": True,
                "audio_samples": 32000, "received_audio_samples": 32000,
                "audio_eof_elapsed_ms": 2000.0, "elapsed_ms": 2350.0,
                "final_decode_ms": 220.0, "text": "hello world",
            },
        ]
        annotations = {"utt1": (32000, [("hello", 800.0), ("world", 1800.0)])}
        report = score_online_metrics(events, annotations, replay="paced")
        wl = report["word_latency"]
        self.assertEqual(wl["aligned_reference_words"], 2)
        self.assertEqual(wl["preview_matched_words"], 2)
        self.assertAlmostEqual(wl["preview_word_coverage"], 1.0)
        self.assertEqual(wl["stable_matched_words"], 1)
        self.assertAlmostEqual(wl["stable_word_coverage"], 0.5)
        # hello end=800 -> preview visible=1100 (+300), stable visible=2150 (+1350)
        # world end=1800 -> preview visible=2150 (+350)
        self.assertEqual(wl["preview_word_visible_minus_reference_end_ms"]["n"], 2)
        self.assertAlmostEqual(wl["preview_word_visible_minus_reference_end_ms"]["mean"], 325.0)
        self.assertEqual(wl["stable_word_visible_minus_reference_end_ms"]["n"], 1)
        self.assertAlmostEqual(wl["stable_word_visible_minus_reference_end_ms"]["p50"], 1350.0)
        self.assertAlmostEqual(wl["stable_word_audio_ready_minus_reference_end_ms"]["p50"], 1200.0)
        self.assertAlmostEqual(report["finalization"]["audio_eof_received_to_final_ms"]["p50"], 350.0)

    def test_full_online_eval_forwards_flags_and_fingerprints_fast_engine(self):
        ap = run_full_online_eval.build_arg_parser()
        args = ap.parse_args([
            "--run-dir", "/tmp/run",
            "--out-dir", "/tmp/out_fast",
            "--annotations", "/tmp/ann.jsonl",
            "--num-npus", "4",
            "--qwen-beams", "1",
            "--llm-engine", "fused-ge",
            "--llm-attn", "sdpa",
            "--generation-guards",
            "--agree-fast-path",
            "--scoring-mode", "shared-prefix",
            "--ctc-speculative",
            "--stable-candidates", "2",
            "--stable-confirm-blocks", "1",
            "--pace",
        ])
        cmd = run_full_online_eval.build_worker_command(
            Path("/tmp/m.jsonl"), Path("/tmp/o.jsonl"), Path("/tmp/ckpt"), Path("/tmp/rescore.json"), 2, args
        )
        for flag in (
            "--qwen-beams", "1", "--llm-engine", "fused-ge", "--llm-attn", "sdpa",
            "--dynamic-budget", "--loop-guard", "--agree-fast-path",
            "--scoring-mode", "shared-prefix", "--ctc-speculative",
            "--stable-candidates", "2", "--stable-confirm-blocks", "1", "--pace",
        ):
            self.assertIn(flag, cmd)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "best"
            ckpt.mkdir()
            (ckpt / "projector.pt").write_bytes(b"proj")
            rescore = root / "rescore.json"
            rescore.write_text("{}", encoding="utf-8")
            acoustic = root / "acoustic.pt"
            acoustic.write_bytes(b"ac")
            tokens = root / "tokens.json"
            tokens.write_text("[]", encoding="utf-8")
            manifest = root / "m.jsonl"
            manifest.write_text("", encoding="utf-8")
            for rel in ("phase-b/eval_phase_b.py", "phase-b/blank_psd.py",
                        "phase-a/eval_streaming.py", "phase-a/sweep_rescore.py"):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# stub\n", encoding="utf-8")
            out = root / "out"
            out.mkdir()
            with mock.patch.multiple(
                run_full_online_eval,
                ROOT=root,
                ACOUSTIC=acoustic,
                TOKENS=tokens,
                SPLITS={"test-clean": (manifest, manifest)},
            ):
                cfg = run_full_online_eval.record_config(out, ckpt, rescore, args)
                self.assertEqual(cfg["schema"], 2)
                self.assertEqual(cfg["qwen_beams"], 1)
                self.assertTrue(cfg["ctc_speculative"])
                self.assertTrue(cfg["agree_fast_path"])
                self.assertTrue(cfg["dynamic_budget"])
                self.assertTrue(cfg["loop_guard"])
                self.assertEqual(cfg["scoring_mode"], "shared-prefix")
                self.assertIn(str(run_full_online_eval.ONLINE / "npu_fast_qwen.py"), cfg["input_sha256"])

                # Changing any decode flag must be rejected to protect an existing output directory.
                args_changed = ap.parse_args([
                    "--run-dir", "/tmp/run", "--annotations", "/tmp/ann.jsonl",
                    "--num-npus", "4", "--qwen-beams", "2",
                ])
                with self.assertRaises(ValueError):
                    run_full_online_eval.record_config(out, ckpt, rescore, args_changed)


if __name__ == "__main__":
    unittest.main()
