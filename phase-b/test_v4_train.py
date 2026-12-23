"""CPU regression tests for token-normalized gradients, updates, snapshots and exact resume."""
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

PHASE_B = Path(__file__).resolve().parent
if str(PHASE_B) not in sys.path:
    sys.path.insert(0, str(PHASE_B))

from test_v4_model import build_tiny_interleaved
import v4_model as vm
import v4_train as vt


def _make_manifest(path: Path, n: int = 6):
    rows = []
    for i in range(n):
        rows.append({
            "key": f"100-200-{i:04d}",
            "subset": "train-clean-100",
            "path": f"synth:{i}",
            "num_samples": 16000 + i * 2000,
            "target": "we know",
            "timing_valid": True,
        })
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def _mock_batch_builder(rows, raw, frontend, encoder):
    batch = []
    for r in rows:
        idx = int(r["path"].split(":")[1])
        g = torch.Generator().manual_seed(1000 + idx)
        # Vary block counts and token lengths across utterances to exercise token normalization.
        n_blocks = 2 + (idx % 3)
        blocks = [torch.softmax(torch.randn((1 + (idx + b) % 2, 8), generator=g), dim=-1) for b in range(n_blocks)]
        groups = [[] if b == 1 else [101 + (idx + b) % 3] for b in range(n_blocks)]
        batch.append((blocks, groups))
    return batch


class TestV4Train(unittest.TestCase):
    def test_token_normalized_gradient_matches_single_large_batch(self):
        m1 = build_tiny_interleaved(vm.V4, seed=5)
        m2 = build_tiny_interleaved(vm.V4, seed=5)
        rows = [{"path": f"synth:{i}"} for i in range(4)]
        full_batch = _mock_batch_builder(rows, m1, None, None)

        # Single batch of 4
        m1.zero_grad(set_to_none=True)
        loss1, stats1 = m1(full_batch)
        loss1.backward()
        tokens1 = int(stats1[3:].sum().item())
        vt.normalize_gradients(m1, tokens1, world=1)

        # Two microbatches of 2 (different total token counts!)
        m2.zero_grad(set_to_none=True)
        total_tokens = 0
        for part in (full_batch[:2], full_batch[2:]):
            loss2, stats2 = m2(part)
            loss2.backward()
            total_tokens += int(stats2[3:].sum().item())
        self.assertEqual(total_tokens, tokens1)
        vt.normalize_gradients(m2, total_tokens, world=1)

        for (n1, p1), (n2, p2) in zip(m1.trainable().items(), m2.trainable().items(), strict=True):
            self.assertEqual(n1, n2)
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-5)

    def test_step_updates_snapshot_reload_and_exact_resume_equivalence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "train.jsonl"
            _make_manifest(manifest, n=6)
            identity = {"protocol": vm.PROTOCOL, "experiment": vm.V4, "unit": "tiny"}

            def make_args(run_id, stop_after=0, resume=None, check_reload=False):
                return SimpleNamespace(
                    manifest=manifest,
                    run_id=run_id,
                    epochs=2,
                    batch_size=2,
                    accum=1,
                    warmup=1,
                    interval=1,
                    stop_after=stop_after,
                    resume=resume,
                    check_reload=check_reload,
                    seed=42,
                    lr_projector=5e-4,
                    lr_lora=1e-3,
                    lr_control=1e-3,
                )

            # 1) Continuous 3-step run
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            m_cont = build_tiny_interleaved(vm.V4, seed=19)
            w_cont = root / "cont"
            w_cont.mkdir()
            vt.train(make_args("run-a", stop_after=3), m_cont, None, None, w_cont, identity, 0, 1,
                     batch_builder=_mock_batch_builder)

            # 2) Interrupted at step 1 (with check_reload=True), then resumed to step 3
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            m_res = build_tiny_interleaved(vm.V4, seed=19)
            w_res = root / "res"
            w_res.mkdir()
            snap1 = vt.train(make_args("run-a", stop_after=1, check_reload=True), m_res, None, None,
                             w_res, identity, 0, 1, batch_builder=_mock_batch_builder)
            self.assertEqual(snap1.name, "step-00000001")

            # Rebuild with the same frozen base Qwen weights, scramble all trainable weights, then resume!
            m_res2 = build_tiny_interleaved(vm.V4, seed=19)
            with torch.no_grad():
                for p in m_res2.trainable().values():
                    p.normal_(0.0, 2.0)
            vt.train(make_args("run-a", stop_after=3, resume=snap1), m_res2, None, None,
                     w_res, identity, 0, 1, batch_builder=_mock_batch_builder)

            # Every trainable parameter must match bit-identically!
            for k, p_cont in m_cont.trainable().items():
                torch.testing.assert_close(m_res2.trainable()[k], p_cont, rtol=0, atol=0)

            # Updates log must match step-for-step!
            u_cont = [json.loads(l) for l in (w_cont / "updates.jsonl").read_text().splitlines()]
            u_res = [json.loads(l) for l in (w_res / "updates.jsonl").read_text().splitlines()]
            self.assertEqual(len(u_cont), 3)
            self.assertEqual(len(u_res), 3)
            for a, b in zip(u_cont, u_res, strict=True):
                self.assertAlmostEqual(a["loss"], b["loss"], places=6)
                self.assertEqual(a["tokens"], b["tokens"])
                self.assertEqual(a["samples"], b["samples"])

            # 3) Checksum & cross-run resume rejection
            with self.assertRaisesRegex(ValueError, "same run directory"):
                vt.train(make_args("run-a", stop_after=3, resume=snap1), m_res2, None, None,
                         w_cont, identity, 0, 1, batch_builder=_mock_batch_builder)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                vt.load_snapshot(snap1, m_res2, dict(identity, unit="other"))
            different_delay = make_args("run-a", stop_after=3, resume=snap1)
            different_delay.mfa_delay_ms = 60
            with self.assertRaisesRegex(ValueError, "not a continuation"):
                vt.train(different_delay, m_res2, None, None, w_res, identity, 0, 1,
                         batch_builder=_mock_batch_builder)
            # Corrupt weights.pt
            bad_snap = w_res / "checkpoints/step-00000001/weights.pt"
            orig = bad_snap.read_bytes()
            bad_snap.write_bytes(orig + b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                vt.load_snapshot(snap1, m_res2, identity)
            bad_snap.write_bytes(orig)

    def test_full_arm_training_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "train.jsonl"
            _make_manifest(manifest, n=4)
            m = build_tiny_interleaved(vm.FULL, seed=21)
            args = SimpleNamespace(
                manifest=manifest, run_id="full-smoke", epochs=1, batch_size=2, accum=1,
                warmup=1, interval=2, stop_after=2, resume=None, check_reload=True, seed=42,
                lr_projector=5e-4, lr_lora=1e-3, lr_control=1e-3,
            )
            dest = vt.train(args, m, None, None, root, {"protocol": vm.PROTOCOL, "experiment": vm.FULL},
                            0, 1, batch_builder=_mock_batch_builder)
            self.assertTrue((dest / "snapshot.json").is_file())

    def test_compare_logits_exercises_append_token_and_enforces_hard_gates(self):
        sys.path.insert(0, str(PHASE_B.parent / "online"))
        import v4_checks as vc
        from npu_fast_qwen import FastQwenEngine

        m = build_tiny_interleaved(vm.V4, seed=29).eval()
        m.merge_lora()
        fast = FastQwenEngine(m.llm, m.tokenizer, max_batch_size=1, max_cache_len=128, compile_graph=False)
        blocks = [torch.softmax(torch.randn(2, 8), dim=-1), torch.softmax(torch.randn(1, 8), dim=-1)]
        groups = [[101, 102], [103]]
        x = m.examples([(blocks, groups)])[0]
        cache = vc.compare_logits(m, x, fast_engine=fast)
        # Ordinary text tokens must go through FastQwenStream.append_token (_run_step)
        self.assertEqual(cache["fast"]["append_token_steps"], 3)
        self.assertEqual(cache["fast"]["wait_decision_disagreements"], 0)
        self.assertEqual(cache["fast"]["eos_decision_disagreements"], 0)
        self.assertLess(cache["fast"]["max_abs_delta"], 1e-3)
        gate_ok = vc.evaluate_cache_gates(cache)
        self.assertTrue(gate_ok["passed"], gate_ok)

        # Violating any gate must fail loudly
        bad_cache = dict(cache, fast=dict(cache["fast"], confident_wait_disagreements=1))
        gate_bad = vc.evaluate_cache_gates(bad_cache)
        self.assertFalse(gate_bad["passed"])
        self.assertTrue(any("confident_wait_disagreements" in f for f in gate_bad["failures"]))

        bad_ge = dict(cache, fast=dict(cache["fast"], ge_vs_eager_max_abs_delta=1.5))
        gate_ge = vc.evaluate_cache_gates(bad_ge)
        self.assertFalse(gate_ge["passed"])
        self.assertTrue(any("ge_vs_eager_max_abs_delta" in f for f in gate_ge["failures"]))

        bad_free = {"paths": {"fast": {"status": "ok", "final_text_match": False,
                                       "block_text_id_mismatches": 1, "block_mismatch_rate": 0.5,
                                       "first_mismatch_chunk": 2}}}
        gate_free = vc.evaluate_cache_gates(cache, bad_free)
        self.assertFalse(gate_free["passed"])
        self.assertTrue(any("final_text_match" in f for f in gate_free["failures"]))

    def test_nonfinite_and_empty_checks_fail_closed(self):
        import v4_checks as vc
        stats = dict(compared=1, max_abs_delta=0.0, mean_abs_delta=0.0,
                     masked_top1_disagreement_rate=0.0, eos_decision_disagreements=0)
        for value in (float("nan"), float("inf"), float("-inf")):
            for key in ("max_abs_delta", "mean_abs_delta", "masked_top1_disagreement_rate",
                        "ge_vs_eager_max_abs_delta"):
                report = {"fast": dict(stats, **{key: value})}
                self.assertFalse(vc.evaluate_cache_gates(report)["passed"])
            self.assertFalse(vc.evaluate_cache_gates({"fast": stats}, thresholds={"tie_margin": value})["passed"])
            free = {"paths": {"fast": dict(final_text_match=True, block_text_id_mismatches=0,
                                            block_mismatch_rate=value)}}
            self.assertFalse(vc.evaluate_cache_gates({"fast": stats}, free)["passed"])
        self.assertFalse(vc.evaluate_cache_gates({})["passed"])
        self.assertFalse(vc.evaluate_cache_gates({"native": dict(stats, compared=0)})["passed"])

    def test_precheck_failure_blocks_training(self):
        from unittest.mock import patch
        import run_v4_train as cli

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "train.jsonl"
            _make_manifest(manifest, n=2)
            (root / "run" / "checks").mkdir(parents=True)
            args = ["--manifest", str(manifest), "--run-root", td, "--run-id", "run",
                    "--device", "cpu", "--pre-check", "--max-logit-delta", "0.25"]
            report = {"id": "unit", "cache": {}, "gate": {"passed": False, "failures": ["drift"]}}
            with patch.object(cli, "compute_identity", return_value=({}, {})), \
                    patch.object(cli, "StreamingFeatureExtractor"), patch.object(cli, "load_acoustic"), \
                    patch.object(cli, "build_model", return_value=build_tiny_interleaved(vm.V4)), \
                    patch.object(cli, "write_run_manifest"), patch.object(cli, "train") as train, \
                    patch.object(cli, "check_real", return_value=report) as check:
                self.assertEqual(cli.main(args), 1)
                train.assert_not_called()
                self.assertEqual(check.call_args.kwargs["thresholds"]["max_native_logit_delta"], 0.25)
            saved = json.loads((root / "run/checks/pre_check.json").read_text())
            self.assertFalse(saved["gate"]["passed"])
            for invalid in (["--check-count", "0"], ["--check-only", "--resume", td]):
                with self.assertRaises(SystemExit):
                    cli.parse_args(args + invalid)

    def test_manifest_refuses_overwrite_and_records_resume_non_destructively(self):
        import v4_manifest as vman

        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "run-x"
            manifest = Path(td) / "train.jsonl"
            _make_manifest(manifest, n=2)
            m = build_tiny_interleaved(vm.V4, seed=33)
            args = SimpleNamespace(
                manifest=manifest, run_id="run-x", epochs=1, batch_size=2, accum=1,
                warmup=0, interval=1, stop_after=0, resume=None, check_only=False, seed=42,
                lr_projector=5e-5, lr_lora=1e-4, lr_control=1e-4,
            )
            p1 = vman.write_run_manifest(work, "run-x", vm.V4, args, {"protocol": vm.PROTOCOL}, {}, m, 1, ["prog"])
            orig_manifest = p1.read_text(encoding="utf-8")
            orig_cfg = (work / "config.yaml").read_text(encoding="utf-8")
            # Re-using the same run_id without --resume must fail instead of overwriting!
            with self.assertRaises(FileExistsError):
                vman.write_run_manifest(work, "run-x", vm.V4, args, {"protocol": vm.PROTOCOL}, {}, m, 1, ["prog"])
            check = SimpleNamespace(**dict(vars(args), check_only=True))
            with self.assertRaises(FileExistsError):
                vman.write_run_manifest(work, "run-x", vm.V4, check, {}, {}, m, 1, ["check"])
            self.assertEqual(p1.read_text(encoding="utf-8"), orig_manifest)
            self.assertEqual((work / "config.yaml").read_text(encoding="utf-8"), orig_cfg)
            # Verified resume writes attempt-001.json without mutating original manifest.json/config.yaml
            args_res = SimpleNamespace(**vars(args))
            args_res.resume = work / "checkpoints/step-00000001"
            p_res = vman.write_run_manifest(work, "run-x", vm.V4, args_res, {"protocol": vm.PROTOCOL}, {}, m, 1, ["prog"])
            self.assertEqual(p_res.name, "attempt-001.json")
            self.assertEqual(p1.read_text(encoding="utf-8"), orig_manifest)
            self.assertEqual((work / "config.yaml").read_text(encoding="utf-8"), orig_cfg)


if __name__ == "__main__":
    unittest.main()
