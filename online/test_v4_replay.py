"""CPU regression tests for run_v4_replay (FULL/OFF decoding, demo output, eval_v4 integration)."""
import contextlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ONLINE = Path(__file__).resolve().parent
PHASE_B = ONLINE.parent / "phase-b"
for p in (ONLINE, PHASE_B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_v4 as ev
from npu_fast_qwen import FastQwenEngine
import run_v4_replay as rep
from test_v4_model import build_tiny_interleaved
from test_v4_session import Acoustic, Script, ToyModel
import v4_model as vm
import v4_session as vs


class TestV4Replay(unittest.TestCase):
    def test_dynamic_wait_cli(self):
        args = ["--manifest", "unused", "--output", "unused"]
        self.assertFalse(rep.parse_args(args).dynamic_wait)
        self.assertTrue(rep.parse_args(args + ["--dynamic-wait"]).dynamic_wait)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            rep.parse_args(args + ["--wait-bias", "0.5", "--dynamic-wait"])
        for mode in ("FULL", "OFF"):
            with self.assertRaisesRegex(ValueError, "--dynamic-wait"):
                rep.main(args + ["--mode", mode, "--dynamic-wait"])

    def test_parse_packet_sizes_and_psd_drop_blank(self):
        self.assertEqual(rep.parse_packet_sizes("320"), 320)
        self.assertEqual(rep.parse_packet_sizes("79, 321"), [79, 321])
        with self.assertRaises(ValueError):
            rep.parse_packet_sizes("0")
        probs = torch.tensor([
            [0.95, 0.05, 0.0],  # high-conf blank -> dropped
            [0.60, 0.40, 0.0],  # low-conf blank -> kept
            [0.05, 0.90, 0.05], # non-blank 1 -> merged
            [0.05, 0.85, 0.10], # non-blank 1 -> merged
            [0.98, 0.02, 0.0],  # high-conf blank -> dropped
        ])
        out = rep.psd_drop_blank(probs, blank_id=0, blank_threshold=0.90)
        self.assertEqual(out.shape, (2, 3))
        torch.testing.assert_close(out[0], probs[1])
        torch.testing.assert_close(out[1], probs[2:4].mean(dim=0))

    def test_v4_replay_checkpoint_sha_and_demo_to_eval_v4(self):
        row = {
            "key": "demo",
            "target": "WE KNOW",
            "num_samples": 24000,
            "words": [
                {"word": "WE", "start_ms": 30, "end_ms": 590},
                {"word": "KNOW", "start_ms": 1300, "end_ms": 1480},
            ],
        }
        events = list(vs.replay(
            ToyModel(), Acoustic(), np.zeros(24000), "demo", "unit-run",
            pace=False, packet_samples=320, checkpoint_sha256="abc123",
            decoder=Script(101, 105, 105, 102, 105, 106),
        ))
        self.assertTrue(all(e.get("checkpoint_sha256") == "abc123" for e in events))
        u, words = ev.score_one(row, events, mode="V4-MFA")
        self.assertEqual(u["counts"]["C"], 2)
        self.assertEqual(u["errors"], [])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rep.print_demo_trajectory(row, events)
        out = buf.getvalue()
        self.assertIn("Trajectory: demo", out)
        self.assertIn("we know", out)

    def test_decode_whole_sentence_full_and_fast_engine_score_with_eval_v4(self):
        model = build_tiny_interleaved(vm.FULL, seed=31).eval()
        # Force deterministic decode of [101, eos_id] via a stub tokenizer decode
        model.tokenizer.decode = lambda ids, **kw: "".join({101: "we", 102: " know"}.get(i, "x") for i in ids)

        class TinyAcoustic:
            def push(self, wave, is_final):
                if is_final:
                    return [type("B", (), {"frame_count": 5, "compressed_probs": torch.softmax(torch.ones(2, 8), dim=-1)})()]
                return []

        ev_native = rep.decode_whole_sentence(
            model, vm.FULL, np.zeros(8000), "demo", "full-run",
            acoustic_factory=lambda uid: TinyAcoustic(), pace=False, max_tokens=4, checkpoint_sha256="sha1",
        )
        self.assertEqual(ev_native["type"], "final")
        self.assertEqual(ev_native["checkpoint_sha256"], "sha1")
        row = {"key": "demo", "target": "WE", "num_samples": 8000, "words": [{"word": "WE", "start_ms": 10, "end_ms": 400}]}
        u, _ = ev.score_one(row, [ev_native], mode="FULL")
        self.assertEqual(u["id"], "demo")

        # Fast engine parity on FULL mode
        model.merge_lora()
        fast = FastQwenEngine(model.llm, model.tokenizer, max_batch_size=1, max_cache_len=64, compile_graph=False)
        ev_fast = rep.decode_whole_sentence(
            model, vm.FULL, np.zeros(8000), "demo", "full-run",
            acoustic_factory=lambda uid: TinyAcoustic(), pace=False, max_tokens=4,
            checkpoint_sha256="sha1", fast_engine=fast,
        )
        self.assertEqual(ev_fast["text_ids"], ev_native["text_ids"])
        self.assertEqual(ev_fast["stop"], ev_native["stop"])
        self.assertEqual(ev_fast["requested_backend"], "fused-eager")
        self.assertEqual(ev_fast["actual_backend"], "fused-eager")
        self.assertFalse(ev_fast["backend_fallback"])

        # Strict overflow rejects silent fallback unless explicitly opted in
        ev_err = rep.decode_whole_sentence(
            model, vm.FULL, np.zeros(8000), "demo", "full-run",
            acoustic_factory=lambda uid: TinyAcoustic(), pace=False, max_tokens=60,
            checkpoint_sha256="sha1", fast_engine=fast, requested_backend="fused-eager",
            allow_backend_fallback=False,
        )
        self.assertEqual(ev_err["status"], "error")
        self.assertIn("fast_engine_cache_overflow", ev_err["error"])

        ev_fb = rep.decode_whole_sentence(
            model, vm.FULL, np.zeros(8000), "demo", "full-run",
            acoustic_factory=lambda uid: TinyAcoustic(), pace=False, max_tokens=60,
            checkpoint_sha256="sha1", fast_engine=fast, requested_backend="fused-eager",
            allow_backend_fallback=True,
        )
        self.assertTrue(ev_fb["backend_fallback"])
        self.assertEqual(ev_fb["requested_backend"], "fused-eager")
        self.assertEqual(ev_fb["actual_backend"], "native")

    def test_repeat_guard_keeps_partial_text_and_marks_failure(self):
        from unittest.mock import patch
        from types import SimpleNamespace

        model = build_tiny_interleaved(vm.FULL, seed=31).eval()
        model.tokenizer.decode = lambda ids, **kwargs: " ".join(str(i) for i in ids)
        adapter = SimpleNamespace(compress=lambda w: (torch.ones(2, 8), 5))
        def run(**kwargs):
            return rep.decode_whole_sentence(model, vm.OFF, np.zeros(8000), "demo", "run",
                                             offline_adapter=adapter, max_tokens=20, **kwargs)

        scores = torch.zeros(256)
        scores[101] = 2
        with patch.object(rep.CachedDecoder, "append", return_value=scores):
            base = run()
            self.assertEqual(base["error"], "missing_eos_token_limit")
            self.assertEqual(len(base["text_ids"]), 20)
            guarded = run(repeat_guard=True)
            self.assertNotEqual(base["config_sha256"], guarded["config_sha256"])
        fast = SimpleNamespace(compiled_step_fn=None, max_cache_len=128,
                               prefill=lambda *args, **kw: scores, _run_step=lambda *args: scores[None])
        fused = run(fast_engine=fast, repeat_guard=True)

        def beam(**kwargs):
            stop = kwargs["stopping_criteria"]
            seq = torch.full((2, 12), 101)
            seq[1, -1] = 102
            self.assertFalse(stop(seq, None).any())
            seq[1, -1] = 101
            self.assertTrue(stop(seq, None).all())
            return torch.tensor([[101] * 12 + [model.eos_id]])
        with patch.object(model.llm, "generate", side_effect=beam):
            beamed = run(num_beams=2, repeat_guard=True)
        for result in (guarded, fused, beamed):
            self.assertEqual(result["error"], "repeated_token_loop")
            self.assertFalse(result["raw_eos_hit"])
            self.assertEqual(result["text_ids"], [101] * 12)
            self.assertEqual(len(result["text"].split()), 12)
        self.assertEqual(rep.repeated_suffix_period([448, 279, 70915] * 4), 3)
        self.assertEqual(rep.repeated_suffix_period([101] * 3), 0)
        scores[101] = float("nan")
        self.assertEqual(run(fast_engine=fast)["error"], "nonfinite_logits")

    def test_synchronous_sink_time_precedes_logging(self):
        from unittest.mock import patch
        tick = [0.]
        def publish(kind, delta, text):
            tick[0] += 80.
        events = []
        with patch.object(rep, "_clock", return_value=lambda: tick[0]):
            rep.stream_v4_utterance(
                ToyModel(), Acoustic(), np.zeros(24000), "demo", "unit-run",
                publish=publish, on_event=lambda event: events.append(dict(event)),
                decoder=Script(101, 105, 105, 102, 105, 106))
        self.assertEqual([e["consumer_ms"] for e in events], [80.] * 4)
        self.assertEqual(events[0]["visible_ms"], 80.)
        self.assertEqual(events[-1]["final_ms"], 320.)

    def test_stream_v4_utterance_publishes_chunks_live_before_eof_and_writes_async(self):
        import json
        import tempfile

        seen_live = []

        def consumer(evt):
            seen_live.append((evt["type"], evt.get("chunk"), evt["text"],
                              evt.get("committed_ms"), evt.get("visible_ms"), evt.get("consumer_ms")))

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "events.jsonl"
            with rep.AsyncJsonlWriter(out_path) as writer:
                def on_evt(evt):
                    consumer(evt)
                    writer.write(evt)

                events = rep.stream_v4_utterance(
                    ToyModel(), Acoustic(), np.zeros(24000), "demo", "unit-run",
                    on_event=on_evt, pace=False, packet_samples=320, checkpoint_sha256="abc123",
                    decoder=Script(101, 105, 105, 102, 105, 106),
                    requested_backend="native", collect=True,
                )
            lines = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual([x[0] for x in seen_live], ["delta", "delta", "delta", "final"])
        # Delta events must carry ready_ms, committed_ms <= visible_ms, and non-negative consumer_ms
        for d in events[:-1]:
            self.assertIn("ready_ms", d)
            self.assertIn("committed_ms", d)
            self.assertLessEqual(d["committed_ms"], d["visible_ms"])
            self.assertGreaterEqual(d["consumer_ms"], 0.0)
        # Packet size change must change config_sha256
        ev_other_pkt = rep.stream_v4_utterance(
            ToyModel(), Acoustic(), np.zeros(24000), "demo", "unit-run",
            pace=False, packet_samples=640, checkpoint_sha256="abc123",
            decoder=Script(101, 105, 105, 102, 105, 106),
            requested_backend="native", collect=True,
        )
        self.assertNotEqual(events[0]["config_sha256"], ev_other_pkt[0]["config_sha256"])


if __name__ == "__main__":
    unittest.main()
