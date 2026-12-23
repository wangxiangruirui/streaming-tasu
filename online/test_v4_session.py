"""CPU regression cases for the public interleave-v1 contract."""
import json
from pathlib import Path
import sys
import time
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from v4_session import CachedDecoder, Session, replay


class Tokenizer:
    # Only IDs 0..104 are ordinary. Matrix rows 107..109 are unused.
    vocab_size = 105
    all_special_ids = [0, 105, 106]
    pad_token_id = 0

    def decode(self, ids, **kwargs):
        return "".join({101: "we", 102: " know", 103: " very", 104: "ly"}[i] for i in ids)


class ToyModel:
    wait_id = 105
    eos_id = 106
    tokenizer = Tokenizer()

    def prompt(self):
        return torch.zeros(32, 1)

    def boundary(self, kind):
        return torch.tensor([[-float({"chunk_end": 1, "wait": 2, "audio_end": 3}[kind])]])

    def project(self, probs):
        return probs[:, :1]

    def embed(self, ids):
        return torch.tensor(ids, dtype=torch.float32)[:, None]


class Script:
    """Select logits only on CHUNK_END, text and AUDIO_END writes."""

    def __init__(self, *sequence):
        self.ids = iter(sequence)
        self.inputs = []
        self.length = 0
        self.closed = False

    def append(self, embeds):
        assert not self.closed
        self.length += len(embeds)
        self.inputs.extend(embeds[:, 0].tolist())
        out = torch.zeros(110)
        if self.inputs[-1] not in (-2, 0):
            pred = next(self.ids)
            for i, item in enumerate(pred if isinstance(pred, tuple) else (pred,)):
                out[item] = 10 - i
        return out

    def close(self):
        self.closed = True


def block(index, rows=1, is_flush=False):
    return SimpleNamespace(chunk=index, frame_start=(index - 1) * 11,
                           frame_count=3 if is_flush else 11,
                           compressed_probs=torch.full((rows, 1), 0.5),
                           core_end_sample=min(index * 10560, 24000),
                           ready_sample=min(11440 + (index - 1) * 10560, 24000),
                           is_flush=is_flush, boundary_repeat=index > 1)


class Acoustic:
    def __init__(self):
        self.samples = self.done = 0

    def push(self, wave, is_final):
        self.samples += len(wave)
        while self.done < 2 and self.samples >= 11440 + self.done * 10560:
            self.done += 1
            yield block(self.done, rows=3 - self.done)
        if is_final and self.samples:
            yield block(3, 2, True)


class SessionTest(unittest.TestCase):
    def test_dynamic_wait_text_margin_and_flush(self):
        session = Session(ToyModel(), "a", "unit", decoder=Script(),
                          extra_config={"ctx_policy": "dynamic"})
        self.assertEqual(session.meta["policy"], "dynamic")
        self.assertNotEqual(session.meta["config_sha256"],
                            Session(ToyModel(), "a", "unit", decoder=Script()).meta["config_sha256"])

        def pick(second, wait, flush=False):
            scores = torch.zeros(110, dtype=torch.bfloat16)
            scores[101], scores[102], scores[105] = 10, second, wait
            scores[0], scores[106], scores[109] = 11, 12, 13  # pad, EOS and unused
            event = {"is_flush": flush, "masked_count": 0, "raw_top_ids": []}
            return session._choose(scores, event)

        self.assertEqual(pick(9, 9.25), 105)  # exactly 1.0, boost by 1
        self.assertEqual(pick(8, 9.25), 101)  # exclude WAIT from the margin
        self.assertEqual(pick(8, 9.75), 105)  # still boost by 0.5
        self.assertEqual(pick(9, 9.75, flush=True), 101)
        with self.assertRaises(ValueError):
            Session(ToyModel(), "a", "unit", decoder=Script(),
                    extra_config={"ctx_policy": "dynamic", "wait_bias": 0.5})

    def test_wait_bias_only_affects_non_flush_decisions(self):
        script = Script((101, 105), (101, 105), 105, 106)
        session = Session(ToyModel(), "a", "unit", decoder=script, extra_config={"wait_bias": 1.5})
        first = session.commit(block(1))
        self.assertEqual(first["text"], "")
        self.assertEqual(first["stop_scores"]["wait"], 9)
        self.assertEqual(session.commit(block(2, is_flush=True))["text"], "we")
        self.assertEqual(session.finish(16000)["status"], "ok")

    def test_hand_calculation_and_interleaved_sessions(self):
        script = Script(101, 105, 105, 102, 105, 106)
        a = Session(ToyModel(), "a", "unit", decoder=script, checkpoint_sha256="deadbeef")
        b = Session(ToyModel(), "b", "unit", decoder=Script(105, 106))
        events = [a.commit(block(1, 2))]
        self.assertEqual(b.commit(block(1))["text"], "")
        events += [a.commit(block(2)), a.commit(block(3, 2, True)), a.finish(24000)]
        self.assertEqual([e["text"] for e in events], ["we", "we", "we know", "we know"])
        self.assertTrue(all(e.get("checkpoint_sha256") == "deadbeef" for e in events))
        self.assertEqual([e["kv_before"] for e in events], [32, 37, 40, 45])
        self.assertEqual([e["kv_after"] for e in events], [37, 40, 45, 46])
        self.assertEqual([e["frames"] for e in events], [11, 22, 25, 25])
        self.assertTrue(all(e["status"] == "ok" for e in events))
        self.assertEqual(script.inputs[32:], [.5, .5, -1, 101, -2, .5, -1, -2, .5, .5, -1, 102, -2, -3])
        self.assertTrue(script.closed)
        self.assertEqual(b.finish(12000)["kv_after"], 36)
        self.assertIsNone(a.finish(24000))
        with self.assertRaises(ValueError):
            a.commit(block(4))
        json.dumps(events, allow_nan=False)

    def test_packets_and_empty_input(self):
        for packet in [13, 320, 10560, [43, 804, 960, 2500, 10000], 30000]:
            events = list(replay(ToyModel(), Acoustic(), np.zeros(24000), "a", "unit",
                                 packet_samples=packet, decoder=Script(101, 105, 105, 102, 105, 106)))
            self.assertEqual([e["text_ids"] for e in events], [[101], [], [102], [101, 102]])
            self.assertTrue(all(e["status"] == "ok" for e in events))
            if packet == 30000:
                self.assertEqual([e["batch_index"] for e in events[:-1]], [0, 1, 2])
                self.assertEqual(events[1]["encode_ms"], 0)
        empty = list(replay(ToyModel(), Acoustic(), [], "empty", "unit", decoder=Script(106)))
        self.assertEqual(len(empty), 1)
        self.assertEqual(empty[0]["kv_after"], 33)
        self.assertTrue(empty[0]["raw_eos_hit"])

    def test_reserved_ids_real_repeat_and_close_failure(self):
        s = Session(ToyModel(), "a", "unit",
                    decoder=Script((107, 103), (106, 105), 103, 105, 105))
        a, b = s.commit(block(1)), s.commit(block(2))
        self.assertEqual(a["raw_top_ids"], [107, 106])
        self.assertEqual(a["masked_count"], 2)
        self.assertEqual(b["text"], " very very")
        end = s.finish(24000)
        self.assertFalse(end["raw_eos_hit"])
        self.assertEqual(end["error"], "missing_eos")
        self.assertEqual(end["text_ids"], [103, 103])

    def test_budget_keeps_only_confirmed_text_and_failed_trace(self):
        s = Session(ToyModel(), "a", "unit", max_tokens=1,
                    decoder=Script(101, 105, 102, 104))
        self.assertEqual(s.commit(block(1))["text_ids"], [101])
        bad = s.commit(block(2))
        self.assertEqual(bad["pending_ids"], [102])
        self.assertEqual(bad["rejected_id"], 104)
        self.assertEqual(bad["text_ids"], [])
        self.assertEqual(bad["error"], "missing_wait_token_limit")
        self.assertEqual(s.finish(24000)["text"], "we")
        ooo = Session(ToyModel(), "b", "unit", decoder=Script())
        self.assertEqual(ooo.commit(block(2))["error"], "invalid_block_order_or_size")
        small = Session(ToyModel(), "b", "unit", max_cache=31, use_cache=False)
        self.assertEqual(small.finish(0)["error"], "cache_overflow")

    def test_nonfinite_logits_and_unavailable_audio_are_preserved(self):
        class Broken(Script):
            def append(self, embeds):
                out = super().append(embeds)
                out[101] = torch.nan
                return out

        s = Session(ToyModel(), "nan", "unit", decoder=Broken(101))
        event = s.commit(block(1))
        self.assertEqual(event["error"], "nonfinite_logits")
        json.dumps(event, allow_nan=False)
        events = list(replay(ToyModel(), Acoustic(), np.zeros(15), "short", "unit",
                             decoder=Script()))
        self.assertEqual(events[-1]["error"], "unavailable_acoustic_context")

    def test_real_audio_clock_is_independent_of_slow_consumer(self):
        class Slow:
            def push(self, wave, is_final):
                if not is_final:
                    time.sleep(.12)
                return []

        events = list(replay(ToyModel(), Slow(), np.zeros(640), "slow", "unit",
                             pace=True, decoder=Script(106)))
        end = events[-1]
        self.assertTrue(end["paced"])
        self.assertGreater(end["final_ms"] - end["eof_received_ms"], 50)
        self.assertEqual(end["error"], "no_acoustic_frames")


class DecoderTest(unittest.TestCase):
    @torch.inference_mode()
    def test_fast_append_offsets_wait_head_and_stream_isolation(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from npu_fast_qwen import FastQwenEngine
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase-b"))
        try:
            from wait_control import WaitOutputHead
        finally:
            sys.path.pop(0)
        torch.manual_seed(87)
        cfg = Qwen2Config(vocab_size=110, hidden_size=32, intermediate_size=48,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          attention_dropout=0., max_position_embeddings=128)
        cfg._attn_implementation = "eager"
        llm = Qwen2ForCausalLM(cfg).eval()
        llm.set_output_embeddings(WaitOutputHead(llm.lm_head, 105, torch.randn(32), {}))
        engine = FastQwenEngine(llm, Tokenizer(), max_cache_len=64, compile_graph=False)
        x = torch.randn(46, 32)
        x[35] = llm.get_input_embeddings()(torch.tensor([101]))[0]
        out = llm(inputs_embeds=x[None], use_cache=False, output_hidden_states=True)
        full = out.logits[0]
        original = llm.lm_head.base_head(out.hidden_states[-1])[0]
        self.assertFalse(torch.allclose(full[:, 105], original[:, 105]))
        d = engine.open_stream(105, max_cache=46)
        with self.assertRaises(RuntimeError):
            engine.open_stream(105)
        with self.assertRaises(ValueError):
            d.append_token(105)
        for end in [32, 35, 36, 37, 39, 40, 43, 44, 45, 46]:
            prefix = engine.k_caches[0][:, :, :d.length].clone()
            start = d.length
            scores = d.append_token(101) if end == 36 else d.append(x[start:end])
            torch.testing.assert_close(scores, full[end - 1], rtol=2e-5, atol=5e-6)
            self.assertTrue(torch.equal(prefix, engine.k_caches[0][:, :, :start]))
            self.assertEqual(d.length, end)
        with self.assertRaises(OverflowError):
            d.append(x[:1])
        d.close()
        d.close()
        with self.assertRaises(ValueError):
            engine.open_stream(104)
        second = engine.open_stream(105)
        second.append(x[:8])
        # Even poisoned unfilled slots must be invisible to multi-row append.
        for kv in engine.k_caches + engine.v_caches:
            kv[:, :, 16:] = torch.nan
        logits = engine._prefill_embeds(x[8:16], start_pos=8, logits_from=0)
        torch.testing.assert_close(logits, full[8:16], rtol=2e-5, atol=5e-6)
        second.close()

    def test_qwen_matches_full_and_replayed_prefix_without_future_rows(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(7)
        cfg = Qwen2Config(vocab_size=110, hidden_size=32, intermediate_size=48,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          attention_dropout=0., max_position_embeddings=256)
        cfg._attn_implementation = "eager"
        model = SimpleNamespace(llm=Qwen2ForCausalLM(cfg).eval())
        x = torch.randn(46, 32)
        with torch.inference_mode():
            full = model.llm(inputs_embeds=x[None], use_cache=False).logits[0]
            altered = x.clone()
            altered[37:] *= -5
            alt = model.llm(inputs_embeds=altered[None], use_cache=False).logits[0]
            torch.testing.assert_close(full[:37], alt[:37], rtol=1e-5, atol=1e-6)
            for cached in [True, False]:
                d = CachedDecoder(model, use_cache=cached, max_cache=46)
                for end in [32, 35, 36, 37, 39, 40, 43, 44, 45, 46]:
                    scores = d.append(x[d.length:end])
                    torch.testing.assert_close(scores, full[end - 1], rtol=1e-5, atol=1e-6)
                    self.assertEqual(int(scores.argmax()), int(full[end - 1].argmax()))
                    self.assertEqual(d.length, end)
                with self.assertRaises(OverflowError):
                    d.append(x[:1])
                d.close()
                self.assertIsNone(d.past)
                self.assertFalse(d.history)


if __name__ == "__main__":
    unittest.main()
