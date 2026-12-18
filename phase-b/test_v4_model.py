"""CPU regression tests for Interleaved packing, causality, control params, LoRA merge and guards."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

PHASE_B = Path(__file__).resolve().parent
ONLINE = PHASE_B.parent / "online"
for p in (PHASE_B, ONLINE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import v4_model as vm
from v4_checks import compare_logits, check_future_sequence_invariance
from v4_session import CachedDecoder
from npu_fast_qwen import FastQwenEngine


class TinyTokenizer:
    """Deterministic tokenizer exposing a 32-token V4 header and unused padded rows."""

    def __init__(self):
        self.vocab_size = 105
        self.pad_token_id = 0
        self.bos_token_id = None
        self.eos_token_id = 106
        self._vocab = {f"t{i}": i for i in range(105)}
        self._vocab["<|im_end|>"] = 106
        self._vocab["<speech>"] = 107
        self.all_special_tokens = ["<|im_end|>", "<speech>"]
        self.all_special_ids = [0, 106, 107]

    def get_vocab(self):
        return dict(self._vocab)

    def add_special_tokens(self, spec, replace_additional_special_tokens=False):
        added = 0
        for tok in spec.get("additional_special_tokens", []):
            if tok not in self._vocab:
                nxt = max(self._vocab.values()) + 1
                self._vocab[tok] = nxt
                self.all_special_tokens.append(tok)
                self.all_special_ids.append(nxt)
                added += 1
        return added

    def convert_tokens_to_ids(self, tok):
        return self._vocab[tok]

    def encode(self, text, add_special_tokens=False):
        if text in self._vocab:
            return [self._vocab[text]]
        if text == vm.HEADER:
            return list(range(1, 33))  # Exact 32 rows matching Section 11.4!
        if text == vm.BEFORE:
            return list(range(1, 13))
        if text == vm.AFTER:
            return list(range(13, 17))
        if text == "本块结束":
            return [20, 21]
        if text == "音频结束":
            return [22, 23]
        return [101]


class TinyProjector(nn.Module):
    def __init__(self, in_dim=8, out_dim=32):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.ffn = nn.Sequential(nn.Linear(in_dim, 16), nn.SiLU(), nn.Linear(16, out_dim))

    def forward(self, x):
        return self.ffn(self.norm(x))


def build_tiny_interleaved(experiment=vm.V4, seed=13):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=112,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    base = Qwen2ForCausalLM(cfg)
    base.requires_grad_(False)
    base.config.use_cache = False
    llm = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=vm.TARGETS,
        ),
    )
    proj = TinyProjector(in_dim=8, out_dim=32).float()
    tok = TinyTokenizer()
    return vm.Interleaved(llm, proj, tok, experiment)


class TestV4Model(unittest.TestCase):
    def test_section_11_4_hand_calculated_example(self):
        model = build_tiny_interleaved(vm.V4).eval()
        # 32-row header, blocks of 2, 1, 2 rows, delta_ids [101], [], [102]
        blocks = [torch.softmax(torch.randn(n, 8), dim=-1) for n in (2, 1, 2)]
        groups = [[101], [], [102]]
        x = model.examples([(blocks, groups)])[0]
        self.assertEqual(len(x.labels), 47)
        supervised = (x.labels != vm.IGNORE).nonzero().flatten().tolist()
        self.assertEqual(supervised, [35, 36, 39, 43, 44, 46])
        self.assertEqual(x.labels[supervised].tolist(), [101, model.wait_id, model.wait_id, 102, model.wait_id, model.eos_id])
        self.assertEqual(x.target_counts, {"text": 2, "wait": 3, "eos": 1})
        self.assertEqual(x.block_offsets, [(32, 37), (37, 40), (40, 45)])
        self.assertEqual(x.kinds[34], "chunk_end")
        self.assertEqual(x.kinds[38], "chunk_end")
        self.assertEqual(x.kinds[42], "chunk_end")
        self.assertEqual(x.kinds[45], "audio_end")
        self.assertEqual(x.kinds[46], "eos")

        # Verify no future leakage across block boundary
        fut = check_future_sequence_invariance(model, x)
        self.assertTrue(fut["equal"])
        self.assertEqual(fut["cut_position"], 37)

    def test_full_arm_packing_and_groups(self):
        model = build_tiny_interleaved(vm.FULL).eval()
        self.assertIsNone(model.wait_id)
        groups = model.groups()
        self.assertEqual(set(groups.keys()), {"projector", "lora"})
        blocks = [torch.softmax(torch.randn(n, 8), dim=-1) for n in (2, 1, 2)]
        x = model.examples([(blocks, [[101], [], [102]])])[0]
        # 12 BEFORE + 5 audio + 4 AFTER + 2 text + 1 EOS = 24
        self.assertEqual(len(x.labels), 24)
        self.assertEqual(x.target_counts, {"text": 2, "wait": 0, "eos": 1})
        loss, stats = model([(blocks, [[101], [], [102]])])
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(stats[3:].tolist(), [2.0, 0.0, 1.0])

    def test_v4_groups_control_diagnostics_and_batch_padding_invariance(self):
        model = build_tiny_interleaved(vm.V4).eval()
        groups = model.groups()
        self.assertEqual(set(groups.keys()), {"projector", "lora", "control"})
        self.assertEqual(len(groups["control"]), 4)
        diag = model.control_diagnostics()
        self.assertAlmostEqual(diag["wait_eos_input_cos"], 1.0, places=5)
        self.assertAlmostEqual(diag["wait_eos_output_cos"], 1.0, places=5)

        short_item = ([torch.softmax(torch.randn(1, 8), dim=-1)], [[101]])
        long_item = ([torch.softmax(torch.randn(3, 8), dim=-1), torch.softmax(torch.randn(2, 8), dim=-1)], [[101, 102], [103]])
        with torch.no_grad():
            loss_s, stats_s = model([short_item])
            loss_l, stats_l = model([long_item])
            loss_b, stats_b = model([short_item, long_item])
        torch.testing.assert_close(loss_b, loss_s + loss_l, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(stats_b, stats_s + stats_l, rtol=1e-4, atol=1e-4)

    def test_peft_cached_decoder_and_merged_fast_engine_parity(self):
        model = build_tiny_interleaved(vm.V4).eval()
        # Give LoRA B non-zero weights so LoRA actually contributes to logits!
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.05)
        blocks = [torch.softmax(torch.randn(n, 8), dim=-1) for n in (2, 1, 2)]
        x = model.examples([(blocks, [[101], [], [102]])])[0]
        res_peft = compare_logits(model, x)
        self.assertEqual(res_peft["recompute"]["top1_disagreements"], 0)
        self.assertEqual(res_peft["native"]["top1_disagreements"], 0)
        self.assertLess(res_peft["native"]["max_abs_delta"], 1e-4)

        # Merge LoRA, verify WaitOutputHead preserved and FastQwenEngine matches!
        model.merge_lora()
        fast = FastQwenEngine(model.llm, model.tokenizer, max_batch_size=1, max_cache_len=64, compile_graph=False)
        res_merged = compare_logits(model, x, fast_engine=fast)
        self.assertEqual(res_merged["fast"]["top1_disagreements"], 0)
        self.assertLess(res_merged["fast"]["max_abs_delta"], 1e-4)

    def test_phase_b_leak_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qwen = root / "Qwen2.5-1.5B-Instruct"
            qwen.mkdir()
            (qwen / "config.json").write_text("{}", encoding="utf-8")
            good_proj = root / "half_audio_finetuned/pytorch_model.bin"
            good_proj.parent.mkdir()
            good_proj.write_bytes(b"ok")
            vm.verify_public_init_paths(qwen, good_proj)

            bad_proj = root / "run_blank_lora_e2/best/projector.pt"
            bad_proj.parent.mkdir(parents=True)
            bad_proj.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Phase B"):
                vm.verify_public_init_paths(qwen, bad_proj)

            (qwen / "adapter_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "adapted"):
                vm.verify_public_init_paths(qwen, good_proj)


if __name__ == "__main__":
    unittest.main()
