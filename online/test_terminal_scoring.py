"""Compare EOS/WAIT marginalization with Qwen's raw next-token logits."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, Qwen2Config, Qwen2ForCausalLM

from final_decoder import score_candidates_compact, score_candidates_shared_prefix


def load_reference():
    root = Path(__file__).resolve().parents[1]
    source = root / "phase-a/eval_streaming.py"
    if not source.is_file():
        source = root.parent / "tasu_v31_review/deploy/phase-a/eval_streaming.py"
    parsed = ast.parse(source.read_text(encoding="utf-8"))
    names = {"score_candidates_llm", "PerSampleBudgetAndLoopProcessor"}
    nodes = [node for node in parsed.body if getattr(node, "name", "") in names]
    scope = {"torch": torch, "F": F, "LogitsProcessor": LogitsProcessor}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
    return scope["score_candidates_llm"], scope["PerSampleBudgetAndLoopProcessor"]


reference, Guard = load_reference()


class TerminalScoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        config = Qwen2Config(vocab_size=23, hidden_size=24, intermediate_size=40,
                             num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                             max_position_embeddings=64, eos_token_id=3, pad_token_id=0)
        config._attn_implementation = "eager"
        cls.model = Qwen2ForCausalLM(config).eval()
        cls.speech = cls.model.get_input_embeddings()(torch.tensor([12, 13, 14, 15])).detach()
        cls.text_ids = {"": [], "one": [6], "longer": [7, 8, 9]}
        cls.eos = 3
        cls.wait = 4

    @torch.inference_mode()
    def test_candidate_scoring_marginal_and_legacy(self):
        for wait_id in (None, self.wait):
            tokenizer = SimpleNamespace(eos_token_id=self.eos,
                                        encode=lambda text, **_: self.text_ids[text])
            if wait_id is not None:
                tokenizer.tasu_wait_token_id = wait_id
            for texts in ([""], ["", "one", "longer"], ["one"]):
                expected = []
                for text in texts:
                    ids = self.text_ids[text]
                    tokens = torch.tensor(ids, dtype=torch.long)
                    continuation = self.model.get_input_embeddings()(tokens)
                    context = torch.cat((self.speech, continuation)).unsqueeze(0)
                    logits = self.model(inputs_embeds=context, use_cache=False).logits[0]
                    logp = logits.float().log_softmax(-1)[len(self.speech) - 1:]
                    stop = logp[-1, self.eos]
                    if wait_id is not None:
                        stop = torch.logaddexp(stop, logp[-1, wait_id])
                    body = logp[:-1].gather(1, tokens[:, None]).sum()
                    expected.append(float(body + stop))
                for score in (reference, score_candidates_compact, score_candidates_shared_prefix):
                    scores, lengths = score(self.model, tokenizer, self.speech, texts, torch.device("cpu"))
                    self.assertEqual(lengths, [len(self.text_ids[text]) + 1 for text in texts])
                    torch.testing.assert_close(torch.tensor(scores), torch.tensor(expected), rtol=0, atol=2e-5)

    def test_loop_guard_keeps_both_stop_tokens_at_budget(self):
        scores = torch.full((1, 9), -8.0)
        scores[0, self.eos] = -5
        scores[0, self.wait] = -.1
        guard = Guard([1], 1, self.eos, True, wait_token_id=self.wait)
        guard(torch.tensor([[6]]), scores.clone())
        result = guard(torch.tensor([[6, 7]]), scores.clone())
        torch.testing.assert_close(result[0, [self.eos, self.wait]], scores[0, [self.eos, self.wait]])
        self.assertEqual(result.isfinite().sum().item(), 2)


if __name__ == "__main__":
    unittest.main()
