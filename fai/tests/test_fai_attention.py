import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

import fai_attention as fai
from data_collator import SelfDistillationDataCollator
from data_collator import last_boxed_span
from fai_stats import serialize_stats


class FAIAttentionTest(unittest.TestCase):
    def test_last_box_handles_nested_braces_and_missing_answer(self):
        text = r"First \boxed{1}; final \boxed{\frac{2}{3}}."
        start, end = last_boxed_span(text)
        self.assertEqual(text[start:end], r"\boxed{\frac{2}{3}}")
        self.assertIsNone(last_boxed_span(r"No complete \boxed{answer"))

    def test_collator_marks_only_each_examples_own_reference(self):
        vocab = {token: i for i, token in enumerate(("[PAD]", "[UNK]", "alpha", "beta", "assistant"))}
        backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
            chat_template="{{ messages[0]['content'] }}\nassistant",
        )
        collator = SelfDistillationDataCollator(tokenizer, reason_first=False, fai=True)
        batch = collator([
            {"problem": "alpha", "solution": "alpha"},
            {"problem": "beta beta beta", "solution": "beta beta"},
        ])
        mask = batch["teacher_reference_mask"]
        self.assertEqual(batch["teacher_prompts"][0, mask[0]].tolist(), [vocab["alpha"]])
        self.assertEqual(batch["teacher_prompts"][1, mask[1]].tolist(), [vocab["beta"]] * 2)
        self.assertFalse(mask[:, -1].any())
        self.assertEqual(batch["teacher_prompt_attention_mask"][0, [0, -1]].tolist(), [0, 1])
        self.assertEqual(batch["student_prompt_attention_mask"][0, [0, -1]].tolist(), [1, 0])

    @torch.no_grad()
    def test_only_previous_layer_candidates_are_zeroed_without_renormalizing(self):
        config = SimpleNamespace(_attn_implementation="sdpa", num_hidden_layers=3)
        reference = torch.tensor([[False, True, True, False]])
        visible = torch.tensor([[0, 1, 1, 1, 1, 1]])
        valid = torch.tensor([[True, False]])
        mask = torch.zeros(1, 1, 6, 6).masked_fill(
            torch.ones(6, 6, dtype=torch.bool).triu(1) | ~visible[:, None, None].bool(),
            torch.finfo(torch.float32).min,
        )
        key = torch.zeros(1, 1, 6, 1)
        key[:, :, 2] = 4
        value = torch.ones_like(key)
        query = torch.zeros(1, 2, 6, 1)
        query[:, :, 2] = 1
        with patch.object(fai, "_QUERY_CHUNK", 2), fai.teacher_fai(
            config, reference, visible, 4, valid, 1.0, collect_stats=True,
            answer_mask=torch.tensor([[False, False, True, False]]),
        ) as stats:
            for layer_idx in range(3):
                module = SimpleNamespace(layer_idx=layer_idx, num_key_value_groups=2, training=False)
                q = query if layer_idx == 0 else torch.zeros_like(query)
                actual, _ = fai._attention(module, q, key, value, mask, scaling=1.0)
                expected = torch.ones_like(actual)
                if layer_idx == 1:
                    expected[:, 3] = 2 / 3  # first completion prediction; one of three visible keys removed
                torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(stats[:, :4], torch.tensor([
            [0, 0, 2, 2],
            [1, 2 / 3, 2, 2],  # one blocked token, 1/3 removed mass on each of two heads
            [0, 0, 2, 2],
        ]))
        entry = serialize_stats(stats * 4, step=2, strength=1.0)
        self.assertEqual(entry["examples"], 4)
        self.assertEqual(entry["boxed_answer_examples"], 4)
        self.assertEqual(entry["reference_length"], 2)
        self.assertEqual(entry["rollout_length"], 1)
        first, second, third = entry["layers"]
        self.assertEqual(first["candidate_fraction_by_lambda"]["1"], 0.5)
        self.assertEqual(first["candidate_fraction_by_lambda"]["2"], 0)
        self.assertEqual(first["removed_attention_mass"], 0)
        self.assertAlmostEqual(second["reference_attention_mass"], 2 / 3)
        self.assertAlmostEqual(second["removed_reference_mass_ratio"], 0.5)
        self.assertEqual(second["final_answer_blocked_fraction"], 1)
        self.assertEqual(second["reasoning_blocked_fraction"], 0)
        self.assertEqual(third["blocked_tokens"], 0)
        self.assertEqual(config._attn_implementation, "sdpa")

    @torch.no_grad()
    def test_qwen3_dispatch_and_restore(self):
        config = Qwen3Config(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            attn_implementation="eager",
        )
        model = Qwen3ForCausalLM(config).eval()
        ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        visible = ids.ne(0).long()
        normal = model(ids, attention_mask=visible, use_cache=False).logits
        reference = torch.tensor([[False, True, True, False]])
        valid = torch.tensor([[True, False]])
        with fai.teacher_fai(config, reference, visible, 4, valid, strength=100):
            unmasked = model(ids, attention_mask=visible, use_cache=False).logits
        torch.testing.assert_close(unmasked, normal)
        self.assertEqual(config._attn_implementation, "eager")


if __name__ == "__main__":
    unittest.main()
