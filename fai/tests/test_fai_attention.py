import unittest
import os
import subprocess
import tempfile
from pathlib import Path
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
    @torch.no_grad()
    def test_last4_masks_only_final_layers_using_previous_candidates(self):
        config = SimpleNamespace(_attn_implementation="sdpa", num_hidden_layers=6)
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

        def run(last4=None, source_layers=(0, 1, 2, 3, 4)):
            outputs = []
            mode = {} if last4 is None else {"fai_last4": last4}
            with fai.teacher_fai(config, reference, visible, 4, valid, 1.0,
                                 collect_stats=True, **mode) as stats:
                for layer_idx in range(6):
                    module = SimpleNamespace(layer_idx=layer_idx, num_key_value_groups=2, training=False)
                    q = query if layer_idx in source_layers else torch.zeros_like(query)
                    output, _ = fai._attention(module, q, key, value, mask, scaling=1.0)
                    outputs.append(output.clone())
            return outputs, stats.clone()

        baseline, baseline_stats = run()
        default, default_stats = run(False)
        limited, limited_stats = run(True)
        for left, right in zip(baseline, default):
            torch.testing.assert_close(left, right)
        torch.testing.assert_close(baseline_stats, default_stats)
        # L=6: only indices 2–5 are active, all with selected donors.
        self.assertEqual(limited[1][0, 3, 0].item(), 1.0)
        self.assertAlmostEqual(baseline[1][0, 3, 0].item(), 2 / 3)
        for layer_idx in range(2, 6):
            self.assertAlmostEqual(limited[layer_idx][0, 3, 0].item(), 2 / 3)
            self.assertEqual(limited[layer_idx][0, 3, 0].item(), baseline[layer_idx][0, 3, 0].item())
        self.assertEqual(limited[2][0, 4, 0].item(), 1.0)  # invalid prediction query
        self.assertEqual(limited[2][0, 2, 0].item(), 1.0)  # reference query
        boundary, _ = run(True, source_layers=(1,))
        self.assertAlmostEqual(boundary[2][0, 3, 0].item(), 2 / 3)
        self.assertEqual(boundary[3][0, 3, 0].item(), 1.0)
        entry = serialize_stats(limited_stats, 2, 1.0, fai_last4=True)
        self.assertEqual(entry["mask_layers_1based"], [3, 4, 5, 6])
        self.assertEqual(entry["layers"][1]["blocked_tokens"], 0)
        self.assertEqual(entry["layers"][1]["removed_attention_mass"], 0)
        self.assertEqual([row["blocked_tokens"] for row in entry["layers"]], [0, 0, 1, 1, 1, 1])
        self.assertGreater(entry["layers"][1]["candidate_fraction_by_lambda"]["1"], 0)
        self.assertEqual(config._attn_implementation, "sdpa")
        self.assertIsNone(fai._ACTIVE.get())
        config.num_hidden_layers = 28
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            with fai.teacher_fai(config, reference, visible, 4, valid, 1.0,
                                 fai_last4=True):
                self.assertEqual(fai._ACTIVE.get().mask_start, 24)
                raise RuntimeError("sentinel")
        self.assertIsNone(fai._ACTIVE.get())

    @torch.no_grad()
    def test_context_restores_after_exception(self):
        config = SimpleNamespace(_attn_implementation="sdpa", num_hidden_layers=6)
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            with fai.teacher_fai(config, torch.zeros(1, 2, dtype=torch.bool),
                                 torch.ones(1, 3), 2, torch.ones(1, 1, dtype=torch.bool),
                                 5.0, fai_last4=True):
                raise RuntimeError("sentinel")
        self.assertEqual(config._attn_implementation, "sdpa")
        self.assertIsNone(fai._ACTIVE.get())

    @torch.no_grad()
    def test_cat_last4_conflict_in_teacher_context(self):
        config = SimpleNamespace(_attn_implementation="sdpa", num_hidden_layers=6)
        with self.assertRaisesRegex(ValueError, "cannot be used together"):
            with fai.teacher_fai(config, torch.zeros(1, 2, dtype=torch.bool),
                                 torch.ones(1, 3), 2, torch.ones(1, 1, dtype=torch.bool),
                                 5.0, question_mask=torch.zeros(1, 2, dtype=torch.bool),
                                 fai_last4=True):
                pass

    def test_project_cli_validates_last4_without_environment(self):
        root = Path(__file__).resolve().parents[1]
        for args, message in [(["--cat", "--fai_last4"], "cannot be used together"),
                              (["--fai_last4", "/missing/run"], "training only")]:
            result = subprocess.run(["bash", str(root / "project_commands.sh"), *args],
                                    capture_output=True, text=True, env={**os.environ, "FAI_LAST4": "0"})
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)
        help_result = subprocess.run(["bash", str(root / "project_commands.sh"), "--help"],
                                     capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("--fai_last4", help_result.stdout)

    def test_launcher_forwards_last4_only_when_enabled(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            for directory in ("models/Qwen3-4B", "data/train", "bin"):
                (temp / directory).mkdir(parents=True)
            accelerate = temp / "bin" / "accelerate"
            accelerate.write_text('#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@"\n')
            accelerate.chmod(0o755)
            for mode in ("0", "1"):
                env = {**os.environ, "PATH": f"{temp / 'bin'}:{os.environ['PATH']}",
                       "MODEL_ROOT": str(temp / "models"),
                       "PREPARED_DATA_ROOT": str(temp / "data"),
                       "OUTPUT_ROOT": str(temp / "out"),
                       "MAIN_PROCESS_PORT": "12345", "FAI_LAST4": mode}
                result = subprocess.run(["bash", str(root / "scripts/run_training.sh"), "opsd", "4b"],
                                        capture_output=True, text=True, env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual("ARG:--fai_last4" in result.stdout, mode == "1")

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
