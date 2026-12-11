import unittest
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cat_attention import transport_reference
import cat_stats as cs
from fai_attention import teacher_fai
from fai_attention import _attention


class CATAttentionTest(unittest.TestCase):
    @torch.no_grad()
    def test_full_layer_transport_uses_every_layer_after_donor_initialization(self):
        config = SimpleNamespace(_attn_implementation="eager", num_hidden_layers=7)
        reference = torch.tensor([[False, True, True, False]])
        question = torch.tensor([[True, False, False, False]])
        visible = torch.ones(1, 5, dtype=torch.long)
        valid = torch.tensor([[True]])
        mask = torch.zeros(1, 1, 5, 5).masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
        qk = torch.zeros(1, 1, 5, 1)
        values = torch.arange(5, dtype=torch.float32).reshape_as(qk)
        with teacher_fai(config, reference, visible, 4, valid, 0.1, collect_stats=True,
                         question_mask=question, cat_last_layers=0) as stats:
            for index in range(7):
                layer = SimpleNamespace(layer_idx=index, num_key_value_groups=1, training=False)
                _attention(layer, qk, qk, values, mask, scaling=1.0)
        record = cs.serialize_cat_stats(stats, 2, 0.1, cat_full_layer=True)
        self.assertTrue(record["cat_full_layer"])
        self.assertEqual(record["transport_layers_1based"], list(range(2, 8)))
        for row in record["layers"]:
            self.assertEqual(row["transported_attention_mass"] > 0, row["layer"] > 1)
        self.assertEqual(config._attn_implementation, "eager")

    def test_cat_last8_layer_metadata(self):
        stats = cs.empty_cat_stats(36, "cpu")
        stats[:, cs.EXAMPLES] = 1
        record = cs.serialize_cat_stats(stats, 2, 5.0, cat_last_layers=8)
        self.assertEqual(record["transport_layers_1based"], list(range(29, 37)))
        self.assertEqual(record["cat_last_layers"], 8)
        self.assertFalse(record["cat_last4"])

    @torch.no_grad()
    def test_cat_last4_transports_only_in_final_four_layers(self):
        config = SimpleNamespace(_attn_implementation="eager", num_hidden_layers=7)
        reference = torch.tensor([[False, True, True, False]])
        question = torch.tensor([[True, False, False, False]])
        visible = torch.ones(1, 5, dtype=torch.long)
        valid = torch.tensor([[True]])
        mask = torch.zeros(1, 1, 5, 5).masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
        qk = torch.zeros(1, 1, 5, 1)
        values = torch.arange(5, dtype=torch.float32).reshape_as(qk)
        with teacher_fai(config, reference, visible, 4, valid, 0.1, collect_stats=True,
                         question_mask=question, cat_last4=True) as stats:
            for index in range(7):
                layer = SimpleNamespace(layer_idx=index, num_key_value_groups=1, training=False)
                _attention(layer, qk, qk, values, mask, scaling=1.0)
        record = cs.serialize_cat_stats(stats, 2, 0.1, cat_last4=True)
        self.assertEqual(record["rho"], 0.5)
        self.assertEqual(record["transport_layers_1based"], [4, 5, 6, 7])
        for row in record["layers"]:
            self.assertGreater(row["reference_attention_mass_before"], 0)
            self.assertEqual(row["transported_attention_mass"] > 0, row["cat_enabled_here"])

    def test_transport_matches_dense_equation_and_preserves_mass(self):
        probs = torch.tensor([[[[0.05, 0.12, 0.20, 0.18, 0.15, 0.15, 0.15],
                                [0.2, 0.3, 0.1, 0.2, 0.0, 0.0, 0.2],
                                [0.05, 0.12, 0.20, 0.18, 0.15, 0.15, 0.15]]]])
        keys = torch.tensor([[2, 1, 4, 3, 5, 6]])
        g = torch.tensor([[0.0, 0.1, 0.1, 0.35, 0.8, 0.9]])
        ref = torch.tensor([[True, True, True, True, True, False]])
        donors = torch.tensor([[True, False, False, True, False, False]])
        prediction = torch.tensor([[True, True, False]])
        original = probs.clone()

        a = original[..., keys[0]]
        routing = (g[:, None, :] - g[:, :, None]).clamp_min(0) * ref[:, None, :] * a.unsqueeze(-2)
        z = routing.sum(-1, keepdim=True)
        routing = routing / z.clamp_min(1e-12)
        d = a * donors * (z.squeeze(-1) > 1e-12) * prediction[:, None, :, None]
        total = d.sum(-1, keepdim=True)
        cap = 0.5 * (a * ref).sum(-1, keepdim=True)
        d = d * (cap / torch.where(total > 0, total, 1)).clamp_max(1)
        expected = original.clone()
        expected[..., keys[0]] = a - d + (d.unsqueeze(-1) * routing).sum(-2)

        moved = transport_reference(probs, keys, g, donors, ref, prediction)
        torch.testing.assert_close(probs, expected)
        torch.testing.assert_close(probs.sum(-1), original.sum(-1))
        torch.testing.assert_close(probs[..., 1:6].sum(-1), original[..., 1:6].sum(-1))
        torch.testing.assert_close(probs[..., 0], original[..., 0])
        torch.testing.assert_close(moved, d.sum(-1))
        self.assertGreater(moved[0, 0, 0], 0)
        self.assertEqual(d[0, 0, 1, 3], 0)  # this donor cannot send, but it can receive
        self.assertGreater(probs[0, 0, 1, 3], original[0, 0, 1, 3])
        self.assertEqual(moved[0, 0, 2], 0)

        suppressed = original.clone()
        removed = transport_reference(suppressed, keys, g, donors, ref, prediction, suppress=True)
        expected[..., keys[0]] = a - d
        torch.testing.assert_close(suppressed, expected)
        torch.testing.assert_close(removed, moved, rtol=0, atol=0)
        torch.testing.assert_close(suppressed.sum(-1), original.sum(-1) - removed)

    @torch.no_grad()
    def test_suppress_teacher_uses_unrenormalized_weights(self):
        config = SimpleNamespace(_attn_implementation="eager", num_hidden_layers=2)
        reference = torch.tensor([[False, True, True, False]])
        question = torch.tensor([[True, False, False, False]])
        visible = torch.ones(1, 5, dtype=torch.long)
        valid = torch.tensor([[True]])
        mask = torch.zeros(1, 1, 5, 5).masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
        qk = torch.zeros(1, 1, 5, 1)
        values = torch.ones_like(qk)
        with teacher_fai(config, reference, visible, 4, valid, 0.1, collect_stats=True,
                         question_mask=question, cat_suppress=True) as stats:
            for index in range(2):
                layer = SimpleNamespace(layer_idx=index, num_key_value_groups=1, training=False)
                output, _ = _attention(layer, qk, qk, values, mask, scaling=1.0)

        torch.testing.assert_close(output.flatten(), torch.tensor([1., 1., 1., 0.75, 1.]))
        record = cs.serialize_cat_stats(stats, 2, 0.1, cat_suppress=True)
        self.assertEqual(record["method"], "cat_suppress")
        row = record["layers"][1]
        self.assertAlmostEqual(row["suppressed_attention_mass"], 0.25)
        self.assertAlmostEqual(row["mean_abs_row_sum_change"], 0.25)
        self.assertAlmostEqual(row["mean_abs_reference_mass_error"], 0)

    def test_transport_respects_fifty_percent_reference_cap(self):
        probs = torch.tensor([[[[0.9, 0.1]]]])
        moved = transport_reference(
            probs, torch.tensor([[0, 1]]), torch.tensor([[0.0, 1.0]]),
            torch.tensor([[True, False]]), torch.tensor([[True, True]]), torch.tensor([[True]]),
        )
        torch.testing.assert_close(probs, torch.tensor([[[[0.4, 0.6]]]]), atol=1e-6, rtol=0)
        torch.testing.assert_close(moved, torch.tensor([[[0.5]]]), atol=1e-6, rtol=0)

    def test_donor_can_receive_and_negligible_receiver_mass_is_ignored(self):
        probs = torch.tensor([[[[0.7, 0.3], [1.0, 1e-13]]]])
        stats = cs.empty_cat_stats(1, probs.device)
        moved = transport_reference(
            probs, torch.tensor([[0, 1]]), torch.tensor([[0.0, 1.0]]),
            torch.tensor([[True, True]]), torch.tensor([[True, True]]), torch.tensor([[True, True]]), stats=stats[0],
        )
        torch.testing.assert_close(probs, torch.tensor([[[[0.2, 0.8], [1.0, 1e-13]]]]), atol=0, rtol=1e-6)
        torch.testing.assert_close(moved, torch.tensor([[[0.5, 0.0]]]), atol=0, rtol=1e-6)
        self.assertEqual(stats[0, cs.DONORS], 4)
        self.assertEqual(stats[0, cs.INFEASIBLE], 3)
        self.assertAlmostEqual(stats[0, cs.GAIN].item(), 0.5, places=6)
        self.assertAlmostEqual(stats[0, cs.REF_ERROR].item(), 0.0, places=6)

    @torch.no_grad()
    def test_qwen_dispatch_without_eligible_donors_preserves_logits(self):
        config = Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                             attn_implementation="eager")
        model = Qwen3ForCausalLM(config).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        visible = torch.ones_like(ids)
        normal = model(ids, attention_mask=visible, use_cache=False).logits
        reference = torch.tensor([[False, True, True, False]])
        question = torch.tensor([[True, False, False, False]])
        valid = torch.tensor([[True]])
        with teacher_fai(config, reference, visible, 4, valid, 100.0, collect_stats=True, question_mask=question) as stats:
            actual = model(ids, attention_mask=visible, use_cache=False).logits
        torch.testing.assert_close(actual, normal)
        self.assertEqual(config._attn_implementation, "eager")
        record = cs.serialize_cat_stats(stats, 2, 100.0)
        self.assertEqual(record["reference_length"], 2)
        self.assertEqual(record["rollout_length"], 1)
        for row in record["layers"]:
            self.assertEqual(row["valid_query_heads"], 2)
            self.assertEqual(row["transported_attention_mass"], 0)
            self.assertGreater(row["reference_attention_mass_before"], 0)
            self.assertEqual(row["reference_attention_mass_before"], row["reference_attention_mass_after"])
