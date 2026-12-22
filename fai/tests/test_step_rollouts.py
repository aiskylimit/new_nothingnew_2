from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from opsd_trainer import OPSDTrainer, SFTTrainer


class StepRolloutsTest(unittest.TestCase):
    def setUp(self):
        self.trainer = object.__new__(OPSDTrainer)
        self.trainer.rollout_batch_per_step = True
        self.trainer._step_rollout_batches = []
        self.trainer._step_rollout_completions = []
        self.trainer._step_rollout_index = 0
        self.trainer.state = SimpleNamespace(global_step=0)
        self.trainer._last_vllm_sync_step = -1
        self.trainer.generation_config = object()
        self.trainer._decode_vllm_student_prompts = lambda batch: (batch["prompts"], batch["prompts"])
        self.trainer._sample_vllm_completion_ids = Mock(side_effect=lambda prompts, _: [[p] for p in prompts])
        self.trainer._move_model_to_vllm = Mock()
        self.trainer._wake_vllm_if_needed = Mock()

    def collect(self, batches):
        with patch.object(SFTTrainer, "get_batch_samples", return_value=(batches, 123)):
            actual, count = self.trainer.get_batch_samples(iter(()), len(batches), None)
        self.assertIs(actual, batches)
        self.assertEqual(count, 123)

    def test_one_rollout_for_32_prompts_and_partial_next_step(self):
        batches = [{"prompts": [str(i), str(i + 1)]} for i in range(0, 32, 2)]
        self.collect(batches)
        self.trainer._sample_vllm_completion_ids.assert_not_called()
        for batch in batches:
            self.assertEqual(self.trainer._take_step_rollouts(batch), [[p] for p in batch["prompts"]])
        self.trainer._sample_vllm_completion_ids.assert_called_once_with(
            [str(i) for i in range(32)], self.trainer.generation_config
        )
        self.trainer._move_model_to_vllm.assert_called_once()
        self.trainer._wake_vllm_if_needed.assert_called_once()
        self.assertEqual(self.trainer._step_rollout_completions, [])

        self.trainer.state.global_step = 1
        self.trainer._last_vllm_sync_step = 1  # Existing on_step_end callback already synced.
        tail = {"prompts": ["32"]}
        self.collect([tail])
        self.assertEqual(self.trainer._take_step_rollouts(tail), [["32"]])
        self.assertEqual(self.trainer._sample_vllm_completion_ids.call_count, 2)
        self.trainer._move_model_to_vllm.assert_called_once()

    def test_out_of_order_batch_rejected(self):
        batches = [{"prompts": ["first"]}, {"prompts": ["second"]}]
        self.collect(batches)
        with self.assertRaisesRegex(RuntimeError, "rollout order"):
            self.trainer._take_step_rollouts(batches[1])
        self.trainer._sample_vllm_completion_ids.assert_not_called()

    def test_wrong_completion_count_rejected(self):
        batch = {"prompts": ["first", "second"]}
        self.collect([batch])
        self.trainer._sample_vllm_completion_ids.side_effect = None
        self.trainer._sample_vllm_completion_ids.return_value = [["first"]]
        with self.assertRaisesRegex(RuntimeError, r"Expected 2 vLLM completion"):
            self.trainer._take_step_rollouts(batch)

    def test_disabled_does_not_register_batches(self):
        self.trainer.rollout_batch_per_step = False
        self.collect([{"prompts": ["original"]}])
        self.assertEqual(self.trainer._step_rollout_batches, [])
