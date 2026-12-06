import unittest

import torch

from opsd_trainer import OPSDTrainer


class OPSDLossChunkingTest(unittest.TestCase):
    def test_chunked_full_vocabulary_loss_and_gradient_match(self):
        torch.manual_seed(7)
        teacher = torch.randn(2, 5, 17)
        labels = torch.tensor([[1, -100, 3, 4, 5], [1, 2, -100, 4, 5]])
        for beta in (0.0, 0.5, 1.0):
            with self.subTest(beta=beta):
                reference_logits = torch.randn(2, 5, 17, requires_grad=True)
                chunked_logits = reference_logits.detach().clone().requires_grad_()
                kwargs = dict(labels=labels, beta=beta, temperature=1.1, token_clip=0.05)
                reference = OPSDTrainer.generalized_jsd_loss(reference_logits, teacher, **kwargs)
                chunked = OPSDTrainer.generalized_jsd_loss(chunked_logits, teacher, chunk_size=2, **kwargs)
                torch.testing.assert_close(chunked, reference)
                torch.testing.assert_close(
                    torch.autograd.grad(chunked, chunked_logits)[0],
                    torch.autograd.grad(reference, reference_logits)[0],
                )


if __name__ == '__main__':
    unittest.main()
