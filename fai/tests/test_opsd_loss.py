import unittest

import torch
from torch.nn import functional as F

from opsd_trainer import OPSDTrainer


class OPSDLossTest(unittest.TestCase):
    def test_full_vocab_masked_kl_matches_reference_and_gradient(self):
        torch.manual_seed(7)
        student = torch.randn(2, 4, 13, requires_grad=True)
        teacher = torch.randn(2, 4, 13)
        labels = torch.tensor([[1, 2, -100, 4], [1, -100, 3, 4]])
        mask = labels != -100

        pointwise = F.kl_div(
            F.log_softmax(student / 1.1, dim=-1),
            F.log_softmax(teacher / 1.1, dim=-1),
            reduction="none",
            log_target=True,
        ).clamp(max=0.05)
        expected = pointwise[mask].sum() / mask.sum()
        actual = OPSDTrainer.generalized_jsd_loss(
            student, teacher, labels=labels, beta=0.0, temperature=1.1,
            top_k=None, token_clip=0.05,
        )

        torch.testing.assert_close(actual, expected)
        chunked = OPSDTrainer.generalized_jsd_loss(
            student, teacher, labels=labels, beta=0.0, temperature=1.1,
            top_k=None, token_clip=0.05, chunk_size=1,
        )
        torch.testing.assert_close(chunked, expected)
        torch.testing.assert_close(
            torch.autograd.grad(chunked, student, retain_graph=True)[0],
            torch.autograd.grad(expected, student, retain_graph=True)[0],
        )
        torch.testing.assert_close(
            torch.autograd.grad(actual, student, retain_graph=True)[0],
            torch.autograd.grad(expected, student)[0],
        )

    def test_chunked_kl_skips_padding_and_matches_uneven_chunks(self):
        torch.manual_seed(8)
        student = torch.randn(2, 5, 11, requires_grad=True)
        teacher = torch.randn_like(student)
        labels = torch.tensor([[-100, -100, 1, 2, 3], [-100, -100, 4, -100, 5]])
        for beta in (0.0, 0.5, 1.0):
            for reduction in ("sum", "mean", "batchmean"):
                with self.subTest(beta=beta, reduction=reduction):
                    opts = dict(labels=labels, beta=beta, reduction=reduction, top_k=5, token_clip=0.1)
                    expected = OPSDTrainer.generalized_jsd_loss(student, teacher, **opts)
                    actual = OPSDTrainer.generalized_jsd_loss(student, teacher, chunk_size=2, **opts)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual, student)[0], torch.autograd.grad(expected, student)[0],
                    )


if __name__ == "__main__":
    unittest.main()
