"""Tests for the optional development loss."""
import unittest
import torch

from cricketlab.training import DEFAULT_LOSS_WEIGHTS, expected_grade_loss


class GradeLossTests(unittest.TestCase):
    def test_unknown_grades_are_masked(self):
        self.assertEqual(DEFAULT_LOSS_WEIGHTS["expected_grade_mae"], 0)
        logits = torch.tensor([[1., -1.], [0., -2.]], requires_grad=True)
        loss = expected_grade_loss(logits, torch.tensor([2, -1]))
        self.assertAlmostEqual(loss.item(), 1., places=5)
        loss.backward()
        self.assertTrue((logits.grad[0] < 0).all())
        self.assertTrue((logits.grad[1] == 0).all())

    def test_all_unknown_gives_differentiable_zero(self):
        logits = torch.randn(3, 2, requires_grad=True)
        loss = expected_grade_loss(logits, torch.full((3,), -1))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue((logits.grad == 0).all())
