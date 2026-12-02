import unittest

import torch
from uso.token_branch import END, beam_value, gold_branches, shortlist_loss


class TokenBranchContracts(unittest.TestCase):
    def test_probability_weighted_rivals_and_forced_end(self):
        scores = torch.tensor([[1., 4., 2., 3.]]).log().requires_grad_()
        plans = [gold_branches([(i, END) for i in range(4)], 0)]
        loss = shortlist_loss(scores, plans, 2, weighted_pairs=True)
        expected = (4 * torch.tensor(5.).log() + 3 * torch.tensor(4.).log()) / 14
        torch.testing.assert_close(loss[0], expected)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertLess(scores.grad[0, 0].item(), 0)
        self.assertEqual(scores.grad[0, 2].item(), 0)

    def test_each_position_scores_legal_token_groups(self):
        paths = [(1, END), (1, 2, END), (1, 2, END), (3, END)]
        s = torch.tensor([[0.1, 0.2, 0.3, 0.4]]).log().requires_grad_()
        loss = shortlist_loss(s, [gold_branches(paths, 1)], 4)
        expected = -torch.log(torch.tensor(0.5)) / 3
        torch.testing.assert_close(loss[0], expected)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(s.grad).all())

    def test_missed_gold_gets_a_gradient(self):
        s = torch.tensor([[0.0, 3.0, 2.0, 1.0]], requires_grad=True)
        plans = [gold_branches([(i, END) for i in range(4)], 0)]
        loss = shortlist_loss(s, plans, 2)
        loss.backward()
        self.assertLess(s.grad[0, 0].item(), 0)
        self.assertEqual(s.grad[0, 3].item(), 0)

    def test_beam_recovers_better_complete_answer(self):
        seq = [(1, 2, END), (1, 3, END), (4, END)]
        probs = [0.3, 0.25, 0.45]
        self.assertEqual(beam_value(seq, ["ab", "ac", "d"], probs, 1), "ab")
        self.assertEqual(beam_value(seq, ["ab", "ac", "d"], probs, 4), "d")
