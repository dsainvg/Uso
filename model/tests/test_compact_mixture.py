import unittest

import torch
from uso.compact import KINDS
from uso.compact_distill import decision_distillation
from uso.compact_mixture import generated


class CompactMixtureContracts(unittest.TestCase):
    def test_domain_and_type_coverage(self):
        rows = list(generated(480, "train", 41))
        self.assertEqual(len({r["source"] for r in rows}), 8)
        self.assertTrue(set(KINDS).issubset({r["schema"]["type"] for r in rows}))
        self.assertTrue(any(r["schema"]["type"] == "list" for r in rows))
        self.assertFalse(
            {r["document"] for r in rows}
            & {r["document"] for r in generated(480, "validation", 41)}
        )

    def test_teacher_probabilities_apply_to_distinct_legal_values(self):
        logits = torch.zeros(4, requires_grad=True)
        loss = decision_distillation(
            logits, [None, "a", "a", "b"], ["a", "b"], [0.7, 0.3]
        )
        wanted = -(
            0.7 * torch.log(torch.tensor(0.5)) + 0.3 * torch.log(torch.tensor(0.25))
        )
        torch.testing.assert_close(loss, wanted)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        with self.assertRaises(ValueError):
            decision_distillation(logits, [None, "a", "a", "b"], ["a", "b"], [0.7, 0.7])
