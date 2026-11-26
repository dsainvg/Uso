"""Offline tensor tests for later execution with the package installed."""

import itertools
import tempfile
import unittest
from pathlib import Path

import torch
from test_contracts import Characters
from transformers import GPT2Config, GPT2LMHeadModel
from uso.engine import compile_row, losses, predict
from uso.network import StructuredLFMModel


class TensorContracts(unittest.TestCase):
    def setUp(self):
        cfg = GPT2Config(
            vocab_size=256, n_positions=512, n_layer=1, n_head=2, n_embd=16
        )
        self.model = StructuredLFMModel(GPT2LMHeadModel(cfg), Characters(), width=8)
        self.spec = {
            "type": "object",
            "fields": {
                "decision": {"type": "boolean"},
                "estimate": {"type": "estimate", "min": 0, "max": 10},
            },
        }

    def test_backward_and_cached_composite(self):
        record = {
            "document": "count 5",
            "schema": self.spec,
            "target": {"decision": True, "estimate": 5},
        }
        trace = compile_row(self.model.tokenizer, record, 512)
        sum(losses(self.model, [trace]).values()).backward()
        self.assertIsNotNone(self.model.heads.query.weight.grad)
        self.assertIsNotNone(self.model.heads.dist[-1].weight.grad)
        with torch.no_grad():
            self.model.heads.gate[-1].weight.zero_()
            self.model.heads.gate[-1].bias.fill_(-10)
        answer = predict(self.model, record, limit=512)["value"]
        self.assertAlmostEqual(sum(answer["decision"]["probabilities"]), 1.0, places=5)
        qs = answer["estimate"]["quantiles"]
        self.assertEqual(len(qs), 99)
        self.assertTrue(all(0 < a < b < 10 for a, b in itertools.pairwise(qs)))

    def test_checkpoint_restores_all_head_parameters(self):
        expected = {k: v.clone() for k, v in self.model.heads.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "heads.safetensors"
            self.model.save_heads(path)
            with torch.no_grad():
                for parameter in self.model.heads.parameters():
                    parameter.fill_(123)
            self.model.load_heads(path)
        for name, value in self.model.heads.state_dict().items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
