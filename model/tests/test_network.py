"""Offline tensor tests for later execution with the package installed."""

import itertools
import tempfile
import unittest
from pathlib import Path

import torch
from test_contracts import Characters
from transformers import GPT2Config, GPT2LMHeadModel
from uso.engine import compile_row, losses, predict
from uso.network import StructuredLFMModel, bin_quantiles


class TensorContracts(unittest.TestCase):
    def setUp(self):
        cfg = GPT2Config(
            bos_token_id=0,
            eos_token_id=0,
            vocab_size=256,
            n_positions=512,
            n_layer=1,
            n_head=2,
            n_embd=16,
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

    def test_histogram_inverse_cdf_and_gradients(self):
        levels = torch.arange(1, 100) / 100
        logits = torch.zeros(3, 256, requires_grad=True)
        quantiles = bin_quantiles(logits)
        torch.testing.assert_close(quantiles[0], levels)
        quantiles.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        for index in (0, 129, 255):
            logits = torch.full((256,), -1000.0)
            logits[index] = 0
            torch.testing.assert_close(bin_quantiles(logits), (index + levels) / 256)

    def test_text_excludes_special_and_padding_rows(self):
        class Tokenizer(Characters):
            all_special_ids = (0, 7)

            def __len__(self):
                return 200

        self.model.tokenizer = Tokenizer()
        scores = self.model.scores("text", torch.zeros(1, 16))[0]
        self.assertEqual(len(scores), 200)
        self.assertTrue(scores[7].isneginf())
        self.assertTrue(scores[0].isfinite())
