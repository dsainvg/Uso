"""CPU-only contract checks for a future runtime validation pass."""

import unittest

from uso.corpus import synthetic
from uso.engine import compile_row
from uso.grammar import allowed
from uso.values import arithmetic, normalize, restore, scalar


class Characters:
    eos_token_id = 0
    all_special_ids = (0,)

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) + 1 for ch in text]

    def decode(self, tokens, **kwargs):
        return "".join(chr(t - 1) for t in tokens)


class Contracts(unittest.TestCase):
    def test_grounding_excludes_schema_text(self):
        request = {
            "document": "abc",
            "schema": {"type": "string", "instructions": "xyz"},
            "target": "x",
        }
        with self.assertRaises(ValueError):
            compile_row(Characters(), request, 4096)

    def test_temporal_and_math_grammar(self):
        self.assertFalse(allowed("date", "2025-02-2", "9"))
        self.assertTrue(allowed("date", "2024-02-2", "9"))
        self.assertFalse(allowed("compute", "2*", "/"))
        self.assertEqual(arithmetic("ROUND(2.5*4)+MAX(1,2)"), 12)
        self.assertEqual(arithmetic("DAYS(2)", "2024-02-28"), "2024-03-01")
        self.assertEqual(scalar({"type": "duration", "unit": "hours"}, "P1DT30M"), 24.5)

    def test_temporal_coordinate_round_trip(self):
        spec = {
            "type": "estimate_temporal",
            "return_type": "time",
            "min": "01:00",
            "max": "13:00",
        }
        self.assertEqual(restore(spec, normalize(spec, "07:00")), "07:00:00")

    def test_context_limit_rejects_overlength_document(self):
        row = {"document": "x" * 64, "schema": {"type": "number"}, "target": 1}
        with self.assertRaisesRegex(ValueError, "context"):
            compile_row(Characters(), row, 32)

    def test_prototype_covers_every_head(self):
        families = set()
        for row in synthetic(25, "train", 17):
            trace = compile_row(Characters(), row, 8192)
            for event in trace.events:
                self.assertLess(event.position, len(trace.ids))
                families.add(event.family)
        self.assertEqual(
            families, {"math", "temporal", "string", "text", "decision", "gate", "dist"}
        )
