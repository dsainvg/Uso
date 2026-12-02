import unittest

import torch
from uso.compact import (
    KINDS,
    batch_predictions,
    candidates,
    encode,
    predict,
    supervised_slots,
    synthetic,
    validate_epoch,
)


class OffsetTokenizer:
    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(map(ord, text)),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


class CompactContracts(unittest.TestCase):
    def test_all_targets_are_representable(self):
        for row in synthetic(180, "train", 42):
            ids, spans, values, kind = encode(OffsetTokenizer(), row, 512)
            self.assertEqual(KINDS[kind], row["schema"]["type"])
            self.assertIn(row["target"], values)
            self.assertEqual(len(spans), len(values))
            self.assertTrue(all(0 <= a <= b < len(ids) for a, b in spans))
            if row["schema"]["type"] == "string":
                self.assertTrue(all(v in row["document"] for v in values[1:]))

    def test_numeric_and_date_candidates(self):
        doc = "Count +1,250. Price -12.75. Due 2024-02-29, typo 2023-02-29."
        self.assertEqual([v for _, _, v in candidates(doc, {"type": "number"})], [1250])
        self.assertEqual(
            [v for _, _, v in candidates(doc, {"type": "float"})], [1250.0, -12.75]
        )
        self.assertEqual(
            [v for _, _, v in candidates(doc, {"type": "date"})], ["2024-02-29"]
        )

    def test_rejects_unsupported_schema(self):
        for spec in (
            {"type": "forecast"},
            {"type": "date", "reference_unit": "days"},
            {"type": "enum", "options": ["", "blue"]},
        ):
            with self.assertRaises(ValueError):
                encode(OffsetTokenizer(), {"document": "", "schema": spec}, 512)

    def test_repeated_decision_evidence_preserves_declared_options(self):
        class FixedScores:
            tokenizer = OffsetTokenizer()

            def __call__(self, examples):
                return torch.tensor(
                    [
                        [
                            0.0 if value is None else 2.0 if value == "sales" else 1.0
                            for value in examples[0][2]
                        ]
                    ]
                )

        row = {
            "document": "sales and sales",
            "schema": {"type": "enum", "options": ["support", "sales"]},
        }
        pred = predict(FixedScores(), row, 512)
        self.assertEqual(pred["value"]["value"], "sales")
        self.assertEqual(pred["value"]["options"], ["support", "sales"])
        self.assertAlmostEqual(sum(pred["value"]["probabilities"]), 1.0)

    def test_validation_counts_null_and_sums_duplicate_span_mass(self):
        class Scores:
            def __call__(self, examples, features):
                return torch.log(torch.tensor([[0.4, 0.3, 0.3], [0.8, 0.1, 0.1]]))

        e = ([0], [(0, 0)] * 3, [None, "clip", "clip"], KINDS.index("string"))
        data = [(e, [False, True, True], None), (e, [True, False, False], None)]
        metrics = validate_epoch(Scores(), data)
        self.assertEqual(metrics["val_accuracy"], 1.0)
        self.assertEqual(metrics["accuracy_by_type"]["string"], 1.0)
        expected = -torch.log(torch.tensor([0.6, 0.8])).mean().item()
        self.assertAlmostEqual(metrics["val_loss"], expected, places=6)

    def test_ordered_batch_context_and_partial_batches(self):
        class Picker:
            tokenizer = OffsetTokenizer()

            def __init__(self):
                self.prompts = []

            def __call__(self, examples):
                self.prompts.append(["".join(map(chr, e[0])) for e in examples])
                width = max(len(e[2]) for e in examples)
                out = torch.full((len(examples), width), -torch.inf)
                for i, e in enumerate(examples):
                    out[i, 1 if len(e[2]) > 1 else 0] = 0
                return out

        fields = {"sku": {"type": "string"}, "qty": {"type": "number"}}
        schema = {"type": "list", "items": {"type": "object", "fields": fields}}
        records = [
            {"document": doc, "schema": schema} for doc in ("Pen 2\nPen 9", "Ink 4", "")
        ]
        m = Picker()
        out = list(batch_predictions(m, records, 512, 2))
        self.assertEqual(
            out,
            [
                {"value": [{"sku": "Pen", "qty": 2}, {"sku": "Pen", "qty": 9}]},
                {"value": [{"sku": "Ink", "qty": 4}]},
                {"value": []},
            ],
        )
        self.assertEqual([len(x) for x in m.prompts], [2, 2, 1, 1])
        self.assertIn('"current_fields":{"sku":"Pen"}', m.prompts[1][0])
        self.assertIn('"previous_row":{"sku":"Pen","qty":2}', m.prompts[2][0])
        self.assertNotIn("Ink", m.prompts[3][0])
        singles = [predict(Picker(), r, 512) for r in records]
        self.assertEqual(out, singles)
        gold = [{**r, "target": v["value"]} for r, v in zip(records, out)]
        lessons = list(supervised_slots(gold))
        self.assertEqual([r["target"] for r in lessons], ["Pen", 2, "Pen", 9, "Ink", 4])
        for i, lesson in enumerate(lessons[:4]):
            encoded = encode(m.tokenizer, lesson, 512)
            self.assertEqual("".join(map(chr, encoded[0])), m.prompts[i][0])

    def test_row_offsets_exclude_headers_and_allow_multiline_evidence(self):
        doc = "HEADER\nBlue clips\nqty 2\nEND"
        row = {
            "document": doc,
            "row_spans": [[7, 23]],
            "schema": {
                "type": "list",
                "items": {"type": "object", "fields": {"qty": {"type": "number"}}},
            },
            "target": [{"qty": 2}],
        }
        (lesson,) = supervised_slots([row])
        self.assertEqual(lesson["document"], "Blue clips\nqty 2")
        row["row_spans"] = [[7, 23], [8, 10]]
        with self.assertRaisesRegex(ValueError, "nonoverlapping"):
            list(supervised_slots([row]))

    def test_question_first_preserves_source_offsets(self):
        tok = OffsetTokenizer()
        for first in [False, True]:
            tok.uso_question_first = first
            row = {
                "document": "A to B",
                "schema": {"type": "string", "instructions": "Which city?"},
                "_context": "Prior results: A\n",
            }
            ids, spans, values, _ = encode(tok, row, 512)
            prompt = "".join(map(chr, ids))
            self.assertEqual(prompt.index("Field:") < prompt.index("Document:"), first)
            for (a, b), v in zip(spans[1:], values[1:]):
                self.assertEqual(prompt[a : b + 1], v)

    def test_address_line_groups_are_unique(self):
        doc = "Unit 4 Third Floor West Block\n123 Main Street North, East District"
        spans = list(candidates(doc, {"type": "string", "line_spans": True}))
        self.assertIn(doc, [v for _, _, v in spans])
        self.assertEqual(len(spans), len({(a, b) for a, b, _ in spans}))
