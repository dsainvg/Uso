"""CPU-only contract checks for a future runtime validation pass."""

import unittest

from uso.corpus import synthetic
from uso.engine import Trace, compile_row
from uso.grammar import allowed
from uso.routing import Router
from uso.values import (
    MATH,
    TEMP,
    arithmetic,
    normalize,
    reference_value,
    restore,
    scalar,
)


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

    def test_each_scalar_alphabet(self):
        examples = [
            ("number", "", "+-0123456789"),
            ("number", "-1", "0123456789"),
            ("float", "12", "0123456789."),
            ("float", "12.", "0123456789"),
            ("date", "2024-02-2", "0123456789"),
            ("date", "2025-02-2", "012345678"),
            ("datetime", "2024-02-29", "T"),
            ("time", "23:59", ":Z+-"),
            ("duration", "P2DT3", "0123456789HMS."),
        ]
        for kind, prefix, legal in examples:
            with self.subTest(kind=kind, prefix=prefix):
                actual = {t for t in (*MATH, *TEMP) if allowed(kind, prefix, t)}
                self.assertEqual(actual, set(legal))
        self.assertFalse(allowed("compute", "", "HOURS("))
        self.assertFalse(allowed("compute", "1+", "DAYS(", "2024-01-01"))

    def test_grounded_prefix_choices_and_unicode(self):
        tok = Characters()
        doc = "cab cabc café"
        for raw in ("cab", "abc", "afé", ""):
            trace = compile_row(
                tok,
                {"document": doc, "schema": {"type": "string"}, "target": raw},
                2048,
            )
            for i, event in enumerate(e for e in trace.events if e.family == "string"):
                valid = {ord(c) + 1 for c in doc if raw[:i] + c in doc}
                self.assertEqual(set(event.choices), valid | {tok.eos_token_id})
        with self.assertRaisesRegex(ValueError, "literal"):
            compile_row(
                tok,
                {"document": doc, "schema": {"type": "string"}, "target": "bac"},
                2048,
            )

    def test_composite_training_and_inference_feedback(self):
        token = Characters()
        fields = {
            "clocks": {
                "type": "list",
                "items": {"type": "datetime", "reference_unit": "minutes"},
            },
            "allow": {"type": "boolean"},
            "label": {"type": "enum", "options": ["ready", "closed"]},
        }
        schema = {"type": "object", "fields": fields}
        row = {
            "document": "two clocks",
            "schema": schema,
            "reference_date": "2024-02-29T23:45:00+05:30",
            "target": {
                "clocks": ["2024-03-01T00:15:00+05:30", "2024-02-29T23:40:00+05:30"],
                "allow": True,
                "label": "ready",
            },
        }
        trace = compile_row(token, row, 4096)
        events = iter(trace.events)
        case = self

        class Replay(Trace):
            training = False

            def choose(self, event):
                expected = next(events)
                case.assertEqual(
                    (event.position, event.slot, event.choices, event.family),
                    (
                        expected.position,
                        expected.slot,
                        expected.choices,
                        expected.family,
                    ),
                )
                case.assertEqual(self.ids, trace.ids[: len(self.ids)])
                return expected.target

        driver = Replay({}, 4096)
        answer = Router(
            token, driver, row["document"], schema, row["reference_date"]
        ).field(schema)
        self.assertEqual(answer["clocks"], row["target"]["clocks"])
        context = token.decode(driver.ids)
        self.assertIn('<OFFSET>30="2024-03-01T00:15:00+05:30"<END_SLOT><ITEM>', context)
        self.assertIn('<CHOICE>[true,1.0]<END_SLOT><SLOT_START>"label"', context)
        self.assertEqual(answer["allow"]["options"], [True, False])
        self.assertIsNone(next(events, None))

    def test_reference_offsets_and_temporal_bins(self):
        anchor = "2024-02-29T23:45:00+05:30"
        self.assertEqual(arithmetic("MINUTES(30)", anchor), "2024-03-01T00:15:00+05:30")
        self.assertEqual(
            reference_value({"type": "time", "reference_unit": "minutes"}, anchor, 30),
            "00:15:00+05:30",
        )
        with self.assertRaisesRegex(ValueError, "reference_date"):
            compile_row(
                Characters(),
                {
                    "document": "tomorrow",
                    "schema": {"type": "date", "reference_unit": "days"},
                    "target": "2024-03-01",
                },
                2048,
            )
        date_spec = {
            "type": "estimate_temporal",
            "return_type": "date",
            "min": "2024-02-29",
            "max": "2024-03-01",
        }
        self.assertEqual(restore(date_spec, 0.1), "2024-02-29")
        self.assertEqual(restore(date_spec, 0.9), "2024-03-01")
        for spec in [
            {"type": "estimate", "min": 1, "max": 100, "scale": "log"},
            {
                "type": "estimate_temporal",
                "return_type": "date",
                "min": "1900-01-01",
                "max": "1900-03-01",
            },
            {
                "type": "estimate_temporal",
                "return_type": "datetime",
                "min": "2024-02-29T23:45",
                "max": "2024-03-01T00:45",
            },
            {
                "type": "estimate_temporal",
                "return_type": "time",
                "min": "01:00",
                "max": "22:00",
            },
        ]:
            values = [normalize(spec, restore(spec, i / 100)) for i in range(1, 100)]
            self.assertEqual(values, sorted(values))
            self.assertTrue(0 <= values[0] <= values[-1] <= 1)
