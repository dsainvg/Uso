"""Streaming held-out metrics for student or independently generated predictions."""

import math
from collections import Counter, defaultdict
from itertools import pairwise, zip_longest

from .values import normalize, reference_offset, reference_value, scalar


def evaluate(records, predictions):
    sums, counts = Counter(), Counter()
    bins = defaultdict(lambda: [0, 0.0, 0.0])

    def add(metric, value):
        sums[metric] += value
        counts[metric] += 1

    def score(spec, gold, pred, row):
        kind = spec["type"]
        if gold is None or pred is None:
            add("presence_accuracy", (gold is None) == (pred is None))
            if gold is not None:
                add("missing_prediction", 1)
            return gold is None and pred is None
        add("presence_accuracy", 1)
        if kind == "object":
            scores = [
                score(child, gold[k], pred.get(k), row)
                for k, child in spec["fields"].items()
            ]
            return all(scores)
        if kind == "list":
            add("list_length_accuracy", len(pred) == len(gold))
            matches = [score(spec["items"], g, p, row) for g, p in zip(gold, pred)]
            return all(matches) and len(pred) == len(gold)
        if kind in ("boolean", "enum"):
            labels, probs = pred["options"], pred["probabilities"]
            correct = pred["value"] == gold
            add("decision_accuracy", correct)
            add(
                "brier",
                sum(
                    (p - float(label == gold)) ** 2
                    for p, label in zip(probs, labels, strict=True)
                ),
            )
            confidence = max(probs)
            b = bins[min(14, int(15 * confidence))]
            b[0] += 1
            b[1] += confidence
            b[2] += correct
            return correct
        if kind in ("estimate", "estimate_temporal", "forecast"):
            actual = gold if kind == "forecast" else [gold]
            values = pred if kind == "forecast" else [pred]
            for y, value in zip(actual, values, strict=True):
                qs = [normalize(spec, x) for x in value["quantiles"]]
                add("quantile_crossing", any(a > b for a, b in pairwise(qs)))
                y = y.get("observed") if isinstance(y, dict) else y
                if y is not None:
                    obs = normalize(spec, y)
                    add("coverage_80", qs[9] <= obs <= qs[89])
                    add(
                        "normalized_pinball",
                        sum(
                            max((i / 100) * (obs - q), (i / 100 - 1) * (obs - q))
                            for i, q in enumerate(qs, 1)
                        )
                        / 99,
                    )
            return True
        expected = scalar(spec, str(gold), row.get("reference_date"))
        if "reference_unit" in spec:
            anchor = row.get("reference_date")
            expected = reference_value(
                spec, anchor, reference_offset(spec, anchor, expected)
            )
        match = (
            isinstance(pred, (float, int))
            and math.isclose(pred, expected, rel_tol=1e-6)
            if isinstance(expected, (float, int))
            else expected == pred
        )
        add(kind + "_accuracy", match)
        if kind == "string":
            add("literal_substring_rate", pred in row["document"])
        return match

    for row, prediction in zip_longest(records, predictions):
        if (
            row is None
            or prediction is None
            or (row["source"], row["source_id"])
            != (prediction["source"], prediction["source_id"])
        ):
            raise ValueError("Predictions must match corpus order and IDs")
        if row["split"] not in ("test", "validation"):
            raise ValueError("Evaluation requires held-out examples")
        add("decode_failure", "error" in prediction)
        if "seconds" in prediction:
            add("latency_seconds", prediction["seconds"])
        if "error" not in prediction:
            score(row["schema"], row["target"], prediction["value"], row)
    result = {k: {"mean": sums[k] / n, "count": n} for k, n in counts.items()}
    if bins:
        result["ece_15"] = (
            sum(abs(conf - correct) for _, conf, correct in bins.values())
            / counts["decision_accuracy"]
        )
    return result
