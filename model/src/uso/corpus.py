"""Deterministic corpus adapters. All inputs are user-selected local files."""

import csv
import hashlib
import json
import math
import random
import re
from datetime import date, timedelta
from itertools import islice
from pathlib import Path

from .values import arithmetic


def row(source, key, split, doc, schema, target):
    return {
        "source": source,
        "source_id": str(key),
        "split": split,
        "document": doc,
        "schema": schema,
        "target": target,
    }


def partition(key):
    bucket = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:4], "big") % 100
    return "test" if bucket >= 95 else "validation" if bucket >= 90 else "train"


def synthetic(count, split, seed):
    for i in range(count):
        key = f"{seed}/{split}/{i}"
        rng = random.Random(key)
        days = rng.randint(1, 90)
        issued = date(2010, 1, 1) + timedelta(days=rng.randrange(7305))
        qty, price = rng.randint(1, 30), rng.randint(1, 100)
        name = rng.choice(["Pens", "Bolts", "Cases", "Clips"])
        missing = i % 4 == 0
        doc = f"Invoice {key}. Issued {issued}. Net {days} days."
        if not missing:
            doc += f" Line item: {name}, quantity {qty}, at {price} dollars each."
        fields = {
            "due": {"type": "date", "reference_unit": "days"},
            "terms": {"type": "duration", "unit": "days"},
            "items": {
                "type": "list",
                "items": {
                    "type": "object",
                    "fields": {
                        "name": {"type": "string"},
                        "quantity": {"type": "number"},
                        "total": {"type": "compute"},
                    },
                },
            },
            "over_100": {"type": "boolean"},
        }
        target = {
            "due": (issued + timedelta(days=days)).isoformat(),
            "terms": f"P{days}D",
            "items": []
            if missing
            else [{"name": name, "quantity": qty, "total": f"{qty}*{price}"}],
            "over_100": None if missing else qty * price > 100,
        }
        order = list(fields)
        rng.shuffle(order)
        schema = {"type": "object", "fields": {k: fields[k] for k in order}}
        if i % 5 == 1:
            history = [rng.randrange(12, 42) for _ in range(6)]
            doc = "Daily orders (oldest first): " + json.dumps(history)
            schema = {
                "type": "object",
                "fields": {
                    "typical": {"type": "estimate", "min": 0, "max": 60},
                    "next_days": {
                        "type": "forecast",
                        "min": 0,
                        "max": 60,
                        "horizon": 3,
                    },
                },
            }
            target = {
                "typical": sum(history) / len(history),
                "next_days": [rng.randrange(12, 42) for _ in range(3)],
            }
        elif i % 5 == 2:
            doc = f"Shipment {key} leaves at 09:30:00 on {issued}. Arrival usually takes two to four hours."
            schema = {
                "type": "object",
                "fields": {
                    "departure": {"type": "time"},
                    "timestamp": {"type": "datetime"},
                    "arrival": {
                        "type": "estimate_temporal",
                        "return_type": "time",
                        "min": "09:30:00",
                        "max": "18:30:00",
                    },
                },
            }
            target = {
                "departure": "09:30:00",
                "timestamp": f"{issued}T09:30:00",
                "arrival": f"{rng.randint(11, 13):02}:30:00",
            }
        elif i % 5 == 3:
            doc = f"Ticket {key}: billed twice for {price}.50 dollars."
            schema = {
                "type": "object",
                "fields": {
                    "team": {"type": "enum", "options": ["billing", "shipping"]},
                    "summary": {"type": "text"},
                    "amount": {"type": "float", "precision": 2},
                },
            }
            target = {
                "team": "billing",
                "summary": "Duplicate charge",
                "amount": f"{price}.50",
            }
        elif i % 5 == 4:
            items = [
                (rng.choice(["Pens", "Bolts", "Clips"]), rng.randint(1, 5))
                for _ in range(6)
            ]
            doc = "Ordered inventory entries: " + json.dumps(items)
            schema = {
                "type": "list",
                "instructions": "Names with quantity above two, ordered by highest quantity, deduplicated. Keep at most two.",
                "items": {"type": "string"},
            }
            target = list(
                dict.fromkeys(
                    k for k, v in sorted(items, key=lambda item: -item[1]) if v > 2
                )
            )[:2]
        yield {
            **row("synthetic-v1", key, split, doc, schema, target),
            "reference_date": issued.isoformat(),
        }


def clinc(path, split):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = sorted({label for _, label in data["train"]})
    upstream = "val" if split == "validation" else split
    for part in (upstream, "oos_" + upstream):
        for i, (text, label) in enumerate(data[part]):
            rng = random.Random(f"CLINC150/{part}/{i}")
            options = rng.sample([x for x in labels if x != label], 7)
            options.append(
                label
                if label != "oos"
                else rng.choice([x for x in labels if x not in options])
            )
            rng.shuffle(options)
            yield row(
                "CLINC150",
                f"{part}/{i}",
                split,
                text,
                {"type": "enum", "options": options},
                None if label == "oos" else label,
            )


def expression(program):
    previous = []
    ops = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
    for step in program.split("),"):
        match = re.fullmatch(r"\s*(\w+)\(([^,]+),\s*([^()]+)\)?\s*", step)
        if not match or match[1] not in ops:
            raise ValueError("Unsupported FinQA program")
        args = []
        for arg in match.groups()[1:]:
            arg = arg.strip()
            if arg.startswith("#"):
                arg = previous[int(arg[1:])]
            elif arg.startswith("const_"):
                arg = arg[6:].replace("m", "-")
            elif arg.endswith("%"):
                arg = f"({arg[:-1]}/100)"
            args.append(arg)
        previous.append(f"({args[0]}{ops[match[1]]}{args[1]})")
    return previous[-1]


def finqa(path, split):
    for item in json.loads(Path(path).read_text(encoding="utf-8")):
        qa = item["qa"]
        try:
            expr = expression(qa["program"])
            if not math.isclose(
                arithmetic(expr), float(qa["exe_ans"]), rel_tol=1e-4, abs_tol=1e-4
            ):
                continue
        except (ValueError, TypeError, ArithmeticError, SyntaxError, IndexError):
            continue
        doc = "\n".join(
            [
                *item["pre_text"],
                *(" | ".join(r) for r in item["table"]),
                *item["post_text"],
                qa["question"],
            ]
        )
        yield row(
            "FinQA",
            item["id"],
            split,
            doc,
            {"type": "compute", "instructions": qa["question"]},
            expr,
        )


def tabfact(path, split):
    root = Path(path)
    split_id = "val" if split == "validation" else split
    selected = set(json.loads((root / "data" / f"{split_id}_id.json").read_text()))
    for annotation in sorted((root / "collected_data").glob("*.json")):
        for table, (statements, labels, caption) in json.loads(
            annotation.read_text(encoding="utf8")
        ).items():
            if table not in selected:
                continue
            contents = (root / "data" / "all_csv" / table).read_text(encoding="utf8")
            for i, (statement, label) in enumerate(
                zip(statements, labels, strict=True)
            ):
                doc = f"{caption}\n{contents}\nClaim: {statement}"
                yield row(
                    "TabFact",
                    f"{annotation.stem}/{table}/{i}",
                    split,
                    doc,
                    {
                        "type": "boolean",
                        "instructions": "Does the table support the claim?",
                    },
                    bool(int(label)),
                )


def m4(path, split, horizon=3):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for record in islice(csv.reader(f), 1, None):
            if partition(record[0]) != split:
                continue
            series = [float(x) for x in record[1:] if x.strip()]
            for end in range(12, len(series) - horizon + 1, max(horizon, 12)):
                prefix = series[max(0, end - 48) : end]
                future = series[end : end + horizon]
                span = max(max(prefix) - min(prefix), 1.0)
                lo, hi = min(prefix) - 4 * span, max(prefix) + 4 * span
                if all(lo <= v <= hi for v in future):
                    yield row(
                        "M4",
                        f"{record[0]}/{end}",
                        split,
                        json.dumps(prefix),
                        {"type": "forecast", "horizon": horizon, "min": lo, "max": hi},
                        future,
                    )


def tlc(path, split):
    import pyarrow.parquet as pq

    columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "fare_amount"]
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
        for r in batch.to_pylist():
            n += 1
            start, end, fare = (r[col] for col in columns)
            if start is None or end is None or fare is None or not math.isfinite(fare):
                continue
            seconds = int((end - start).total_seconds())
            if not 0 < seconds < 86400:
                continue
            doc = f"Pickup {start.isoformat()}. Dropoff {end.isoformat()}. Fare {fare:.2f}."
            schema = {
                "type": "object",
                "fields": {
                    "pickup": {"type": "datetime"},
                    "elapsed": {"type": "duration", "unit": "minutes"},
                    "fare": {"type": "float", "precision": 2},
                },
            }
            yield row(
                "NYC-TLC",
                f"{Path(path).name}/{n}",
                split,
                doc,
                schema,
                {
                    "pickup": start.isoformat(),
                    "elapsed": f"PT{seconds}S",
                    "fare": f"{fare:.2f}",
                },
            )
            yield row(
                "NYC-TLC",
                f"{Path(path).name}/{n}/arrival",
                split,
                f"Pickup {start.isoformat()}. Estimate arrival.",
                {
                    "type": "estimate_temporal",
                    "return_type": "datetime",
                    "min": start.isoformat(),
                    "max": (start + timedelta(days=1)).isoformat(),
                },
                end.isoformat(),
            )


def trips(path, split):
    source = (r for r in tlc(path, split) if r["schema"]["type"] == "object")
    group_index = 0
    while group := list(islice(source, 4)):
        doc = "\n".join(r["document"] for r in group)
        fares = [r["target"]["fare"] for r in group]
        missing = group_index % 4 == 0
        group_index += 1
        schema = {
            "type": "object",
            "fields": {
                "fares": {"type": "list", "items": {"type": "float", "precision": 2}},
                "total": {"type": "compute"},
                "driver": {"type": "string"},
            },
        }
        if not missing:
            doc += "\nDriver alias: Blue"
        yield row(
            "NYC-TLC-groups",
            group[0]["source_id"],
            split,
            doc,
            schema,
            {
                "fares": fares,
                "total": "+".join(fares),
                "driver": None if missing else "Blue",
            },
        )
