"""Build a versioned supplement to the compact field-loss corpus."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from uso.storage import new_directory, rows

MASSIVE_REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"
# Each request names two roles, their shared vocabulary, and a third distractor role.
FAMILIES = {
    "route": (
        "city",
        "origin",
        "departure city",
        "destination",
        "arrival city",
        "stopover",
    ),
    "parcel": (
        "org",
        "sender",
        "sending company",
        "recipient",
        "receiving company",
        "courier",
    ),
    "shift": (
        "person",
        "outgoing",
        "person ending the shift",
        "incoming",
        "person taking over",
        "supervisor",
    ),
    "reservation": (
        "date",
        "original",
        "original reservation date",
        "revised",
        "revised reservation date",
        "request date",
    ),
    "maintenance": (
        "date",
        "inspection",
        "inspection date",
        "repair",
        "repair date",
        "filing date",
    ),
    "purchase": (
        "float",
        "quoted",
        "quoted price",
        "paid",
        "amount paid",
        "delivery charge",
    ),
    "reimbursement": (
        "float",
        "requested",
        "amount claimed",
        "approved",
        "amount approved",
        "processing fee",
    ),
    "inventory": (
        "number",
        "book",
        "quantity on the books",
        "counted",
        "physical count",
        "damaged units",
    ),
    "capacity": (
        "number",
        "requested",
        "places requested",
        "allocated",
        "places allocated",
        "waiting list size",
    ),
    "booking": (
        "boolean",
        "confirmed",
        "booking confirmed",
        "paid",
        "payment received",
        "reminder sent",
    ),
    "ticket": (
        "enum",
        "previous",
        "previous ticket status",
        "current",
        "current ticket status",
        "status of related ticket",
    ),
}
JOIN_DOMAIN = "warehouse_pick"
STATUS = ["open", "assigned", "pending", "resolved", "closed"]
PLACES = {
    "train": [
        "Boise, ID",
        "Madison, WI",
        "Bend, OR",
        "Tucson, AZ",
        "Boulder, CO",
        "Reno, NV",
        "Dover, DE",
        "Olympia, WA",
        "Duluth, MN",
        "Erie, PA",
        "Ithaca, NY",
        "Austin, TX",
    ],
    "validation": ["Eugene, OR", "Flagstaff, AZ", "Albany, NY", "Tacoma, WA"],
    "test": ["Chico, CA", "Helena, MT", "Salem, OR", "Buffalo, NY"],
}
STEMS = {
    "train": [
        "Cedar",
        "Elm",
        "Maple",
        "Alder",
        "Oak",
        "Juniper",
        "Willow",
        "Ash",
        "Birch",
        "Aspen",
        "Summit",
        "Pine",
        "River",
        "Harbor",
        "Iron",
    ],
    "validation": ["Copper", "Hazel", "Laurel", "Indigo"],
    "test": ["Cobalt", "Sage", "Spruce", "Linden"],
}
FIRST = {
    "train": [
        "Mira",
        "Morgan",
        "Ellis",
        "Robin",
        "Noor",
        "Devin",
        "Sasha",
        "Eden",
        "Remy",
        "Kit",
    ],
    "validation": ["Alex", "Jules", "Blake"],
    "test": ["Rowan", "Quinn", "Jamie"],
}
LAST = [
    "Chen",
    "Rao",
    "Kim",
    "Park",
    "Hill",
    "Gray",
    "Flores",
    "Singh",
    "Costa",
    "Bell",
]


def normalize(value):
    return " ".join(value.casefold().split())


def digest(doc):
    return hashlib.sha256(normalize(doc).encode()).digest()


def value(rng, kind, split):
    if kind == "city":
        place = rng.choice(PLACES[split])
        return place if rng.random() < 0.55 else place.split(",")[0]
    if kind == "org":
        return (
            rng.choice(STEMS[split])
            + " "
            + rng.choice(["Supply", "Works", "Foods", "Transit", "Press", "Services"])
        )
    if kind == "person":
        return rng.choice(FIRST[split]) + " " + rng.choice(LAST)
    if kind == "date":
        return (date(2020, 1, 1) + timedelta(days=rng.randrange(5000))).isoformat()
    if kind == "float":
        return rng.randrange(1, 200000) / 100
    if kind == "number":
        return rng.randrange(1, 2000)
    if kind == "boolean":
        return rng.choice([True, False])
    return rng.choice(STATUS)


def spec(kind, question, rng):
    scalar = "string" if kind in ("person", "org", "city") else kind
    result = {"type": scalar, "instructions": question}
    if kind == "enum":
        result["options"] = rng.sample(STATUS, len(STATUS))
    return result


def printed(v, rng):
    if isinstance(v, bool):
        return rng.choice(["yes", "true"]) if v else rng.choice(["no", "false"])
    if isinstance(v, float):
        return f"{v:,.2f}" if rng.random() < 0.5 else f"{v:.2f}"
    return str(v)


def clause(label, v, style, rng):
    text = (
        printed(v, rng)
        if v is not None
        else rng.choice(["unspecified", "not recorded", "unknown"])
    )
    return (
        f"{label}: {text}",
        f"The {label} is {text}.",
        f"{label} = {text}",
        f"Q: {label}? A: {text}.",
        f"Under '{label}' the entry reads {text}.",
        f"{text} is recorded against the field '{label}'.",
    )[style]


def synthetic(rng, domain, split):
    organization = value(rng, "org", split)
    contact = value(rng, "person", split)
    style = (
        rng.randrange(4) if split == "train" else (4 if split == "validation" else 5)
    )
    if domain == JOIN_DOMAIN:
        products = rng.sample(
            [
                "bolts",
                "brackets",
                "bearings",
                "rollers",
                "clamps",
                "washers",
                "hinges",
                "pins",
            ],
            3,
        )
        quantities = rng.sample(range(1, 240), 3)
        selected = rng.randrange(3)
        label = products[selected]
        phrases = [
            f"{name}: {n} units" for name, n in zip(products, quantities, strict=True)
        ]
        rng.shuffle(phrases)
        marker = (
            f"Pick {label}.",
            f"Dispatch requests {label}.",
            f"Selected item = {label}.",
            f"Which item ships? {label}.",
            f"The item marked for dispatch is {label}.",
            f"{label} is the only item authorized for dispatch.",
        )[style]
        phrases.insert(rng.randrange(4), marker)
        fields = {
            "item": spec("string", "Which item is selected for dispatch?", rng),
            "quantity": spec(
                "number", "Return the units listed for the selected item.", rng
            ),
        }
        target = {"item": label, "quantity": quantities[selected]}
    else:
        kind, a, left, b, right, other = FAMILIES[domain]
        first, second, noise = (value(rng, kind, split) for _ in range(3))
        if rng.random() < 0.08:
            second = first
        target = {
            a: first if rng.random() >= 0.12 else None,
            b: second if rng.random() >= 0.12 else None,
        }
        fields = {
            k: spec(kind, rng.choice([f"Return the {s}.", f"What is the {s}?"]), rng)
            for k, s in [(a, left), (b, right)]
        }
        phrases = [
            clause(s, v, style, rng)
            for s, v in [(left, target[a]), (right, target[b]), (other, noise)]
            if v is not None or rng.random() < 0.5
        ]
        # Include natural directional language as well as labeled field layouts.
        if (
            domain in ("route", "parcel", "shift")
            and all(v is not None for v in target.values())
            and rng.random() < 0.6
        ):
            wording = {
                "route": [
                    "Leave {a} for {b}.",
                    "Arrive in {b} after leaving {a}.",
                    "From {a} to {b}.",
                    "{b} is the destination of the trip from {a}.",
                    "Departing {a}, we head into {b}.",
                    "The journey ends in {b} and begins in {a}.",
                ],
                "parcel": [
                    "{a} shipped a box to {b}.",
                    "{b} received a shipment from {a}.",
                    "From {a}, deliver to {b}.",
                    "Delivery to {b} originated with {a}.",
                    "{a} dispatched the parcel addressed to {b}.",
                    "The package for {b} was sent by {a}.",
                ],
                "shift": [
                    "{a} handed over to {b}.",
                    "{b} relieved {a}.",
                    "Taking over from {a} is {b}.",
                    "{b} replaces {a} on duty.",
                    "{a} signed off as {b} took charge.",
                    "On duty next is {b}, following {a}.",
                ],
            }
            phrases = [
                wording[domain][style].format(a=first, b=second),
                clause(other, noise, style, rng),
            ]
        rng.shuffle(phrases)
    phrases.insert(
        rng.randrange(len(phrases) + 1), f"{organization} log filed by {contact}."
    )
    return {
        "document": rng.choice(["\n", " | ", " "]).join(phrases),
        "domain": domain,
        "schema": {"type": "object", "fields": fields},
        "target": target,
    }


def massive(path, split):
    for r in rows(path):
        tags = re.findall(r"\[\s*(\w+)\s*:\s*([^\[\]]+?)\s*\]", r["annot_utt"])
        counts = Counter(k for k, _ in tags)
        matches = [
            (k, v)
            for k, v in tags
            if counts[k] == 1
            and v in r["utt"]
            and len(re.findall(r"\w+|[^\w\s]", v)) <= 8
        ]
        if len(matches) < 2:
            continue
        rng = random.Random(f"massive/{r['id']}")
        values = dict(rng.sample(matches, 2))
        fields = {
            k: {
                "type": "string",
                "instructions": "Copy the " + k.replace("_", " ") + " as written.",
            }
            for k in values
        }
        yield {
            "document": r["utt"],
            "schema": {"type": "object", "fields": fields},
            "target": values,
            "domain": "massive",
            "source": "AmazonScience/massive/en-US",
            "source_id": str(r["id"]),
            "split": split,
            "revision": MASSIVE_REVISION,
            "license": "CC-BY-4.0",
        }


def write_unique(record, stream, seen, counts):
    key = digest(record["document"])
    if key in seen:
        return
    seen.add(key)
    print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=stream)
    counts[record["domain"]] += 1


def build(raw, original, mixed, output, size):
    seen = {
        digest(r["document"])
        for f in [
            original / "pairs.jsonl",
            original / "dev.jsonl",
            original / "holdout.jsonl",
            mixed / "train.jsonl",
            mixed / "validation.jsonl",
            mixed / "test.jsonl",
        ]
        for r in rows(f)
    }
    summary = {}
    with new_directory(output) as dest:
        for split in ("test", "validation", "train"):
            rng = random.Random("expanded-v1/" + split)
            counts = Counter()
            with (dest / f"{split}.jsonl").open("w", encoding="utf8") as f:
                for r in massive(raw / f"{split}.jsonl", split):
                    write_unique(r, f, seen, counts)
                for domain in [*FAMILIES, JOIN_DOMAIN]:
                    while counts[domain] < (size if split == "train" else 200):
                        r = synthetic(rng, domain, split)
                        r.update(
                            source="uso/expanded-v1",
                            source_id=f"{split}/{domain}/{counts[domain]}",
                            split=split,
                        )
                        write_unique(r, f, seen, counts)
            summary[split] = dict(counts)
        (dest / "manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("raw", "original", "mixed", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--per-domain", type=int, default=20000)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.raw, args.original, args.mixed, args.output, args.per_domain),
            indent=2,
        )
    )
