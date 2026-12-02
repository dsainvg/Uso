"""Prepare mixed-domain compact-head supervision from local public corpus files."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from .compact import KINDS, candidates, supervised_slots
from .corpus import clinc
from .storage import new_directory, rows

# (record, entity, count, decimal, date, flag, category, vocabulary, categories)
DOMAINS = (
    (
        "library loan",
        "title",
        "copies",
        "late fee",
        "return date",
        "renewed",
        "section",
        "Winter Atlas|Quiet Harbor|Stone Garden|The Amber Sky",
        "fiction|history|science",
    ),
    (
        "rail booking",
        "destination",
        "passengers",
        "fare",
        "departure date",
        "confirmed",
        "class",
        "Maple Junction|North Vale|Harbor Point|Pine Crossing",
        "standard|sleeper|first",
    ),
    (
        "inventory transfer",
        "material",
        "units received",
        "unit weight",
        "receipt date",
        "inspected",
        "warehouse",
        "Steel washers|Cotton cord|Brass hinges|Blue panels",
        "north|south|central",
    ),
    (
        "service ticket",
        "component",
        "affected devices",
        "downtime hours",
        "opening date",
        "resolved",
        "queue",
        "Print server|Display panel|Battery pack|Network switch",
        "hardware|software|network",
    ),
    (
        "sports meet",
        "venue",
        "entrants",
        "distance",
        "event date",
        "indoors",
        "event",
        "River Field|Oak Stadium|Hill Arena|Lake Park",
        "relay|sprint|hurdles",
    ),
    (
        "workshop booking",
        "course",
        "attendees",
        "entry fee",
        "session date",
        "accessible",
        "track",
        "Color Theory|Studio Lighting|Sound Design|Field Notes",
        "introductory|advanced|open",
    ),
    (
        "parcel dispatch",
        "recipient",
        "packages",
        "weight",
        "shipping date",
        "delivered",
        "carrier",
        "Willow Studio|Orchid Works|Elm Trading|Fern Supply",
        "courier|postal|freight",
    ),
    (
        "room reservation",
        "property",
        "guests",
        "nightly rate",
        "arrival date",
        "prepaid",
        "room class",
        "Lake Lodge|Bay House|Pine Hotel|Garden Inn",
        "single|double|suite",
    ),
)


def bucket(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def generated(count, split, seed):
    rng = random.Random(f"mixed-v1/{split}/{seed}")
    for i in range(count):
        domain, *settings = rng.choice(DOMAINS)
        labels = settings[:6]
        names, options = [s.split("|") for s in settings[6:]]
        idx = i % 6
        # Distinct record IDs keep duplicate visible business values possible.
        record_id = f"{split[:1]}-{seed}-{i}"
        selected = range(6) if i % 23 == 0 else (idx,)
        fields = {
            labels[k]: {
                "type": KINDS[k],
                "instructions": rng.choice(
                    ("Return the {}.", "What is the {}?", "Find the {} in this record.")
                ).format(labels[k]),
            }
            for k in selected
        }
        if 5 in selected:
            fields[labels[5]]["options"] = rng.sample(options, len(options))
        lines = []
        targets = []
        for _ in range(rng.randint(2, 3) if len(fields) > 1 else 1):
            vals = [
                rng.choice(names),
                rng.randint(1, 240),
                rng.randrange(1, 25000) / 100,
                (date(2021, 1, 1) + timedelta(days=rng.randrange(3500))).isoformat(),
                rng.choice([True, False]),
                rng.choice(options),
            ]
            facts = []
            for k, (key, v) in enumerate(zip(labels, vals)):
                if rng.random() < 0.09:
                    vals[k] = None
                    continue
                printed = (
                    rng.choice(["yes", "true", "confirmed"])
                    if v is True
                    else rng.choice(["no", "false", "denied"])
                    if v is False
                    else str(v)
                )
                facts.append(
                    rng.choice(
                        [
                            f"{key}: {printed}",
                            f"The {key} is {printed}",
                            f"{key} = {printed}",
                        ]
                    )
                )
            facts.append(f"Previous {labels[1]}: {rng.randint(1, 240)}")
            rng.shuffle(facts)
            lines.append(
                f"{domain} {record_id}. " + rng.choice(["; ", ". ", " | "]).join(facts)
            )
            targets.append({labels[k]: vals[k] for k in selected})
        grouped = len(fields) > 1
        record = {
            "document": "\n".join(lines),
            "schema": {"type": "list", "items": {"type": "object", "fields": fields}}
            if grouped
            else fields[labels[idx]],
            "target": targets if grouped else targets[0][labels[idx]],
            "source": domain,
            "source_id": record_id,
            "split": split,
        }
        yield record


def squad(path, split):
    for article in json.loads(path.read_text(encoding="utf8"))["data"]:
        if split != "train" and (bucket(article["title"]) % 2 == 0) != (
            split == "validation"
        ):
            continue
        for para in article["paragraphs"]:
            doc = para["context"]
            if len(doc) > 800:
                continue
            for q in para["qas"]:
                value = q["answers"][0]["text"]
                kind = (
                    "number"
                    if re.fullmatch(r"[0-9]+", value)
                    else "float"
                    if re.fullmatch(r"[0-9]+\.[0-9]+", value)
                    else "string"
                )
                target = (
                    int(value)
                    if kind == "number"
                    else float(value)
                    if kind == "float"
                    else value
                )
                spec = {"type": kind, "instructions": q["question"]}
                if any(v == target for _, _, v in candidates(doc, spec)):
                    yield {
                        "source": "SQuAD-v1.1",
                        "source_id": q["id"],
                        "split": split,
                        "document": doc,
                        "schema": spec,
                        "target": target,
                    }


def natural(raw, split):
    yield from clinc(raw / "clinc.json", split)
    yield from squad(
        raw / ("squad-train.json" if split == "train" else "squad-dev.json"), split
    )
    for i, r in enumerate(
        rows(
            raw
            / ("boolq-train.jsonl" if split == "train" else "boolq-validation.jsonl")
        )
    ):
        doc = r["passage"]
        if len(doc) > 1100 or (
            split != "train" and (bucket(doc) % 2 == 0) != (split == "validation")
        ):
            continue
        yield {
            "source": "BoolQ",
            "source_id": f"{split}/{i}",
            "split": split,
            "document": doc,
            "schema": {"type": "boolean", "instructions": r["question"]},
            "target": r["answer"],
        }


def prepare(raw, dest, count):
    seen_docs = set()
    with new_directory(dest) as d:
        manifest = {}
        for split in ("test", "validation", "train"):
            rng = random.Random(split)
            records = list(natural(raw, split))
            records = [r for r in records if r["document"] not in seen_docs]
            seen_docs.update(r["document"] for r in records)
            if split != "train":
                rng.shuffle(records)
                per = Counter()
                selected = []
                for r in records:
                    key = r["source"], r["schema"]["type"]
                    if per[key] < 160:
                        selected.append(r)
                        per[key] += 1
                records = selected
            sizes = Counter()
            with (d / f"{split}.jsonl").open("w", encoding="utf8") as out:
                from itertools import chain

                for r in chain(
                    records, generated(count if split == "train" else 360, split, 41)
                ):
                    for slot in supervised_slots([r]):
                        slot = {
                            **slot,
                            "source": r["source"],
                            "source_id": r["source_id"],
                            "split": split,
                        }
                        print(
                            json.dumps(slot, ensure_ascii=False, separators=(",", ":")),
                            file=out,
                        )
                        sizes[(r["source"], slot["schema"]["type"])] += 1
            manifest[split] = {"/".join(k): v for k, v in sorted(sizes.items())}
            print(split, sum(sizes.values()), flush=True)
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--count", type=int, default=360000)
    args = p.parse_args()
    prepare(args.raw, args.dest, args.count)
