"""Project published LLM-authored documents into pairs of grounded scalar fields."""

import ast
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

TOUCAN = "Agent-Ark/Toucan-1.5M"
TOUCAN_REV = "0df3cf37f2abefb380370cfb02eabea2a35ae782"
GRETEL = "gretelai/synthetic_pii_finance_multilingual"
GRETEL_REV = "0d815fcd7f2077abb724dbb5e378ad5e8bf1acb6"
LABELS = {
    "name",
    "company",
    "date",
    "time",
    "street_address",
    "first_name",
    "last_name",
    "customer_id",
    "employee_id",
    "date_time",
}


def partition(group):
    bucket = int.from_bytes(hashlib.sha256(group.encode()).digest()[:4], "big") % 100
    return "test" if bucket < 5 else "validation" if bucket < 10 else "train"


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        yield from batch.to_pylist()


def parse(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return ast.literal_eval(value)


def pack(doc, split, fields, source, rev, key, topic):
    return {
        "document": doc,
        "split": split,
        "source": source,
        "revision": rev,
        "source_id": str(key),
        "license": "Apache-2.0",
        "domain": topic,
        "schema": {"type": "object", "fields": {k: f for k, f, _ in fields}},
        "target": {k: v for k, _, v in fields},
    }


def gretel(path, official_split):
    columns = ["index", "language", "document_type", "generated_text", "pii_spans"]
    for r in parquet_rows(path, columns):
        if r["language"] != "English":
            continue
        doc = r["generated_text"]
        # Choose one contiguous excerpt per upstream document. Keep whole lines
        # where possible and derive offsets in the original, never from a summary.
        mentions = [
            s
            for s in json.loads(r["pii_spans"])
            if s["label"] in LABELS and 0 <= s["start"] < s["end"] <= len(doc)
        ]
        if len(mentions) < 2:
            continue
        rng = random.Random("gretel/" + str(r["index"]))
        anchors = list(mentions)
        rng.shuffle(anchors)
        for anchor in anchors[:8]:
            start = max(0, anchor["start"] - 330)
            if start:
                boundary = re.search(r"(?:[.!?]\s+|\n+)", doc[start : anchor["start"]])
                if not boundary:
                    continue
                start += boundary.end()
            end = min(len(doc), start + 970)
            if end < len(doc):
                boundaries = list(re.finditer(r"[.!?](?=\s)|\n+", doc[start:end]))
                if not boundaries:
                    continue
                end = start + boundaries[-1].end()
            raw_excerpt = doc[start:end]
            excerpt = raw_excerpt.strip()
            excerpt_start = start + len(raw_excerpt) - len(raw_excerpt.lstrip())
            options = defaultdict(dict)
            for m in mentions:
                if start <= m["start"] < m["end"] <= end:
                    options[m["label"]][doc[m["start"] : m["end"]]] = (
                        m["start"] - excerpt_start
                    )
            fields = []
            for label, values in options.items():
                if len(values) != 1:
                    continue
                v = next(iter(values))
                if (
                    not v.strip()
                    or v.strip() != v
                    or len(re.findall(r"\w+|[^\w\s]", v)) > 8
                ):
                    continue
                # The annotations may omit another entity of the same type.
                # Identify the intended mention using a unique adjacent phrase.
                pos = values[v]
                if pos < 0 or not excerpt.startswith(v, pos):
                    continue
                words = list(re.finditer(r"\S+", excerpt[:pos]))
                if len(words) < 2:
                    continue
                clue = excerpt[words[-min(5, len(words))].start() : pos].strip()
                if (
                    len(clue) < 5
                    or len(clue) > 85
                    or excerpt.casefold().count(clue.casefold()) != 1
                ):
                    continue
                f = {
                    "type": "string",
                    "instructions": f"Copy the {label.replace('_', ' ')} immediately following “{clue}”.",
                }
                fields.append((label, f, v))
            rng.shuffle(fields)
            if len(fields) >= 2 and fields[0][2] != fields[1][2] and excerpt:
                split = (
                    "test"
                    if official_split == "test"
                    else (
                        "validation"
                        if partition(str(r["index"])) == "validation"
                        else "train"
                    )
                )
                yield pack(
                    excerpt,
                    split,
                    fields[:2],
                    GRETEL,
                    GRETEL_REV,
                    r["index"],
                    "financial_documents",
                )
                break


def first_calls(messages):
    calls = []
    for m in messages[1:]:
        role = m["role"]
        if role in ("tool_response", "tool", "user", "function"):
            break
        if role == "tool_call":
            try:
                obj = parse(m["content"])
                args = parse(obj["arguments"])
            except (ValueError, SyntaxError, KeyError, TypeError):
                continue
            if isinstance(args, dict):
                calls.append((obj["name"], args))
    return calls


def literal_value(v, doc):
    if (
        isinstance(v, str)
        and 1 < len(v) < 90
        and len(re.findall(r"\w+|[^\w\s]", v)) <= 8
    ):
        hit = re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", doc, re.IGNORECASE)
        if hit:
            raw = hit[0]
            return (
                "date" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw) else "string"
            ), raw
    if (
        type(v) in (int, float)
        and math.isfinite(v)
        and re.search(r"(?<![\w.,+-])" + re.escape(str(v)) + r"(?!\w|[.,-]\d)", doc)
    ):
        return ("number" if type(v) is int else "float"), v
    return None


def toucan(path):
    for r in parquet_rows(path, ["uuid", "messages", "tools"]):
        msgs = json.loads(r["messages"])
        if not msgs or msgs[0]["role"] != "user":
            continue
        doc = msgs[0]["content"]
        if not isinstance(doc, str) or not 8 <= len(doc.split()) <= 170 or "```" in doc:
            continue
        calls = first_calls(msgs)
        if not calls:
            continue
        tools = {
            t["function"]["name"]: t["function"]
            for t in json.loads(r["tools"])
            if "function" in t
        }
        options = {}
        conflicts = set()
        for op, args in calls:
            if op not in tools:
                continue
            for key, v in args.items():
                role = (op, key)
                if role in options and options[role][0] != v:
                    conflicts.add(role)
                prop = tools[op].get("parameters", {}).get("properties", {}).get(key)
                if not isinstance(prop, dict):
                    continue
                options[role] = (v, prop)
        fields = []
        for (op, k), (v, prop) in options.items():
            if (op, k) in conflicts or k in (
                "query",
                "prompt",
                "sql",
                "code",
                "command",
                "password",
                "api_key",
                "token",
            ):
                continue
            hit = literal_value(v, doc)
            if not hit:
                continue
            kind, v = hit
            label = prop.get("description") or k.replace("_", " ")
            if not isinstance(label, str) or len(label) > 240:
                continue
            op_words = re.sub(r"[-_.]+", " ", op)
            fields.append(
                (
                    k,
                    {
                        "type": kind,
                        "instructions": f"For {op_words}, extract {k.replace('_', ' ')}. {label}",
                    },
                    v,
                )
            )
        rng = random.Random(r["uuid"])
        rng.shuffle(fields)
        if len(fields) < 2:
            continue
        first = fields[0]
        second = next(
            (f for f in fields[1:] if f[0] != first[0] and f[2] != first[2]), None
        )
        if second:
            # Every occurrence of this full user request belongs to the same split.
            split = partition(" ".join(doc.casefold().split()))
            yield pack(
                doc,
                split,
                [first, second],
                TOUCAN,
                TOUCAN_REV,
                r["uuid"],
                "service_requests",
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    with (root / "imports.jsonl").open("w", encoding="utf8") as out:
        for file in sorted(root.glob("toucan-*.parquet")):
            for row in toucan(file):
                print(json.dumps(row, ensure_ascii=False), file=out)
        for split in ("train", "test"):
            for row in gretel(root / f"gretel-{split}.parquet", split):
                print(json.dumps(row, ensure_ascii=False), file=out)
