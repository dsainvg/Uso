"""Validate, deduplicate, publish and compare two grounded extraction corpora."""

import argparse
import hashlib
import json
import math
import random
import re
import zlib
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from uso.compact import BASE, REVISION, encode, supervised_slots
from uso.storage import new_directory, rows

WORDS = re.compile(r"\w+|[^\w\s]")
FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "because",
    "if",
    "then",
    "than",
    "as",
    "while",
    "since",
    "when",
    "before",
    "after",
    "with",
    "without",
    "under",
    "over",
    "from",
    "for",
    "by",
    "into",
    "to",
    "of",
    "at",
    "on",
    "in",
    "up",
    "off",
    "it",
    "its",
    "i",
    "me",
    "my",
    "our",
    "we",
    "you",
    "your",
    "yours",
    "he",
    "his",
    "she",
    "her",
    "they",
    "their",
    "them",
    "us",
    "this",
    "that",
    "these",
    "those",
    "who",
    "whom",
    "what",
    "which",
    "where",
    "how",
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "can",
    "could",
    "would",
    "should",
    "will",
    "may",
    "might",
    "must",
    "no",
    "nor",
    "not",
    "yet",
    "also",
    "just",
    "so",
    "still",
    "instead",
    "only",
    "now",
    "there",
    "some",
    "each",
    "any",
    "all",
    "both",
}


def norm(s):
    return " ".join(s.casefold().split())


def digest(s):
    return hashlib.sha256(norm(s).encode()).digest()


def masked(row):
    text = norm(row["document"])
    values = {norm(str(v)) for v in row["target"].values() if v is not None}
    for val in sorted(values, key=lambda v: (-len(v), v)):
        text = re.sub(r"(?<!\w)" + re.escape(val) + r"(?!\w)", " VALUE ", text)
    return re.sub(r"\d+(?:[.,:/-]\d+)*", " NUM ", text)


class NearDuplicates:
    """MinHash candidate retrieval followed by exact shingle Jaccard."""

    def __init__(self):
        rng = np.random.default_rng(913)
        self.a = rng.integers(0, 2**32, 48, dtype=np.uint64) | np.uint64(1)
        self.b = rng.integers(0, 2**32, 48, dtype=np.uint64)
        self.bands = defaultdict(list)
        self.shingles = []

    def accept(self, text):
        words = WORDS.findall(text)
        grams = {
            zlib.crc32(" ".join(words[i : i + 4]).encode())
            for i in range(max(1, len(words) - 3))
        }
        hashes = np.array(list(grams), dtype=np.uint64)[:, None]
        sig = (
            ((hashes * self.a + self.b) & np.uint64(0xFFFFFFFF))
            .min(axis=0)
            .astype("uint32")
        )
        bands = [(j, sig[j : j + 4].tobytes()) for j in range(0, 48, 4)]
        neighbors = {i for key in bands for i in self.bands.get(key, ())}
        for i in neighbors:
            old = self.shingles[i]
            if min(len(old), len(grams)) >= 0.72 * max(len(old), len(grams)):
                hits = sum(v in grams for v in old)
                if hits >= 0.72 * (len(grams) + len(old) - hits):
                    return False
        for key in bands:
            self.bands[key].append(len(self.shingles))
        self.shingles.append(array("I", grams))
        return True


def entropy(counter):
    total = sum(counter.values())
    return -sum(n / total * math.log2(n / total) for n in counter.values())


def diversity(path):
    # Equal numbers of documents and token positions in both corpora.
    docs = []
    for r in rows(path):
        tokens = WORDS.findall(r["document"].casefold())
        if len(tokens) >= 32:
            docs.append(tokens[:32])
    metrics = []
    for seed in (11, 17, 29, 43, 73):
        lexical = Counter()
        contexts = defaultdict(Counter)
        for tokens in random.Random(seed).sample(docs, 2000):
            classes = []
            for t in tokens:
                t = "<number>" if any(c.isdigit() for c in t) else t
                lexical[t] += 1
                classes.append(
                    "<content>" if t.isalpha() and t not in FUNCTION_WORDS else t
                )
            for i in range(2, len(classes)):
                contexts[tuple(classes[i - 2 : i])][classes[i]] += 1
        conditional = (
            sum(sum(d.values()) * entropy(d) for d in contexts.values()) / 60000
        )
        metrics.append((entropy(lexical), conditional))
    return {
        "lexical_bits_per_token": sum(a for a, _ in metrics) / 5,
        "next_class_bits_given_last_two": sum(b for _, b in metrics) / 5,
        "replicates": metrics,
        "eligible_documents": len(docs),
    }


def publish(root, original, mixed, previous, output):
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    blocked = {
        digest(r["document"])
        for f in (
            original / "dev.jsonl",
            original / "holdout.jsonl",
            mixed / "validation.jsonl",
            mixed / "test.jsonl",
            root / "llm_field_contrasts.jsonl",
        )
        for r in rows(f)
    }
    calibration = json.loads((root / "review-calibration.json").read_text())
    reviews = dict(rows(root / "reviews.jsonl"))
    seen = set()
    near = NearDuplicates()
    rejected = Counter()
    metrics = {}
    pools = defaultdict(list)
    for src in [root / "original/verified.jsonl", root / "imports.jsonl"]:
        for r in rows(src):
            pools[r["split"]].append(r)
    with new_directory(output) as dest:
        (dest / "contrast.jsonl").write_bytes(
            (root / "llm_field_contrasts.jsonl").read_bytes()
        )
        (dest / "LICENSE-Apache-2.0.txt").write_bytes(
            (root / "LICENSE-Apache-2.0.txt").read_bytes()
        )
        source_notes = {
            "Qwen/Qwen3-4B-Instruct-2507": "Fresh passages written on kgpsh-96-76 from concealed facts; blind answer reconstruction and separate model review.",
            "Agent-Ark/Toucan-1.5M": "Apache-2.0. English-language extraction projection of the SFT subset. Uses the first user request and only arguments supplied before a tool response.",
            "gretelai/synthetic_pii_finance_multilingual": "Apache-2.0. English synthetic excerpts. Grounded labels are anchored to unique adjacent wording; all financial identities are synthetic.",
            "contrast": "12 separately authored evaluation pairs. Both members must be fully correct for the pair to pass. They are excluded from training.",
            "diversity": "Five seeded samples of 2,000 documents per corpus; first 32 word/punctuation tokens per eligible document. Numbers are masked. For the structural metric, open-class words are masked and the preceding two classes condition prediction.",
        }
        (dest / "sources.json").write_text(json.dumps(source_notes, indent=2))
        for split in ("test", "validation", "train"):
            new = Counter()
            role_pairs = Counter()
            types = Counter()
            nulls = 0
            extra_dates = Counter()
            random.Random(split + "-v2").shuffle(pools[split])
            with (dest / f"{split}.jsonl").open("w", encoding="utf8") as stream:
                for r in pools[split]:
                    text = r["document"]
                    role_pair = (r["source"], *sorted(r["target"]))
                    cap = 500 if r["source"] == "Agent-Ark/Toucan-1.5M" else 750
                    if split == "train" and role_pairs[role_pair] >= cap:
                        rejected["frequent role pair"] += 1
                        continue
                    if (
                        r["source"] == "Agent-Ark/Toucan-1.5M"
                        and sum(
                            t in FUNCTION_WORDS for t in WORDS.findall(text.casefold())
                        )
                        < 3
                    ):
                        rejected["English request filter"] += 1
                        continue
                    key = digest(text)
                    if key in blocked or key in seen:
                        rejected["exact duplicate or protected document"] += 1
                        continue
                    if r["source"].startswith("Qwen/"):
                        if reviews[r["source_id"]] <= 0.5:
                            rejected["second model disagreement"] += 1
                            continue
                        invented = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)) - {
                            str(v) for v in r["target"].values()
                        }
                        if re.search(
                            r"role assignments?:|word count:|fact sheet|given facts|^here.s|\[insert",
                            text,
                            re.IGNORECASE,
                        ) or any(extra_dates[x] >= 5 for x in invented):
                            rejected["writer boilerplate"] += 1
                            continue
                        extra_dates.update(invented)
                    try:
                        requests = list(supervised_slots([r]))
                        if len(requests) != 2:
                            raise ValueError("two fields required")
                        for req in requests:
                            ids, loc, vs, _ = encode(tok, req, 512)
                            if req["target"] not in vs or not all(
                                0 <= a <= b < len(ids) for a, b in loc
                            ):
                                raise ValueError("unreachable span")
                    except ValueError:
                        rejected["unrepresentable or overlength"] += 1
                        continue
                    if not near.accept(masked(r)):
                        rejected["near duplicate"] += 1
                        continue
                    seen.add(key)
                    role_pairs[role_pair] += 1
                    new[r["source"]] += 1
                    r["sampling_group"] = "llm_documents"
                    for req in requests:
                        types[req["schema"]["type"]] += 1
                        nulls += req["target"] is None
                    print(
                        json.dumps(r, ensure_ascii=False, separators=(",", ":")),
                        file=stream,
                    )
            metrics[split] = {
                "sources": dict(new),
                "field_types": dict(types),
                "null_fields": nulls,
                "documents": sum(new.values()),
                "source_and_role_pairs": len(role_pairs),
            }
        metrics["rejected"] = dict(rejected)
        metrics["reviewer_controls"] = calibration
        metrics["diversity"] = {
            "previous": diversity(previous / "train.jsonl"),
            "llm": diversity(dest / "train.jsonl"),
        }
        (dest / "manifest.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "original", "mixed", "previous", "output"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(publish(**vars(parser.parse_args())), indent=2))
