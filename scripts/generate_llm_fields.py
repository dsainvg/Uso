"""Write original documents from private fact sheets, then blind-read their fields."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
from build_field_corpus import FAMILIES, STATUS, normalize, spec, value
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
GENRES = {
    "train": [
        "hurried text exchange",
        "short narrative",
        "email reply",
        "voice note transcript",
        "handover note",
        "forum question",
        "briefing to a colleague",
        "phone message",
    ],
    "validation": ["dispatcher's diary", "meeting recap"],
    "test": ["interview excerpt", "correction sent to the editor"],
}
DEVICES = [
    "correct an earlier misunderstanding",
    "mention a rejected alternative",
    "put an event out of chronological order",
    "contrast two parties' responsibilities",
    "distinguish a proposal from the final decision",
    "mention a plausible distraction indirectly",
    "refer back to something introduced earlier",
    "use negation to exclude the wrong interpretation",
]


def plan(i, domain, split):
    rng = random.Random(f"writer-3/{i}/{domain}/{split}")
    kind, a, left, b, right, other = FAMILIES[domain]
    vals = [value(rng, kind, split) for _ in range(3)]
    if kind != "boolean":
        while vals[1] == vals[0]:
            vals[1] = value(rng, kind, split)
        while vals[2] in vals[:2]:
            vals[2] = value(rng, kind, split)
    if rng.random() < 0.18:
        vals[rng.randrange(2)] = None
    fields = {
        k: spec(kind, "What is the " + label + "?", rng)
        for k, label in [(a, left), (b, right)]
    }
    facts = list(zip([left, right, other], vals, strict=True))
    rng.shuffle(facts)
    genre, device = rng.choice(GENRES[split]), rng.choice(DEVICES)
    brief = (
        f"Invent a vivid, believable {genre} about {domain}. In 25-65 words, {device}. "
        "Weave the facts below into original English prose. Vary sentence structure and voice. "
        "Use given names, ISO dates and numbers exactly. A null means that fact is unknown. "
        "Make role assignments unambiguous. Return only the document, no heading, no JSON, no list. "
        + json.dumps(dict(facts))
    )
    row = {
        "domain": domain,
        "schema": {"type": "object", "fields": fields},
        "target": dict(zip([a, b], vals[:2], strict=True)),
        "source": MODEL,
        "revision": REVISION,
        "source_id": f"local/{split}/{i}/{domain}",
        "split": split,
        "genre": genre,
        "writing_instruction": device,
    }
    return row, brief, vals[2]


@torch.inference_mode()
def generate(model, tok, messages, length, sample):
    prompts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages
    ]
    inputs = tok(prompts, padding=True, return_tensors="pt").to(model.device)
    options = {"temperature": 0.95, "top_p": 0.94, "top_k": 45} if sample else {}
    out = model.generate(
        **inputs,
        max_new_tokens=length,
        do_sample=sample,
        pad_token_id=tok.pad_token_id,
        **options,
    )
    return tok.batch_decode(
        out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )


def coerce(val, kind):
    """Normalize blind-reader JSON primitives to match canonical target types."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if s.lower() == "null":
            return None
        if kind == "boolean":
            low = s.lower()
            if low in ("true", "yes"):
                return True
            if low in ("false", "no"):
                return False
        elif kind == "number":
            cleaned = s.replace(",", "")
            if re.fullmatch(r"[+-]?\d+", cleaned):
                return int(cleaned)
        elif kind == "float":
            cleaned = s.lstrip("$").replace(",", "").strip()
            try:
                return float(cleaned)
            except ValueError:
                return val
    return val


def run(folder, per_domain, batch_size):
    from uso.compact import BASE, encode, supervised_slots
    from uso.compact import REVISION as STUDENT_REV

    folder.mkdir(exist_ok=True)
    student_tok = AutoTokenizer.from_pretrained(
        BASE, revision=STUDENT_REV, local_files_only=True
    )
    tok = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, padding_side="left", local_files_only=True
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    torch.manual_seed(2603)
    path = folder / "verified.jsonl"
    previous = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    counts = Counter((r["split"], r["domain"]) for r in previous)
    seen = {normalize(r["document"]) for r in previous}
    i = 1 + max((int(r["source_id"].split("/")[2]) for r in previous), default=-1)
    quota = {
        (s, d): (per_domain if s == "train" else max(4, per_domain // 10))
        for s in ("train", "validation", "test")
        for d in FAMILIES
    }
    reject = Counter()
    attempts = Counter()
    max_attempts = {k: max(80, n * 20) for k, n in quota.items()}
    with path.open("a", encoding="utf8", buffering=1) as out:
        while any(
            counts[k] < n and attempts[k] < max_attempts[k] for k, n in quota.items()
        ):
            keys = [
                k
                for k in quota
                if counts[k] < quota[k] and attempts[k] < max_attempts[k]
            ]
            tasks = []
            for _ in range(batch_size):
                s, d = keys[i % len(keys)]
                attempts[(s, d)] += 1
                tasks.append(plan(i, d, s))
                i += 1
            prose = generate(
                model,
                tok,
                [[{"role": "user", "content": q}] for _, q, _ in tasks],
                124,
                True,
            )
            valid = []
            questions = []
            for (r, _, decoy), doc in zip(tasks, prose, strict=True):
                doc = doc.strip()
                if (
                    not 16 <= len(doc.split()) <= 100
                    or normalize(doc) in seen
                    or doc.startswith(("{", "```"))
                ):
                    reject["format"] += 1
                    continue
                r["document"] = doc
                try:
                    if not all(
                        req["target"] in encode(student_tok, req, 512)[2]
                        for req in supervised_slots([r])
                    ):
                        reject["unsupported target"] += 1
                        continue
                except ValueError:
                    reject["context"] += 1
                    continue
                if (
                    not isinstance(decoy, bool)
                    and str(decoy).lower() not in doc.lower().replace(",", "")
                    and str(decoy).lower() not in doc.lower()
                ):
                    reject["absent distractor"] += 1
                    continue
                fields = r["schema"]["fields"]
                asks = [
                    f"[{f['type']}] {f['instructions']}"
                    + (" Allowed: " + str(STATUS) if f["type"] == "enum" else "")
                    for f in fields.values()
                ]
                questions.append(
                    [
                        {
                            "role": "user",
                            "content": "Read the passage. Answer both questions in order solely from it. If unknown output null. "
                            "Use JSON numbers without currency symbols or commas for number/float, JSON true/false for boolean, and copy strings verbatim. "
                            "Return only a JSON array with two primitive values.\nPassage:\n"
                            + doc
                            + "\nQuestions: "
                            + json.dumps(asks),
                        }
                    ]
                )
                valid.append(r)
            reads = generate(model, tok, questions, 52, False) if questions else []
            for r, answer in zip(valid, reads, strict=True):
                try:
                    pred = json.loads(re.search(r"\[[^\[\]]*\]", answer).group())
                except (ValueError, AttributeError):
                    reject["reader format"] += 1
                    continue
                kinds = [f["type"] for f in r["schema"]["fields"].values()]
                gold = list(r["target"].values())
                if len(pred) != 2:
                    reject["blind disagreement"] += 1
                    continue
                pred = [coerce(a, k) for a, k in zip(pred, kinds, strict=True)]
                if not all(
                    (
                        type(a) is type(b)
                        or (type(a) in (float, int) and type(b) in (float, int))
                    )
                    and a == b
                    for a, b in zip(pred, gold, strict=True)
                ):
                    reject["blind disagreement"] += 1
                    continue
                key = (r["split"], r["domain"])
                doc = normalize(r["document"])
                if counts[key] < quota[key] and doc not in seen:
                    seen.add(doc)
                    counts[key] += 1
                    print(json.dumps(r, ensure_ascii=False), file=out)
            print(i, sum(counts.values()), dict(reject), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--per-domain", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=16)
    a = parser.parse_args()
    run(a.folder, a.per_domain, a.batch_size)
