"""Matched prompt-order pilot, followed by a timed paired-field experiment."""

import argparse
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from uso.compact import (
    CompactModel,
    checkpoint_config,
    decode,
    encode,
    slots,
    supervised_slots,
)
from uso.compact_distill import (
    assess,
    atomic_json,
    example,
    training_batch,
    training_index,
    update,
)
from uso.storage import rows


def normal(v):
    return " ".join(v.casefold().split()) if isinstance(v, str) else v


def rule(row):
    result = {}
    for k, prep in [("origin", "from"), ("destination", "to")]:
        match = re.search(
            r"\b"
            + prep
            + r"\s+(.+?)(?=\s+(?:to|from|with|at|and|on|in|the|that|which|for|by|leaving|arriving|around|after|before|departing|please|next|via)\b|[.?!,;]|$)",
            row["document"],
            re.IGNORECASE,
        )
        result[k] = match[1].strip() if match else None
    return result


@torch.inference_mode()
def pairs_score(model, records):
    stats = defaultdict(Counter)
    for j in range(0, len(records), 32):
        group = records[j : j + 32]
        protocols = [slots(r) for r in group]
        pending = {i: next(g) for i, g in enumerate(protocols)}
        pred = [{} for _ in group]
        while pending:
            active = []
            enc = []
            next_pending = {}
            for i, (req, path) in pending.items():
                try:
                    e = encode(model.tokenizer, req, 512)
                except ValueError as exc:
                    if "exceeds" not in str(exc):
                        raise
                    continue
                active.append((i, req, path[-1]))
                enc.append(e)
            if enc:
                weights = model(enc).softmax(-1).tolist()
                for (i, req, k), e, w in zip(active, enc, weights, strict=True):
                    answer = decode(req, e, w[: len(e[2])])
                    pred[i][k] = answer["value"]
                    try:
                        next_pending[i] = protocols[i].send(answer)
                    except StopIteration:
                        pass
            pending = next_pending
        for r, vals in zip(group, pred, strict=True):
            c = stats[r.get("domain", "external")]
            gold = r["target"]
            correct = all(
                k in vals and normal(vals[k]) == normal(v) for k, v in gold.items()
            )
            c["records"] += 1
            c["exact"] += correct
            c["context_failures"] += len(vals) != len(gold)
            for k, v in gold.items():
                c["present"] += v is not None
                c["false_empty"] += v is not None and k in vals and vals[k] is None
            if set(gold) == {"origin", "destination"}:
                base = all(normal(rule(r)[k]) == normal(v) for k, v in gold.items())
                c["rule_exact"] += base
                c["rescued_rule_errors"] += correct and not base
    return stats


def selection(stats):
    return sum(c["exact"] / c["records"] for c in stats.values()) / len(stats)


def main(args):
    root = args.run
    mixed = args.mixed
    model = CompactModel("cuda").eval()
    train = list(rows(root / "pairs.jsonl"))
    dev = list(rows(root / "dev.jsonl"))
    valid = []
    for domain in sorted({r["domain"] for r in dev}):
        valid.extend([r for r in dev if r["domain"] == domain][:64])
    idx = training_index(mixed / "corpus/train.jsonl")
    teacher = dict(rows(mixed / "teacher.jsonl"))
    initial = mixed / "recovery-uLCQ0xPZ/trained/heads.safetensors"
    # Select representable pairs once; validation retains all records and failures.
    prepared = []
    rejected = Counter()
    for r in train:
        group = []
        for req in supervised_slots([r]):
            try:
                e = encode(model.tokenizer, req, 512)
            except ValueError as ex:
                if "exceeds" not in str(ex):
                    raise
                break
            target = next(
                (v for v in e[2] if normal(v) == normal(req["target"])), Ellipsis
            )
            if target is Ellipsis:
                break
            group.append(
                {
                    **req,
                    "target": target,
                    "source": "paired",
                    "source_id": str(len(prepared)),
                }
            )
        if len(group) == len(r["target"]):
            prepared.append(group)
        else:
            rejected[r["domain"]] += 1
    print("PAIRS", len(prepared), "rejected", dict(rejected), flush=True)
    replayfile = (mixed / "corpus/train.jsonl").open("rb")

    def batch(step, pilot):
        rng = random.Random(step + 19943)
        result = [s for _ in range(64) for s in rng.choice(prepared)]
        replay = training_batch(idx, replayfile, step + (0 if pilot else 37001), 128)
        for r in replay:
            try:
                example(model.tokenizer, r)
            except ValueError as ex:
                if "exceeds" not in str(ex):
                    raise
                result.extend(rng.choice(prepared)[:1])
            else:
                result.append(r)
        return result

    pilot_file = root / "pilot.json"
    pilots = json.loads(pilot_file.read_text()) if pilot_file.exists() else {}
    for first in (False, True):
        if str(first) in pilots:
            continue
        model.tokenizer.uso_question_first = first
        model.heads.load_state_dict(load_file(str(initial)))
        opt = torch.optim.AdamW(model.heads.parameters(), lr=0.00015)
        for step in range(args.pilot_steps):
            update(model, opt, batch(step, True), teacher, 64)
            if step % 25 == 0:
                print("PILOT_STEP", first, step, flush=True)
        stats = pairs_score(model, valid)
        pilots[str(first)] = {"macro_record_exact": selection(stats), "domains": stats}
        atomic_json(root / "pilot.json", pilots)
        print("PILOT_RESULT", first, selection(stats), flush=True)
    first = pilots["True"]["macro_record_exact"] > pilots["False"]["macro_record_exact"]
    model.tokenizer.uso_question_first = first
    model.heads.load_state_dict(load_file(str(initial)))
    opt = torch.optim.AdamW(model.heads.parameters(), lr=0.00015)
    folder = root / "checkpoint"
    folder.mkdir(exist_ok=True)
    atomic_json(
        folder / "config.json",
        {
            **checkpoint_config(model, 512),
            "question_first": first,
            "hours": args.hours,
            "batch_size": 256,
        },
    )
    replay_val = [
        (r, example(model.tokenizer, r))
        for r in list(rows(mixed / "corpus/validation.jsonl"))[::3]
    ]
    statefile = root / "resume.pt"
    elapsed = 0.0
    step = 0
    best = (-1.0, -1.0)
    if statefile.exists():
        state = torch.load(
            statefile,
            map_location=model.heads["query"].weight.device,
            weights_only=True,
        )
        model.heads.load_state_dict(state["heads"])
        opt.load_state_dict(state["optimizer"])
        step, elapsed, best = state["step"], state["elapsed"], state["best"]
    start = time.monotonic() - elapsed
    next_check = 0.0
    losses = []
    while True:
        now = time.monotonic()
        if now >= next_check or now - start >= args.hours * 3600:
            stats = pairs_score(model, valid)
            replay = assess(model, replay_val)["all"]
            key = (selection(stats), -replay["loss"])
            if key > best:
                best = key
                tmp = folder / "weights.tmp"
                save_file(
                    {k: v.cpu() for k, v in model.heads.state_dict().items()}, str(tmp)
                )
                tmp.replace(folder / "heads.safetensors")
            with (folder / "history.jsonl").open("a") as f:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "seconds": now - start,
                            "domain_macro_exact": key[0],
                            "domains": stats,
                            "replay": replay,
                            "train_loss": sum(losses) / len(losses) if losses else None,
                        }
                    ),
                    file=f,
                )
            print("VALIDATION", step, key, replay, flush=True)
            losses.clear()
            tmp = root / "resume.tmp"
            torch.save(
                {
                    "step": step,
                    "elapsed": time.monotonic() - start,
                    "best": best,
                    "heads": model.heads.state_dict(),
                    "optimizer": opt.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, statefile)
            if time.monotonic() - start >= args.hours * 3600:
                break
            next_check = time.monotonic() + 600
        loss, *_ = update(model, opt, batch(step, False), teacher, 64)
        losses.append(loss)
        step += 1
        if step % 25 == 0:
            print(
                "STEP",
                step,
                "seconds",
                round(time.monotonic() - start),
                "loss",
                round(loss, 4),
                flush=True,
            )
    model.heads.load_state_dict(load_file(str(folder / "heads.safetensors")))
    external = list(rows(root / "holdout.jsonl"))
    keys = {normal(r["document"]) for r in external}
    overlaps = {
        normal(r["document"])
        for r in rows(mixed / "corpus/train.jsonl")
        if normal(r["document"]) in keys
    }
    external = [r for r in external if normal(r["document"]) not in overlaps]
    if not external:
        raise ValueError("Empty external evaluation")
    final = pairs_score(model, external)
    model.tokenizer.uso_question_first = False
    model.heads.load_state_dict(load_file(str(initial)))
    prior = pairs_score(model, external)
    report = {
        "selected": final,
        "previous": prior,
        "stage": "complete",
        "overlapping_documents_removed": len(overlaps),
    }
    atomic_json(folder / "external.json", report)
    print("COMPLETE", report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("mixed", type=Path)
    p.add_argument("--hours", type=float, default=9)
    p.add_argument("--pilot-steps", type=int, default=100)
    main(p.parse_args())
