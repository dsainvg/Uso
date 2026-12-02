"""Batched field-loss continuation on shuffled paired and mixed-corpus records."""

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from itertools import count
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from test_token_branch_run import canon, measure
from uso.compact import (
    CompactModel,
    batch_loss,
    checkpoint_config,
    encode,
    supervised_slots,
)
from uso.compact_distill import assess, example, training_index
from uso.storage import rows


def shuffled_domains(path, rng):
    """Cycle domains and visit shuffled records without replacement within each domain."""
    pools = defaultdict(list)
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            record = json.loads(line)
            pools[record.get("sampling_group", record["domain"])].append(offset)
        if not pools:
            raise ValueError(f"Empty supplementary corpus: {path}")
        cursors = Counter()
        domains = sorted(pools)
        while True:
            rng.shuffle(domains)
            for domain in domains:
                offsets = pools[domain]
                index = cursors[domain]
                if index == 0:
                    rng.shuffle(offsets)
                stream.seek(offsets[index])
                cursors[domain] = (index + 1) % len(offsets)
                yield json.loads(stream.readline())


def main(hours=None, seed=7319, beam_width=4, extra_corpus=None, extra_fields=16):
    if beam_width < 1:
        raise ValueError("beam width must be positive")
    extra_fields = extra_fields if extra_corpus else 0
    if not 0 <= extra_fields <= 64 or extra_fields % 2:
        raise ValueError(
            "The supplementary field count must be even and between 0 and 64"
        )
    legacy_pairs = max(0, 32 - extra_fields)
    widths = (1,) if beam_width == 1 else (1, beam_width)
    rng = random.Random(seed)
    torch.manual_seed(17)
    model = CompactModel("cuda").eval()
    model.heads.load_state_dict(load_file("heads.safetensors"))
    opt = torch.optim.AdamW(model.heads.parameters(), lr=0.00015)
    dev = list(rows("dev.jsonl"))
    valid = [
        r
        for d in sorted({r["domain"] for r in dev})
        for r in [x for x in dev if x["domain"] == d][:48]
    ]
    hold = list(rows("holdout.jsonl"))
    mixed_valid = list(rows("validation.jsonl"))
    blocked = {canon(r["document"]) for r in dev + hold + mixed_valid}
    extra = None
    extra_valid = []
    if extra_corpus:
        extra = shuffled_domains(extra_corpus / "train.jsonl", random.Random(seed + 1))
        by_domain = defaultdict(list)
        for row in rows(extra_corpus / "validation.jsonl"):
            if len(by_domain[row["domain"]]) < (96 if extra_fields == 64 else 32):
                by_domain[row["domain"]].append(row)
        extra_valid = [row for group in by_domain.values() for row in group]
    mixed_examples = (
        [(r, example(model.tokenizer, r)) for r in mixed_valid] if hours else []
    )
    pairs = [r for r in rows("pairs.jsonl") if canon(r["document"]) not in blocked]
    rng.shuffle(pairs)
    idx = training_index(Path("train.jsonl"))
    pools = {
        t: [p for group in sources.values() for p in group]
        for t, sources in idx.items()
    }
    for pool in pools.values():
        rng.shuffle(pool)
    kinds = sorted(pools)
    seen = set()
    counts = Counter()

    def prepare(req):
        try:
            e = encode(model.tokenizer, req, 512)
        except ValueError as exc:
            if "exceeds" not in str(exc):
                raise
            return None
        mask = [canon(v) == canon(req["target"]) for v in e[2]]
        return (e, mask, None) if any(mask) else None

    def report(**entry):
        with open("history.jsonl", "a") as f:
            print(json.dumps(entry), file=f)
        print(entry, flush=True)

    best = -1
    best_step = 0
    losses = []
    pair_index = 0
    if hours is None:
        report(initial_holdout=measure(model, hold, widths))
    challenge = (
        list(rows(extra_corpus / "contrast.jsonl"))
        if extra_corpus and (extra_corpus / "contrast.jsonl").is_file()
        else []
    )
    if challenge:
        report(initial_contrasts=measure(model, challenge, widths, contrast_pairs=True))
    start = time.monotonic()
    config = {
        **checkpoint_config(model, 512),
        "seed": seed,
        "hours": hours,
        "batch_size": 64,
        "beam_width": beam_width,
        "extra_corpus": str(extra_corpus) if extra_corpus else None,
        "extra_fields_per_batch": extra_fields,
        "selection_set": "expanded_validation" if extra_fields == 64 else "validation",
    }
    Path("config.json").write_text(json.dumps(config))
    with open("train.jsonl", "rb") as stream:
        for step in count():
            elapsed = time.monotonic() - start
            finished = elapsed >= hours * 3600 if hours is not None else step == 768
            if step % (1024 if hours else 192) == 0 or finished:
                metrics = measure(model, valid, widths)
                selection_metrics = metrics
                if extra_valid and (extra_fields == 64 or step % 4096 == 0 or finished):
                    expanded_metrics = measure(model, extra_valid, widths)
                    report(step=step, expanded_validation=expanded_metrics)
                    if extra_fields == 64:
                        selection_metrics = expanded_metrics
                report(
                    step=step,
                    elapsed_seconds=elapsed,
                    mixed_validation=assess(model, mixed_examples).get("all")
                    if mixed_examples
                    else None,
                    validation=metrics,
                    train_loss=sum(losses) / len(losses) if losses else None,
                    unique_training_documents=len(seen),
                    fields=dict(counts),
                )
                losses.clear()
                if selection_metrics[str(beam_width)]["exact"] > best:
                    best = selection_metrics[str(beam_width)]["exact"]
                    best_step = step
                    save_file(
                        {k: v.cpu() for k, v in model.heads.state_dict().items()},
                        "best.tmp",
                    )
                    Path("best.tmp").replace("best.safetensors")
                if finished:
                    break
            batch = []
            while len(batch) < legacy_pairs + extra_fields:
                use_extra = len(batch) >= legacy_pairs
                if use_extra:
                    r = next(extra)
                else:
                    if pair_index and pair_index % len(pairs) == 0:
                        rng.shuffle(pairs)
                    r = pairs[pair_index % len(pairs)]
                    pair_index += 1
                group = [prepare(req) for req in supervised_slots([r])]
                if len(group) == 2 and all(item is not None for item in group):
                    batch.extend(group)
                    seen.add(canon(r["document"]))
                    counts["expanded/" + r["domain"] if use_extra else "paired"] += 2
            kind = kinds[step % len(kinds)]
            while len(batch) < 64:
                if not pools[kind]:
                    pools[kind] = [p for group in idx[kind].values() for p in group]
                    rng.shuffle(pools[kind])
                stream.seek(pools[kind].pop())
                r = json.loads(stream.readline())
                doc = canon(r["document"])
                if doc in blocked:
                    continue
                item = prepare(r)
                if item is not None:
                    seen.add(doc)
                    counts[kind] += 1
                    batch.append(item)
            opt.zero_grad(set_to_none=True)
            total = 0
            for j in range(0, 64, 16):
                _, nll = batch_loss(model, batch[j : j + 16])
                loss = nll.sum() / 64
                loss.backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(
                model.heads.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            losses.append(total.item())
            if hours and (step == 15 or (step + 1) % 256 == 0):
                report(
                    update=step + 1,
                    elapsed_seconds=time.monotonic() - start,
                    recent_field_loss=sum(losses[-16:]) / len(losses[-16:]),
                )
    model.heads.load_state_dict(load_file("best.safetensors"))
    report(best_step=best_step, final_holdout=measure(model, hold, widths))
    if challenge:
        report(
            best_step=best_step,
            final_contrasts=measure(model, challenge, widths, contrast_pairs=True),
        )
    if extra_corpus:
        report(
            best_step=best_step,
            expanded_test=measure(
                model, list(rows(extra_corpus / "test.jsonl")), widths
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float)
    parser.add_argument("--seed", type=int, default=7319)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--extra-corpus", type=Path)
    parser.add_argument("--extra-fields", type=int, default=16)
    args = parser.parse_args()
    main(args.hours, args.seed, args.beam_width, args.extra_corpus, args.extra_fields)
