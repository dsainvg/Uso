"""Time-budgeted compact-head training with type masking and decision distillation."""

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .compact import CompactModel, batch_loss, checkpoint_config, encode, probabilities
from .storage import rows


def training_index(path):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            row = json.loads(line)
            groups[row["schema"]["type"]][row["source"]].append(offset)
    return groups


def training_batch(index, stream, step, size):
    # Cycle through types and mix sources within each type. A seeded update is
    # reproducible independently of checkpoints and batch subdivisions.
    rng = random.Random(8675309 + step)
    kind = sorted(index)[step % len(index)]
    sources = index[kind]
    real = [s for s in sources if s in ("CLINC150", "SQuAD-v1.1", "BoolQ")]
    generated = [s for s in sources if s not in real]
    if size > sum(map(len, sources.values())):
        raise ValueError(f"Too few {kind} fields for a distinct batch of {size}")
    offsets = set()
    while len(offsets) < size:
        pool = real if real and rng.random() < 0.4 else generated or real
        offsets.add(rng.choice(sources[rng.choice(pool)]))
    batch = []
    for offset in sorted(offsets):
        stream.seek(offset)
        batch.append(json.loads(stream.readline()))
    rng.shuffle(batch)
    return batch


def example(tokenizer, row):
    e = encode(tokenizer, row, 512)
    match = [v == row["target"] for v in e[2]]
    if not any(match):
        raise ValueError(f"Unrepresentable {row['source']} {row['source_id']} target")
    return e, match, None


def decision_distillation(logits, values, options, weights):
    """Cross entropy on distinct legal labels, marginalizing duplicate spans."""
    if (
        len(weights) != len(options)
        or any(not math.isfinite(x) or x < 0 for x in weights)
        or not math.isclose(sum(weights), 1, abs_tol=1e-4)
    ):
        raise ValueError("Invalid teacher probability vector")
    logp = logits[: len(values)].log_softmax(-1)
    terms = []
    for opt, w in zip(options, weights, strict=True):
        if w:
            selected = [i for i, v in enumerate(values) if v == opt]
            terms.append(-w * logp[selected].logsumexp(0))
    return torch.stack(terms).sum()


def update(model, opt, records, teacher, cap):
    data = [example(model.tokenizer, r) for r in records]
    attempted = cap
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            cost, distilled = backward(model, records, data, teacher, cap)
        except torch.OutOfMemoryError:
            if cap <= 1:
                raise
        else:
            break
        # Discard the entire partial gradient before replaying the same update.
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        cap = 64 if cap > 64 else max(1, cap // 2)
    nnorm = torch.nn.utils.clip_grad_norm_(
        model.heads.parameters(), 1, error_if_nonfinite=True
    )
    opt.step()
    return cost, distilled, cap, float(nnorm), attempted != cap


def backward(model, records, data, teacher, cap):
    total, distilled = 0.0, 0
    for i in range(0, len(data), cap):
        chunk = data[i : i + cap]
        scores, nll = batch_loss(model, chunk)
        objective = nll.sum()
        for j, r in enumerate(records[i : i + cap]):
            weights = teacher.get(r["source_id"]) if r["source"] == "CLINC150" else None
            if weights is not None:
                kd = decision_distillation(
                    scores[j], chunk[j][0][2], r["schema"]["options"], weights
                )
                objective = objective + 0.15 * (kd - nll[j])
                distilled += 1
        loss = objective / len(records)
        loss.backward()
        total += loss.detach().item()
    return total, distilled


@torch.inference_mode()
def assess(model, validation):
    stats = defaultdict(lambda: [0, 0, 0.0])
    for i in range(0, len(validation), 16):
        batch = validation[i : i + 16]
        scores, loss = batch_loss(model, [e for _, e in batch])
        for (r, e), p, v in zip(
            batch, scores.softmax(-1).tolist(), loss.tolist(), strict=True
        ):
            mass = probabilities(e[0][2], p)
            for key in ("all", r["schema"]["type"], r["source"]):
                count = stats[key]
                count[0] += 1
                count[1] += max(mass, key=mass.get) == r["target"]
                count[2] += v
    return {
        k: {"n": n, "accuracy": c / n, "loss": z / n} for k, (n, c, z) in stats.items()
    }


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def train(args):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    model = CompactModel("cuda")
    model.heads.load_state_dict(load_file(str(args.initial / "heads.safetensors")))
    opt = torch.optim.AdamW(model.heads.parameters(), lr=0.00015)
    index = training_index(args.corpus / "train.jsonl")
    teacher = dict(rows(args.teacher))
    if not teacher:
        raise ValueError("Missing decision teacher outputs")
    validation = [
        (r, example(model.tokenizer, r)) for r in rows(args.corpus / "validation.jsonl")
    ]
    config = checkpoint_config(model, 512)
    atomic_json(
        folder / "config.json",
        {
            **config,
            "batch_size": args.batch_size,
            "hours": args.hours,
            "teacher": "LiquidAI/d1-2B",
            "teacher_weight": 0.15,
        },
    )
    start = time.monotonic()
    best = float("inf")
    best_step = 0
    step = 0
    distilled = 0
    window = []
    caps = defaultdict(lambda: args.batch_size)
    next_check = start

    def checkpoint():
        nonlocal best, best_step, next_check
        metrics = assess(model, validation)
        val = metrics["all"]["loss"]
        if val < best:
            best = val
            best_step = step
            tmp = folder / "heads.tmp"
            save_file(
                {k: v.cpu() for k, v in model.heads.state_dict().items()}, str(tmp)
            )
            tmp.replace(folder / "heads.safetensors")
        log = {
            "step": step,
            "examples": step * args.batch_size,
            "seconds": round(time.monotonic() - start, 1),
            "train_loss": sum(window) / len(window) if window else None,
            "validation": metrics,
            "best_step": best_step,
            "distilled_examples": distilled,
            "physical_batch": dict(caps),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        }
        with (folder / "history.jsonl").open("a") as f:
            print(json.dumps(log), file=f)
        print("VALIDATION", step, metrics["all"], "best", best_step, flush=True)
        window.clear()
        next_check = time.monotonic() + 600

    checkpoint()
    with (args.corpus / "train.jsonl").open("rb") as stream:
        while time.monotonic() - start < args.hours * 3600:
            records = training_batch(index, stream, step, args.batch_size)
            kind = records[0]["schema"]["type"]
            loss, kd, cap, grad, reduced = update(
                model, opt, records, teacher, caps[kind]
            )
            caps[kind] = cap
            step += 1
            distilled += kd
            window.append(loss)
            if step <= 6 or step % 25 == 0 or reduced:
                print(
                    "STEP",
                    step,
                    kind,
                    "loss",
                    round(loss, 4),
                    "microbatch",
                    cap,
                    "teacher",
                    distilled,
                    "elapsed_s",
                    round(time.monotonic() - start),
                    "grad",
                    round(grad, 3),
                    flush=True,
                )
            if step in (6, 50) or time.monotonic() >= next_check:
                checkpoint()
    if window:
        checkpoint()
    model.heads.load_state_dict(load_file(str(folder / "heads.safetensors")))
    test = [(r, example(model.tokenizer, r)) for r in rows(args.corpus / "test.jsonl")]
    atomic_json(folder / "test.json", assess(model, test))
    atomic_json(
        folder / "completion.json",
        {
            "steps": step,
            "best_step": best_step,
            "examples": step * args.batch_size,
            "distilled_examples": distilled,
            "elapsed_seconds": time.monotonic() - start,
        },
    )
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("corpus", "teacher", "initial", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--hours", type=float, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    a = p.parse_args()
    if a.hours <= 0 or a.batch_size <= 0:
        p.error("Expected positive hours and batch size")
    train(a)
