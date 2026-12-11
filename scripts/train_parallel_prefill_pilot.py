"""Train a 16-position generative extractor from the final prefill state."""

import argparse
import fcntl
import hashlib
import json
import random
import re
import signal
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer


BASE = "LiquidAI/LFM2-350M"
REVISION = "f37d3f5c8c5484bc01dad379a595cf4c68c4e70e"
DATA_REVISION = "cd1b0c7871931c47e5cf7462cbde65491a2a5e70"
LIMIT = 16
CONTEXT = 1024
SEED = 7319
KINDS = ("string", "number", "float", "date", "bool", "enum")
COLUMNS = ["id", "document", "question", "primitive", "options", "answer", "abstention"]
NUMERIC = re.compile(r"(?<![\w.,+-])[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?!\w|[.,-][0-9])")
DATES = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
WORDS = re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]")
STOP = False


class Prefill(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
        backbone = AutoModel.from_pretrained(BASE, revision=REVISION, dtype=torch.bfloat16)
        backbone.requires_grad_(False)
        self.backbone = get_peft_model(backbone, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "in_proj", "out_proj"],
        ))

    def forward(self, examples):
        sequences = [torch.as_tensor(ids) for ids in examples]
        tokens = pad_sequence(sequences, batch_first=True, padding_value=self.tokenizer.eos_token_id).cuda()
        lengths = torch.tensor([len(ids) for ids in examples], device=tokens.device)
        mask = torch.arange(tokens.size(1), device=tokens.device)[None, :] < lengths[:, None]
        hidden = self.backbone(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden[torch.arange(len(examples), device=tokens.device), lengths - 1].float()


class ParallelStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.student = Prefill()
        width = self.student.backbone.config.hidden_size
        self.position = nn.Parameter(torch.empty(LIMIT, width).normal_(std=0.02))
        self.slot = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                  nn.GELU(), nn.Linear(width, width))
        self.length = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, LIMIT + 1))
        self.to("cuda")

    def forward(self, examples, supervised_positions=None):
        last = self.student(examples)
        queries = last[:, None] + self.slot(last[:, None] + self.position)
        if supervised_positions is not None:
            queries = queries[supervised_positions]
        embeddings = self.student.backbone.get_input_embeddings().weight
        logits = F.linear(queries.to(embeddings.dtype), embeddings).float()
        return self.length(last), logits


def wire(value):
    if type(value) is bool:
        return str(value).lower()
    if type(value) is float:
        return format(Decimal(str(value)), "f")
    return str(value)


def target(row):
    return row["answer"][row["primitive"]] if row["abstention"] else None


def prompt(row):
    kind = row["primitive"]
    name = "boolean" if kind == "bool" else kind
    choices = [True, False] if kind == "bool" else (row["options"] if kind == "enum" else [])
    options = "".join(f"Option: {wire(option)}\n" for option in choices)
    return f"Document:\n{row['document']}\nField: {name}. {row['question']}\n{options}Answer:"


def encode_rows(tokenizer, rows):
    inputs = tokenizer([prompt(row) for row in rows], add_special_tokens=False)["input_ids"]
    values = [target(row) for row in rows]
    answers = tokenizer(
        [wire(value) if value is not None else "" for value in values], add_special_tokens=False,
    )["input_ids"]
    return zip(inputs, answers, strict=True)


def request_stop(*_):
    global STOP
    STOP = True


def set_weights(model, weights):
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(weights) != expected:
        raise ValueError("Checkpoint parameter names differ from the 16-position model")
    model.load_state_dict(weights, strict=False)


def weights_of(model):
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint(path, config, state, model, optimizer):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "config": config, "state": state, "weights": weights_of(model),
        "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }, temporary)
    temporary.replace(path)


def training_plan(root):
    manifest = json.loads((root / "prepared/manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != DATA_REVISION:
        raise ValueError("Prepared manifest does not match the pinned dataset revision")
    excluded = set(manifest["held_out_ids"]["validation"] + manifest["held_out_ids"]["test"])
    files = sorted((root / "extract-backfill-dec06/release").glob("data-*.parquet"))
    readers = [pq.ParquetFile(path) for path in files]
    released = sum(reader.metadata.num_rows for reader in readers)
    if len(readers) != 14 or released != manifest["released_rows"]:
        raise ValueError("Expected all 14 pinned release shards and their recorded row count")
    recovered = pq.ParquetFile(root / "prepared/recovered-pilot.parquet")
    if recovered.metadata.num_rows != manifest["recovered_rows"]:
        raise ValueError("Recovered corpus row count differs from prepared manifest")
    readers.append(recovered)
    rows = released + recovered.metadata.num_rows
    if rows - len(excluded) != manifest["train_rows"]:
        raise ValueError("Held-out row count differs from prepared manifest")
    plan = [(shard, group) for shard, reader in enumerate(readers) for group in range(reader.num_row_groups)]
    random.Random(SEED).shuffle(plan)
    return readers, plan, excluded, rows, released


def optimize(model, optimizer, batch, micro):
    optimizer.zero_grad(set_to_none=True)
    token_count = max(1, sum(len(ids) for _, ids in batch))
    loss_sum = torch.zeros((), device="cuda")
    for start in range(0, len(batch), micro):
        prompts, tokens = zip(*batch[start:start + micro], strict=True)
        lengths = torch.tensor([len(ids) for ids in tokens], device="cuda")
        positions = torch.arange(LIMIT, device="cuda")[None, :] < lengths[:, None]
        length_logits, token_logits = model(prompts, positions)
        flat = [token for ids in tokens for token in ids]
        term = F.cross_entropy(length_logits, lengths, reduction="sum") / len(batch)
        if flat:
            labels = torch.tensor(flat, device="cuda")
            term = term + F.cross_entropy(token_logits, labels, reduction="sum") / token_count
        term.backward()
        loss_sum += term.detach()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss_sum)


def log(**values):
    print(json.dumps(values), flush=True)


def train(args, model, optimizer, readers, plan, excluded, total_rows, config, state):
    path = args.output / "latest.pt"
    counts = Counter(state["counts"])
    batch = []
    session_start = time.monotonic()
    session_visited = counts["visited"]
    session_fields = counts["trained"]
    model.train()

    def advance(task, offset):
        state.update(task=task, offset=offset, counts=dict(counts))

    def update(task, offset):
        if batch:
            loss = optimize(model, optimizer, batch, args.microbatch)
            counts["trained"] += len(batch)
            state["step"] += 1
            batch.clear()
            if state["step"] == 1 or state["step"] % args.log_every == 0:
                elapsed = time.monotonic() - session_start
                speed = (counts["visited"] - session_visited) / elapsed
                log(event="step", step=state["step"], loss=round(loss, 5), counts=dict(counts),
                    corpus_rows=total_rows, session_seconds=round(elapsed, 2),
                    session_fields_per_second=round((counts["trained"] - session_fields) / elapsed, 2),
                    eta_seconds=round((total_rows - counts["visited"]) / speed))
            advance(task, offset)
            if state["step"] % args.save_every == 0:
                checkpoint(path, config, state, model, optimizer)
        else:
            advance(task, offset)

    for task in range(state["task"], len(plan)):
        shard, group = plan[task]
        rows = readers[shard].read_row_group(group, columns=COLUMNS).to_pylist()
        random.Random(f"{SEED}/{shard}/{group}").shuffle(rows)
        offset = state["offset"] if task == state["task"] else 0
        for start in range(offset, len(rows), 128):
            chunk = rows[start:start + 128]
            eligible = [(i, row) for i, row in enumerate(chunk)
                        if row["id"] not in excluded and row["primitive"] in KINDS]
            encoded = iter(encode_rows(model.student.tokenizer, [row for _, row in eligible])) if eligible else iter(())
            for i, row in enumerate(chunk, start=1):
                counts["visited"] += 1
                if row["id"] in excluded:
                    counts["held_out"] += 1
                elif row["primitive"] not in KINDS:
                    counts["unsupported_type"] += 1
                else:
                    source, answer = next(encoded)
                    if len(source) > CONTEXT:
                        counts["context_overflow"] += 1
                    elif len(answer) > LIMIT:
                        counts["answer_overflow"] += 1
                    else:
                        batch.append((source, answer))
                        counts[f"eligible_{row['primitive']}"] += 1
                if len(batch) == args.batch or STOP:
                    update(task, start + i)
                    if STOP:
                        checkpoint(path, config, state, model, optimizer)
                        log(event="paused", **state)
                        return False
    update(len(plan), 0)
    checkpoint(path, config, state, model, optimizer)
    if counts["visited"] != total_rows:
        raise ValueError("Visited row count does not equal the complete release")
    if counts["held_out"] != len(excluded):
        raise ValueError("Visited held-out rows differ from the prepared manifest")
    if sum(counts[key] for key in ("trained", "held_out", "unsupported_type",
                                   "context_overflow", "answer_overflow")) != total_rows:
        raise ValueError("Training and skip counts do not account for every release row")
    temporary = args.output / "final.tmp"
    save_file(weights_of(model), temporary)
    temporary.replace(args.output / "final.safetensors")
    log(event="training_complete", **state)
    return True


def candidates(row):
    kind, doc = row["primitive"], row["document"]
    if kind == "bool":
        return [True, False]
    if kind == "enum":
        return row["options"]
    if kind == "date":
        return DATES.findall(doc)
    if kind == "string":
        words = list(WORDS.finditer(doc))
        return [doc[word.start():end.end()] for i, word in enumerate(words)
                for end in words[i:i + 8]]
    values = []
    for match in NUMERIC.finditer(doc):
        value = Decimal(match[0].replace(",", ""))
        if kind == "float":
            values.append(float(value))
        elif value == value.to_integral_value() and abs(value) < 2**63:
            values.append(int(value))
    return values


def grounded_value(tokenizer, row, length_logits, logits, length):
    if length == 0:
        return None
    values = list(dict.fromkeys(candidates(row)))
    if not values:
        return None
    ids = tokenizer([wire(value) for value in values], add_special_tokens=False)["input_ids"]
    paths = [(value, seq) for value, seq in zip(values, ids, strict=True) if 0 < len(seq) <= LIMIT]
    if not paths:
        return None
    n = max(len(seq) for _, seq in paths)
    indexes = torch.tensor([seq + [0] * (n - len(seq)) for _, seq in paths], device=logits.device)
    lengths = torch.tensor([len(seq) for _, seq in paths], device=logits.device)
    positions = torch.arange(n, device=logits.device)
    logp = logits[:n].log_softmax(-1)[positions, indexes]
    scores = length_logits[lengths] + logp.masked_fill(positions >= lengths[:, None], 0).sum(1) / lengths
    return paths[int(scores.argmax())][0]


@torch.inference_mode()
def evaluate(model, rows, micro):
    model.eval()
    tokenizer = model.student.tokenizer
    total, by_type = Counter(), {}
    for start in range(0, len(rows), micro):
        subset = rows[start:start + micro]
        batch = []
        for row, (source, answer) in zip(subset, encode_rows(tokenizer, subset), strict=True):
            group = by_type.setdefault(f"{row['primitive']}/{'value' if row['abstention'] else 'null'}", Counter())
            group["rows"] += 1
            total["rows"] += 1
            if len(source) > CONTEXT:
                group["context_overflow"] += 1
                total["context_overflow"] += 1
            else:
                batch.append((row, source, answer, group))
        if not batch:
            continue
        length_scores, token_scores = model([source for _, source, _, _ in batch])
        lengths = length_scores.argmax(-1).tolist()
        raw_tokens = token_scores.argmax(-1).tolist()
        for (row, _, answer, group), length, raw, length_logits, logits in zip(
            batch, lengths, raw_tokens, length_scores, token_scores, strict=True
        ):
            projected = grounded_value(tokenizer, row, length_logits, logits, length)
            expected = target(row)
            score = projected == expected
            if row["primitive"] == "string" and isinstance(projected, str) and isinstance(expected, str):
                score = " ".join(projected.casefold().split()) == " ".join(expected.casefold().split())
            for counts in (total, group):
                counts["scored"] += 1
                counts["answer_overflow"] += len(answer) > LIMIT
                counts["raw_exact"] += raw[:length] == answer
                counts["projected_correct"] += score
    return {"overall": dict(total), "by_type": by_type}


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    readers, plan, excluded, total_rows, released = training_plan(args.root)
    initial_hash = hashlib.sha256(args.initial.read_bytes()).hexdigest()
    config = dict(data_revision=DATA_REVISION, base_revision=REVISION, seed=SEED,
                  released_rows=released, recovered_rows=total_rows - released,
                  corpus_rows=total_rows, excluded_ids=len(excluded), row_groups=len(plan),
                  initial_sha256=initial_hash, batch=args.batch, microbatch=args.microbatch,
                  context=CONTEXT, answer_slots=LIMIT, epochs=1)
    model = ParallelStudent()
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.student.parameters() if p.requires_grad], "lr": 5e-5},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("student.")],
         "lr": 1e-4},
    ])
    state = {"step": 0, "task": 0, "offset": 0, "counts": {}}
    latest = args.output / "latest.pt"
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume settings, dataset, or initialization differ")
        set_weights(model, saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    else:
        set_weights(model, load_file(args.initial))
    log(event="ready", **config, resume=state)
    write_json(args.output / "config.json", config)

    if (args.output / "results.json").is_file():
        log(event="already_complete")
        return
    for split in ("validation", "test"):
        if args.smoke:
            data = pq.read_table(args.root / "prepared" / f"{split}.parquet", columns=COLUMNS).to_pylist()
            log(event="smoke_evaluation", split=split, result=evaluate(model, data[:8], args.microbatch))
    if args.smoke:
        return
    if not train(args, model, optimizer, readers, plan, excluded, total_rows, config, state):
        return
    results = {split: evaluate(
        model, pq.read_table(args.root / "prepared" / f"{split}.parquet", columns=COLUMNS).to_pylist(),
        args.microbatch)
        for split in ("validation", "test")}
    write_json(args.output / "results.json", {"config": config, "coverage": state["counts"], **results})
    log(event="finished", validation=results["validation"]["overall"], test=results["test"]["overall"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.microbatch, args.log_every, args.save_every) < 1:
        parser.error("Batch sizes and checkpoint intervals must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
