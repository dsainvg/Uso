"""Compile supervision and execute the same slot protocol at inference."""

import random
from collections import defaultdict
from dataclasses import asdict
from itertools import groupby

import torch
from torch.nn import functional as F

from .routing import Event, Router


class Trace:
    training = True

    def __init__(self, annotations, limit, noise=0.0, rng=None):
        self.annotations = annotations
        self.limit = limit
        self.noise = noise
        self.rng = rng or random.Random(0)
        self.ids = []
        self.events = []

    @property
    def position(self):
        return len(self.ids) - 1

    def append(self, ids):
        if len(self.ids) + len(ids) > self.limit:
            raise ValueError("Document exceeds configured context")
        self.ids.extend(ids)

    def choose(self, event):
        self.events.append(event)
        if event.family == "dist":
            qs, observed = event.target
            return qs or [observed] * 99
        if event.family == "decision" and self.noise and self.rng.random() < self.noise:
            probs = event.target[:]
            self.rng.shuffle(probs)
            return probs
        return event.target


def compile_row(tokenizer, row, limit, noise=0.0, rng=None):
    trace = Trace(row.get("annotations", {}), limit, noise, rng)
    router = Router(
        tokenizer, trace, row["document"], row["schema"], row.get("reference_date")
    )
    router.field(row["schema"], gold=row["target"])
    return trace


class Cached:
    training = False

    def __init__(self, model, limit):
        self.model = model
        self.annotations = {}
        self.position = -1
        self.pending = []
        self.limit = limit
        self.cache = None
        self.hidden = None

    def append(self, ids):
        self.position += len(ids)
        if self.position >= self.limit:
            raise ValueError("Request exceeds configured context")
        self.pending.extend(ids)

    def choose(self, event):
        if self.pending:
            # Short-convolution cache updates may require single-token continuation.
            chunks = (
                [self.pending] if self.cache is None else ([x] for x in self.pending)
            )
            for chunk in chunks:
                out = self.model(self.model.ids([chunk]), cache=self.cache, cached=True)
                self.cache = out.past_key_values
                self.hidden = out.last_hidden_state[:, -1]
            self.pending = []
        scores = self.model.scores(event.family, self.hidden, event.choices)[0]
        if event.family == "gate":
            return scores.sigmoid().tolist()
        if event.family == "decision":
            return scores.softmax(-1).tolist()
        if event.family == "dist":
            return scores.tolist()
        index = scores.argmax().item()
        return index if event.choices is None else event.choices[index]


@torch.inference_mode()
def predict(model, row, limit=2048):
    model.eval()
    router = Router(
        model.tokenizer,
        Cached(model, limit),
        row["document"],
        row["schema"],
        row.get("reference_date"),
    )
    return {"value": router.field(row["schema"]), "slots": router.metadata}


def freeze_choices(value):
    if isinstance(value, (list, tuple)):
        return tuple(map(freeze_choices, value))
    return value


def losses(model, traces):
    ids, positions, groups = [], [], defaultdict(list)
    for doc, trace in enumerate(traces):
        offset = len(ids)
        ids.extend(trace.ids)
        positions.extend(range(len(trace.ids)))
        for event in trace.events:
            groups[event.family, freeze_choices(event.choices)].append(
                (offset + event.position, (doc, event.slot), event.target)
            )
    hidden = model(
        model.ids([ids]), positions=model.ids([positions])
    ).last_hidden_state[0]
    slot_losses = defaultdict(lambda: defaultdict(list))
    for (family, choices), entries in groups.items():
        indexes, slots, targets = zip(*entries)
        h = hidden.index_select(0, model.ids(indexes))
        # Bound lexical-logit memory independently of the packed sequence length.
        for start in range(0, len(entries), 32):
            end = start + 32
            pred = model.scores(family, h[start:end], choices)
            ys = targets[start:end]
            if family == "gate":
                y = pred.new_tensor(ys)
                if not ((y >= 0) & (y <= 1)).all():
                    raise ValueError("Gate target outside [0, 1]")
                loss = F.binary_cross_entropy_with_logits(
                    pred, y, reduction="none"
                ).mean(-1)
            elif family == "decision":
                y = pred.new_tensor(ys)
                loss = F.kl_div(pred.log_softmax(-1), y, reduction="none").sum(-1)
                loss += 0.25 * (pred.softmax(-1) - y).square().sum(-1)
            elif family == "dist":
                levels = torch.arange(1, 100, device=pred.device) / 100
                terms = []
                for p, (qs, obs) in zip(pred, ys):
                    cost = p.new_zeros(())
                    if qs:
                        cost = cost + F.huber_loss(p, p.new_tensor(qs))
                    if obs is not None:
                        err = obs - p
                        cost = (
                            cost
                            + torch.maximum(levels * err, (levels - 1) * err).mean()
                        )
                    terms.append(cost)
                loss = torch.stack(terms)
            else:
                labels = ys if choices is None else [choices.index(y) for y in ys]
                loss = F.cross_entropy(pred, model.ids(labels), reduction="none")
            for slot, values in groupby(
                zip(slots[start:end], loss.unbind()), key=lambda p: p[0]
            ):
                slot_losses[family][slot].extend(x[1] for x in values)
    return {
        family: torch.stack(
            [torch.stack(values).mean() for values in by_slot.values()]
        ).mean()
        for family, by_slot in slot_losses.items()
    }


def serialize(trace):
    return [asdict(event) for event in trace.events]


def deserialize(ids, events):
    trace = Trace({}, len(ids))
    trace.ids = ids
    trace.events = [Event(**e) for e in events]
    return trace
