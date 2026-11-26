"""One schema traversal for both teacher forcing and cached inference."""

import json
import math
from dataclasses import dataclass
from functools import lru_cache

import regex

from .grammar import allowed
from .values import MATH, TEMP, normalize, restore, scalar, validate


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@dataclass
class Event:
    family: str
    position: int
    slot: int
    choices: object = None
    target: object = None


class Router:
    def __init__(
        self,
        tokenizer,
        driver,
        document,
        schema,
        reference=None,
        max_items=32,
        max_tokens=128,
    ):
        validate(schema)
        self.tokenizer = tokenizer
        self.driver = driver
        self.reference = reference
        self.max_items = max_items
        self.max_tokens = max_tokens
        self.slot = 0
        self.encode = lru_cache(maxsize=1024)(
            lambda s: tuple(tokenizer.encode(s, add_special_tokens=False))
        )
        ids = set(self.encode(document))
        for ch in set(document):
            ids.update(self.encode(ch))
        self.eos = tokenizer.eos_token_id
        self.active = sorted(ids.difference(tokenizer.all_special_ids)) + [self.eos]
        self.metadata = {}
        self.feed(
            compact(
                {"document": document, "schema": schema, "reference_date": reference}
            )
        )

    def feed(self, text):
        self.driver.append(self.encode(text))

    def ask(self, family, choices=None, target=None):
        return self.driver.choose(
            Event(family, self.driver.position, self.slot, choices, target)
        )

    def field(self, spec, label="$", gold=None, path=()):
        self.slot += 1
        kind = spec["type"]
        self.feed("<SLOT_START>" + compact(label))
        absent = gold is None or (kind == "list" and gold == [])
        soft = self.driver.annotations.get(compact(path), {})
        target = [soft.get("p_null", float(absent)), soft.get("confidence", 1.0)]
        gate = self.ask("gate", target=target)
        self.metadata[compact(path)] = dict(zip(("p_null", "confidence"), gate))
        stop = absent if self.driver.training else gate[0] >= 0.5
        if stop:
            result = [] if kind == "list" else None
            self.feed(compact(result))
        elif kind == "object":
            result = {}
            for name, child in spec["fields"].items():
                result[name] = self.field(
                    child,
                    name,
                    gold[name] if self.driver.training else None,
                    (*path, name),
                )
        elif kind == "list":
            result = []
            for i in range(self.max_items + 1):
                self.slot += 1
                self.feed("<ITEM>")
                done = self.driver.training and i >= len(gold)
                gate = self.ask("gate", target=[float(done), 1.0])
                should_stop = done if self.driver.training else gate[0] >= 0.5
                if should_stop:
                    break
                if i == self.max_items:
                    raise ValueError("List exceeds item limit")
                result.append(
                    self.field(
                        spec["items"],
                        i,
                        gold[i] if self.driver.training else None,
                        (*path, i),
                    )
                )
            self.feed("<END_LIST>")
        elif kind in ("boolean", "enum"):
            options = [True, False] if kind == "boolean" else spec["options"]
            weights = None
            if self.driver.training:
                weights = soft.get("probabilities")
                if weights is None:
                    weights = [float(option == gold) for option in options]
                if (
                    len(weights) != len(options)
                    or any(not 0 <= p <= 1 for p in weights)
                    or not math.isclose(sum(weights), 1, abs_tol=1e-5)
                ):
                    raise ValueError("Invalid categorical targets")
            probs = self.ask(
                "decision",
                [
                    self.encode(str(opt).lower() if kind == "boolean" else opt)
                    for opt in options
                ],
                weights,
            )
            index = max(range(len(options)), key=probs.__getitem__)
            result = {
                "value": options[index],
                "probabilities": probs,
                "options": options,
            }
            self.feed("<CHOICE>" + compact([options[index], round(probs[index], 3)]))
        elif kind in ("forecast", "estimate", "estimate_temporal"):
            steps = []
            for i in range(spec["horizon"] if kind == "forecast" else 1):
                self.feed(f"<HORIZON>{i}")
                target = None
                if self.driver.training:
                    item = gold[i] if kind == "forecast" else gold
                    item = item if isinstance(item, dict) else {"observed": item}
                    qs = [normalize(spec, q) for q in item.get("quantiles", [])]
                    obs = (
                        normalize(spec, item["observed"])
                        if "observed" in item
                        else None
                    )
                    if qs and (len(qs) != 99 or sorted(qs) != qs or qs[9] >= qs[89]):
                        raise ValueError("Expected 99 ordered, nondegenerate quantiles")
                    if not qs and obs is None:
                        raise ValueError("Missing distribution supervision")
                    target = (qs, obs)
                values = [restore(spec, q) for q in self.ask("dist", target=target)]
                summary = dict(
                    zip(("p10", "median", "p90"), (values[9], values[49], values[89]))
                )
                self.feed("<EST>" + compact(summary))
                steps.append({**summary, "quantiles": values})
            result = steps if kind == "forecast" else steps[0]
        else:
            result = self.sequence(spec, gold)
        self.feed("<END_SLOT>")
        return result

    def sequence(self, spec, gold):
        kind = spec["type"]
        lexical = kind in ("text", "string")
        family = (
            kind
            if lexical
            else "math"
            if kind in ("float", "number", "compute")
            else "temporal"
        )
        vocab = MATH if family == "math" else TEMP
        prefix = ""
        output = []
        targets = []
        if self.driver.training:
            raw = str(gold)
            if lexical:
                targets = list(self.encode(raw)) + [self.eos]
                if kind == "string" and not set(targets).issubset(self.active):
                    targets = [token for char in raw for token in self.encode(char)] + [
                        self.eos
                    ]
                    if (
                        self.tokenizer.decode(
                            targets[:-1], clean_up_tokenization_spaces=False
                        )
                        != raw
                    ):
                        raise ValueError(
                            "Target cannot round-trip through grounded character tokens"
                        )
            else:
                chars = regex.findall(r"DAYS\(|MIN\(|MAX\(|ROUND\(|\S", raw)
                targets = [vocab.index(c) for c in chars] + [len(vocab)]
        for i in range(self.max_tokens + 1):
            if lexical:
                choices = self.active if kind == "string" else None
            else:
                choices = [j for j, ch in enumerate(vocab) if allowed(kind, prefix, ch)]
                try:
                    scalar(spec, prefix, self.reference)
                except (ValueError, ArithmeticError, SyntaxError, TypeError):
                    pass
                else:
                    choices.append(len(vocab))
            if choices == []:
                raise ValueError(f"No valid continuation for {kind} at {prefix!r}")
            target = targets[i] if self.driver.training else None
            if target is not None and choices is not None and target not in choices:
                raise ValueError(f"Invalid grounded or grammatical target for {kind}")
            token = self.ask(family, choices, target)
            if token == (self.eos if lexical else len(vocab)):
                if lexical:
                    return self.tokenizer.decode(
                        output, clean_up_tokenization_spaces=False
                    )
                value = scalar(spec, prefix, self.reference)
                if kind == "compute":
                    self.feed("=" + compact(value))
                return value
            if lexical:
                output.append(token)
                self.driver.append([token])
            else:
                prefix += vocab[token]
                self.feed(vocab[token])
        raise ValueError(f"{kind} exceeds slot token budget")
