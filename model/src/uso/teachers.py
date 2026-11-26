"""One offline teacher per process. Keep verified labels and soft annotations together."""

import json
import math
import sys

from .routing import compact
from .values import arithmetic, coordinate, interval, restore

RELEASES = {
    "d1": ("LiquidAI/d1-2B", "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"),
    "extract": (
        "LiquidAI/LFM2-1.2B-Extract",
        "e68bdd9af162cfca7d806b456a7a56406e6194fa",
    ),
    "clairic": ("Cloudflare/clairic", "2c161be5cc71bacd6605b99a8c07547e58cfa434"),
    "flash": ("Cloudflare/clairic-flash", "36ad68b999560f56b57ef16a22180f8cb83c6d77"),
}


def worker(name, device):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    model_id, rev = RELEASES[name]
    options = {"revision": rev, "trust_remote_code": True}
    if name == "d1":
        model = (
            AutoModel.from_pretrained(model_id, dtype="auto", **options)
            .to(device)
            .eval()
        )

        def decide(doc, spec, instruction):
            boolean = spec["type"] == "boolean"
            q = {"type": "noul" if boolean else "choice", "instructions": instruction}
            if not boolean:
                q["criteria"] = {opt: opt for opt in spec["options"]}
            answer = model.system_one(doc, {"answer": q})["answers"]["answer"]
            probs = (
                [answer["noul"], 1 - answer["noul"]]
                if boolean
                else [answer["probabilities"][opt] for opt in spec["options"]]
            )
            return None, {"probabilities": probs, "confidence": max(probs)}

        return decide
    if name == "extract":
        tok = AutoTokenizer.from_pretrained(model_id, **options)
        model = (
            AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", **options)
            .to(device)
            .eval()
        )

        def extract(doc, spec, instruction):
            prompt = [
                {
                    "role": "system",
                    "content": 'Return JSON with one key "value". '
                    + instruction
                    + " "
                    + compact(spec),
                },
                {"role": "user", "content": doc},
            ]
            inputs = tok.apply_chat_template(
                prompt,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
            answer = json.loads(
                tok.decode(
                    out[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
                )
            )
            return answer["value"], {}

        return extract
    path = snapshot_download(model_id, revision=rev)
    sys.path.insert(0, path)
    from clairic_model import load_release_model, systemone

    model, processor = load_release_model(path, device=device)

    def clairic(doc, spec, instruction):
        kind = spec["type"]
        field = {
            k: v
            for k, v in spec.items()
            if k in {"type", "min", "max", "horizon", "scale", "interval"}
        }
        field["instructions"] = instruction
        if kind == "estimate_temporal":
            field.update(
                type="estimate",
                min=coordinate(spec, spec["min"]),
                max=coordinate(spec, spec["max"]),
            )
            field["instructions"] += (
                " Report in seconds since midnight for time, otherwise Unix epoch seconds UTC."
            )
        if kind == "forecast":
            field.setdefault("interval", "day")
        answer = systemone(
            model,
            processor,
            {
                "state": doc,
                "fields": {"answer": field},
                "options": {"include_quantiles": True},
            },
        )
        a = answer["answers"]["answer"]
        if (
            answer.get("truncated")
            or a.get("complete") is False
            or a.get("valid") is False
        ):
            raise ValueError("Incomplete teacher response")
        meta = {k: a[k] for k in ("confidence", "p_null") if a.get(k) is not None}
        if kind not in ("estimate", "estimate_temporal", "forecast"):
            return a.get("value", a.get(kind)), meta
        results = []
        for step in a["steps"] if kind == "forecast" else [a]:
            qs = step["quantiles"]
            if isinstance(qs, dict):
                qs = [
                    v
                    for _, v in sorted(
                        qs.items(), key=lambda pair: float(pair[0].lstrip("pq"))
                    )
                ]
            if len(qs) != 99 or qs[9] >= qs[89]:
                raise ValueError("Teacher did not return 99 usable quantiles")
            if kind == "estimate_temporal":
                lo, hi = interval(spec)
                qs = [
                    restore(
                        spec,
                        ((math.log(x) if spec.get("scale") == "log" else x) - lo)
                        / (hi - lo),
                    )
                    for x in qs
                ]
            results.append(
                {"quantiles": qs, "median": qs[49], "p10": qs[9], "p90": qs[89]}
            )
        return results if kind == "forecast" else results[0], meta

    return clairic


def harvest(records, name, device):
    import torch

    run = worker(name, device)
    families = {
        "d1": {"boolean", "enum"},
        "extract": {"text", "string", "number", "float"},
    }
    supported = families.get(
        name,
        {
            "compute",
            "date",
            "datetime",
            "time",
            "duration",
            "estimate",
            "estimate_temporal",
            "forecast",
        },
    )

    def annotate(row):
        annotations = row.setdefault("annotations", {})
        provenance = row.setdefault("teachers", {})
        if "target" not in row:
            spec = row["schema"]
            kind = spec["type"]
            if kind not in supported and not (
                name == "extract" and kind in ("object", "list")
            ):
                raise ValueError(
                    f"{name} cannot label this schema without an existing target"
                )
            if kind in ("compute", "duration"):
                raise ValueError(
                    "Supply a verified expression or ISO duration for this target"
                )
            with torch.inference_mode():
                value, meta = run(
                    row["document"],
                    spec,
                    spec.get("instructions", "Return the requested field."),
                )
            if name == "d1":
                options = [True, False] if kind == "boolean" else spec["options"]
                value = options[
                    max(range(len(options)), key=meta["probabilities"].__getitem__)
                ]
            row["target"] = value
            annotations["[]"] = meta
            provenance["[]"] = list(RELEASES[name])
            return row

        def visit(spec, gold, path):
            kind = spec["type"]
            if kind == "object" and isinstance(gold, dict):
                return {
                    k: visit(s, gold[k], (*path, k)) for k, s in spec["fields"].items()
                }
            if kind == "list" and isinstance(gold, list):
                return [
                    visit(spec["items"], item, (*path, i))
                    for i, item in enumerate(gold)
                ]
            if kind not in supported or gold is None:
                return gold
            instruction = spec.get("instructions", "Return the field " + compact(path))
            doc = row["document"]
            if row.get("reference_date"):
                doc += "\nReference date: " + row["reference_date"]
            with torch.inference_mode():
                try:
                    value, meta = run(doc, spec, instruction)
                except (ValueError, KeyError) as exc:
                    row.setdefault("rejected_teacher_targets", []).append(
                        {"path": path, "teacher": RELEASES[name], "reason": str(exc)}
                    )
                    return gold
            key = compact(path)
            if kind in ("estimate", "estimate_temporal", "forecast"):
                items = value if kind == "forecast" else [value]
                golds = gold if kind == "forecast" else [gold]
                for item, observed in zip(items, golds, strict=True):
                    observed = (
                        observed.get("observed")
                        if isinstance(observed, dict)
                        else observed
                    )
                    if observed is not None:
                        item["observed"] = observed
                gold = items if kind == "forecast" else items[0]
            elif kind == "compute":
                exact = arithmetic(str(gold), row.get("reference_date"))
                if str(value) != str(exact) and not (
                    isinstance(exact, (int, float))
                    and value is not None
                    and math.isclose(float(value), exact)
                ):
                    return gold
            elif name == "extract" and str(value) != str(gold):
                return gold
            annotations.setdefault(key, {}).update(meta)
            provenance[key] = list(RELEASES[name])
            return gold

        row["target"] = visit(row["schema"], row["target"], ())
        return row

    yield from map(annotate, records)


def baseline(records, name, device):
    """Measure a teacher on compatible scalar schemas without exposing labels."""
    import time

    import torch

    run = worker(name, device)
    supported = {
        "d1": {"boolean", "enum"},
        "extract": {"string", "text", "number", "float"},
    }
    kinds = supported.get(
        name,
        {
            "estimate",
            "estimate_temporal",
            "forecast",
            "compute",
            "date",
            "time",
            "datetime",
        },
    )
    for row in records:
        key = {
            "source": row["source"],
            "source_id": row["source_id"],
            "teacher": RELEASES[name],
        }
        spec = row["schema"]
        if spec["type"] not in kinds:
            raise ValueError(f"Choose a held-out scalar schema supported by {name}")
        state = row["document"]
        if row.get("reference_date"):
            state += "\nReference date: " + row["reference_date"]
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                value, meta = run(
                    state, spec, spec.get("instructions", "Answer the requested field.")
                )
            if name == "d1":
                labels = [True, False] if spec["type"] == "boolean" else spec["options"]
                probs = meta["probabilities"]
                value = {
                    "value": labels[max(range(len(labels)), key=probs.__getitem__)],
                    "options": labels,
                    "probabilities": probs,
                }
            yield {**key, "value": value, "seconds": time.perf_counter() - started}
        except (ValueError, TypeError, KeyError) as exc:
            yield {**key, "error": str(exc), "seconds": time.perf_counter() - started}
