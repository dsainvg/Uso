"""Check Qwen records with a separate decision model; save its calibrated verdicts."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel

MODEL = "LiquidAI/d1-2B"
REV = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
PROMPT = {
    "check": {
        "type": "choice",
        "instructions": "Review both proposed extraction answers against the passage. Select the applicable verdict.",
        "criteria": {
            "accept": "Both proposed answers are uniquely supported. A null means the passage leaves its answer unknown.",
            "reject": "At least one answer is wrong, contradicted, or ambiguous in the passage.",
        },
    }
}


def item(doc, questions, values):
    return (
        doc
        + "\n\nProposed extraction:\n"
        + json.dumps(list(zip(questions, values, strict=True))),
        PROMPT,
    )


@torch.inference_mode()
def review(root):
    m = (
        AutoModel.from_pretrained(
            MODEL,
            revision=REV,
            trust_remote_code=True,
            local_files_only=True,
            dtype="auto",
        )
        .to("cuda")
        .eval()
    )
    controls = [
        (
            "The bus runs from Elm to Alder.",
            ["Which is the origin?", "Which is the destination?"],
            ["Elm", "Alder"],
        ),
        (
            "The proposal was 300 units. Only 70 were approved.",
            ["Requested units?", "Approved units?"],
            [300, 70],
        ),
        (
            "Vera left the shift and Sal took over.",
            ["Who left?", "Who took over?"],
            ["Vera", "Sal"],
        ),
        (
            "The meeting moved from 2026-09-01 to 2026-09-04.",
            ["Original date?", "New date?"],
            ["2026-09-01", "2026-09-04"],
        ),
        (
            "Neither person paid, but the booking is confirmed.",
            ["Is the booking confirmed?", "Has anyone paid?"],
            [True, False],
        ),
        (
            "The bill lists 25.50; the customer paid 20.00.",
            ["What was billed?", "What was paid?"],
            [25.5, 20.0],
        ),
    ]
    calibration = []
    for doc, qs, vs in controls:
        calibration.extend([item(doc, qs, vs), item(doc, qs, vs[::-1])])

    def score(batch):
        result = m.system_one_batch(batch)
        return [r["answers"]["check"]["probabilities"][0] for r in result]

    scores = score(calibration)
    correct = sum((p > 0.5) == (i % 2 == 0) for i, p in enumerate(scores))
    (root / "review-calibration.json").write_text(
        json.dumps(
            {
                "model": MODEL,
                "revision": REV,
                "correct": correct,
                "total": len(scores),
                "accept_probabilities": scores,
            },
            indent=2,
        )
    )
    if correct < 10:
        raise RuntimeError(
            f"Decision reviewer only got {correct}/{len(scores)} controls"
        )
    records = [
        json.loads(l)
        for l in (root / "original/verified.jsonl").read_text().splitlines()
    ]
    with (root / "reviews.jsonl").open("w", encoding="utf8") as f:
        for start in range(0, len(records), 12):
            batch = records[start : start + 12]
            checks = [
                item(
                    r["document"],
                    [s["instructions"] for s in r["schema"]["fields"].values()],
                    list(r["target"].values()),
                )
                for r in batch
            ]
            for r, prob in zip(batch, score(checks), strict=True):
                print(json.dumps([r["source_id"], prob]), file=f)
    print("Reviewed", len(records), "controls", correct, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    review(parser.parse_args().root)
