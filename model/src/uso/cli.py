"""Console entry points. No downloads or model allocation at import time."""

import argparse
import json
from itertools import islice
from pathlib import Path

from .storage import rows, write_rows


def main():
    parser = argparse.ArgumentParser(prog="uso")
    commands = parser.add_subparsers(dest="command", required=True)
    corpus = commands.add_parser("prepare")
    corpus.add_argument(
        "source",
        choices=["synthetic", "finqa", "clinc", "tabfact", "tlc", "trips", "m4"],
    )
    corpus.add_argument("output")
    corpus.add_argument("--input")
    corpus.add_argument("--release", help="Upstream file version or commit")
    corpus.add_argument(
        "--split", choices=["train", "validation", "test"], default="train"
    )
    corpus.add_argument("--count", type=int, default=128)
    corpus.add_argument("--seed", type=int, default=17)
    mix = commands.add_parser("mix")
    mix.add_argument("recipe")
    mix.add_argument("output")
    mix.add_argument("--split", default="train")
    mix.add_argument("--seed", type=int, default=17)
    teacher = commands.add_parser("teach")
    teacher.add_argument("teacher", choices=["flash", "clairic", "d1", "extract"])
    baseline = commands.add_parser("baseline")
    baseline.add_argument("teacher", choices=["flash", "clairic", "d1", "extract"])
    pack = commands.add_parser("pack")
    pack.add_argument("--context", type=int, default=768)
    train = commands.add_parser("train")
    train.add_argument("--profile", choices=["prototype", "full"], default="prototype")
    train.add_argument("--config", help="JSON overrides for curriculum settings")
    predict = commands.add_parser("predict")
    calibrate = commands.add_parser("calibrate")
    export = commands.add_parser("export")
    metrics = commands.add_parser("evaluate")
    metrics.add_argument("truth")
    metrics.add_argument("predictions")
    for cmd in (baseline, teacher, pack, train, predict, calibrate):
        cmd.add_argument("input")
    for cmd in (baseline, teacher, pack, train, predict, calibrate, export):
        cmd.add_argument("output")
    for cmd in (predict, calibrate, export):
        cmd.add_argument("--checkpoint", required=True)
    for cmd in (baseline, teacher, train, predict, calibrate, export):
        cmd.add_argument("--device", default="cuda")
    for cmd in (train, calibrate, predict, export):
        cmd.add_argument("--four-bit", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        from . import corpus as adapters

        if args.source == "synthetic":
            data = adapters.synthetic(args.count, args.split, args.seed)
        else:
            if not args.input or not args.release:
                parser.error("External sources require --input and --release")
            data = getattr(adapters, args.source)(args.input, args.split)
        write_rows(
            args.output,
            (
                {**r, "release": args.release or "synthetic-v1"}
                for r in islice(data, args.count)
            ),
        )
    elif args.command == "mix":
        from .mixture import mixture

        write_rows(args.output, mixture(args.recipe, args.split, args.seed))
    elif args.command == "evaluate":
        from .evaluate import evaluate

        print(json.dumps(evaluate(rows(args.truth), rows(args.predictions)), indent=2))
    elif args.command in ("teach", "baseline"):
        from .teachers import baseline as run_baseline
        from .teachers import harvest

        job = harvest if args.command == "teach" else run_baseline
        write_rows(args.output, job(rows(args.input), args.teacher, args.device))
    elif args.command == "pack":
        from transformers import AutoTokenizer

        from .network import BASE, REVISION
        from .storage import pack as make_shards

        tokenizer = AutoTokenizer.from_pretrained(
            BASE, revision=REVISION, trust_remote_code=True
        )
        make_shards(tokenizer, args.input, args.output, args.context, BASE, REVISION)
    elif args.command == "train":
        from .training import configuration
        from .training import train as fit

        config = configuration(args.profile)
        if args.config:
            overrides = json.loads(Path(args.config).read_text())
            if overrides.keys() - config.keys():
                parser.error("Unknown curriculum setting")
            config.update(overrides)
        if (
            len(config["budgets"]) != 3
            or min(config["budgets"]) < 1
            or config["mode"] not in ("lora", "full")
        ):
            parser.error(
                "Expected three positive token budgets and lora or full tuning"
            )
        fit(args.input, args.output, config, args.device, args.four_bit)
    else:
        from .training import calibrate as fit_calibration
        from .training import load

        model, config = load(args.checkpoint, args.device, args.four_bit)
        if args.command == "calibrate":
            fit_calibration(args.input, model, config, args.output)
        elif args.command == "export":
            from .storage import new_directory

            with new_directory(args.output) as folder:
                # PEFT merge into floating point first; export quantization of merged
                # adapters needs a floating checkpoint as its input.
                if hasattr(model.backbone, "merge_and_unload"):
                    if args.four_bit:
                        parser.error(
                            "Export the merged float bundle first, then export that bundle with --four-bit"
                        )
                    model.backbone = model.backbone.merge_and_unload()
                model.backbone.save_pretrained(folder / "backbone")
                model.tokenizer.save_pretrained(folder / "backbone")
                model.save_heads(folder / "heads.safetensors")
                (folder / "config.json").write_text(json.dumps(config, indent=2))
        else:
            from time import perf_counter

            from .engine import predict

            def predictions():
                for i, r in enumerate(rows(args.input)):
                    key = {
                        "source": r.get("source", "request"),
                        "source_id": r.get("source_id", str(i)),
                    }
                    try:
                        started = perf_counter()
                        result = predict(model, r, config["context"])
                        yield {**key, **result, "seconds": perf_counter() - started}
                    except (ValueError, ArithmeticError, SyntaxError) as exc:
                        yield {**key, "error": str(exc)}

            write_rows(args.output, predictions())


if __name__ == "__main__":
    main()
