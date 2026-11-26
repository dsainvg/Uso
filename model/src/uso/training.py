"""Token-budget curriculum, compact checkpoints and held-out calibration."""

import json
import os
import random
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F

from .engine import losses
from .network import BASE, REVISION, StructuredLFMModel
from .storage import examples, new_directory


def configuration(profile):
    large = profile == "full"
    return {
        "base": BASE,
        "revision": REVISION,
        "width": 1024 if large else 256,
        "context": 4096 if large else 768,
        "rank": 64 if large else 8,
        "budgets": [300_000_000, 2_100_000_000, 400_000_000]
        if large
        else [8192, 32768, 8192],
        "accumulate": 8 if large else 4,
        "pack": large,
        "seed": 17,
        "mode": "lora",
    }


def save(model, config, destination):
    with new_directory(destination) as folder:
        model.save_heads(folder / "heads.safetensors")
        if isinstance(model.backbone, PeftModel):
            model.backbone.save_pretrained(folder / "adapter")
        elif (
            model.standalone_backbone
            or config["mode"] == "full"
            and any(p.requires_grad for p in model.backbone.parameters())
        ):
            model.backbone.save_pretrained(folder / "backbone")
            model.tokenizer.save_pretrained(folder / "backbone")
        (folder / "config.json").write_text(json.dumps(config, indent=2))


def load(path, device, four_bit):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    source = str(path / "backbone") if (path / "backbone").is_dir() else config["base"]
    model = StructuredLFMModel.load(
        source, config["revision"], config["width"], four_bit, device
    )
    model.standalone_backbone = (path / "backbone").is_dir()
    if (path / "adapter").is_dir():
        model.backbone = PeftModel.from_pretrained(model.backbone, path / "adapter")
    model.load_heads(path / "heads.safetensors")
    return model, config


def batches(path, model, config, phase, rng):
    pending, length = [], 0
    data = examples(path, model, config, 0.15 if phase == 3 else 0.0, rng)
    if dist.is_initialized():
        data = islice(data, dist.get_rank(), None, dist.get_world_size())
    for row, trace in data:
        if row.get("split") != "train":
            raise ValueError("Training input must contain only train rows")
        repeats = 2 if phase == 3 and row["schema"]["type"] in ("list", "object") else 1
        for _ in range(repeats):
            if pending and (
                not config["pack"] or length + len(trace.ids) > config["context"]
            ):
                yield pending
                pending, length = [], 0
            pending.append(trace)
            length += len(trace.ids)
    if pending:
        yield pending


class TrainingStep(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return losses(self.model, batch)


def train(source, output, config, device, four_bit):
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        dist.init_process_group("nccl")
    try:
        _curriculum(source, output, config, device, four_bit)
    finally:
        if distributed:
            dist.destroy_process_group()


def _curriculum(source, output, config, device, four_bit):
    if four_bit and config["mode"] == "full":
        raise ValueError("Full tuning needs floating-point backbone weights")
    for phase in (1, 2, 3):
        destination = Path(output) / f"phase-{phase}"
        if destination.exists():
            raise FileExistsError(destination)
    rng = random.Random(config["seed"])
    torch.manual_seed(config["seed"])
    model = StructuredLFMModel.load(
        config["base"], config["revision"], config["width"], four_bit, device
    )
    model.backbone.requires_grad_(False)
    for phase, budget in enumerate(config["budgets"], 1):
        if phase == 2:
            if config["mode"] == "lora":
                adapter = LoraConfig(
                    r=config["rank"],
                    lora_alpha=config["rank"] * 2,
                    target_modules="all-linear",
                    bias="none",
                )
                model.backbone = get_peft_model(model.backbone, adapter)
            else:
                model.backbone.requires_grad_(True)
            model.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.train()
        step = TrainingStep(model)
        if dist.is_initialized():
            step = torch.nn.parallel.DistributedDataParallel(
                step,
                device_ids=[model.device.index],
                find_unused_parameters=True,
            )
        params = [
            {"params": model.heads.parameters(), "lr": 3e-4 if phase == 1 else 1e-4}
        ]
        if phase > 1:
            params.append(
                {
                    "params": [
                        p for p in model.backbone.parameters() if p.requires_grad
                    ],
                    "lr": 1.5e-4 if config["mode"] == "lora" else 2e-5,
                }
            )
        optimizer = torch.optim.AdamW(params)
        ema, consumed, accumulated = {}, 0, 0
        while consumed < budget:
            previous = consumed
            for batch in batches(source, model, config, phase, rng):
                terms = step(batch)
                total = 0
                for name, value in terms.items():
                    magnitude = value.detach().clamp_min(1e-4)
                    ema[name] = 0.98 * ema.get(name, magnitude) + 0.02 * magnitude
                    total = total + (value / ema[name] if phase > 1 else value)
                if not torch.isfinite(total):
                    raise ValueError("Nonfinite training loss")
                total.backward()
                accumulated += 1
                tokens = sum(len(t.ids) for t in batch)
                if dist.is_initialized():
                    count = model.ids(tokens)
                    dist.all_reduce(count)
                    tokens = count.item()
                consumed += tokens
                if accumulated == config["accumulate"] or consumed >= budget:
                    active = [p for p in model.parameters() if p.grad is not None]
                    for p in active:
                        p.grad.div_(accumulated)
                    torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated = 0
                if consumed >= budget:
                    break
            if consumed == previous:
                raise ValueError("No training examples")
        del step
        if not dist.is_initialized() or dist.get_rank() == 0:
            save(model, config, Path(output) / f"phase-{phase}")
        if dist.is_initialized():
            dist.barrier()


def calibrate(source, model, config, dest):
    """Cache raw slot readouts once; LBFGS closures only revisit scalar readouts."""
    model.eval()
    heads = model.heads
    terms = []
    with torch.no_grad():
        heads.log_temperature.zero_()
        heads.quantile_scale.zero_()
        heads.quantile_bias.zero_()
        for row, trace in examples(source, model, config, 0.0, None):
            if row.get("split") not in ("validation", "calibration"):
                raise ValueError("Calibration needs a held-out partition")
            hidden = model(model.ids([trace.ids])).last_hidden_state[0]
            for e in trace.events:
                if e.family in ("decision", "dist"):
                    p = model.scores(
                        e.family, hidden[e.position : e.position + 1], e.choices
                    )[0]
                    terms.append((e.family, p.detach(), e.target))
    if not terms:
        raise ValueError("No calibration slots")
    optimizer = torch.optim.LBFGS(
        [heads.log_temperature, heads.quantile_scale, heads.quantile_bias],
        max_iter=40,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        values = []
        for family, raw, target in terms:
            if family == "decision":
                values.append(
                    -(raw / heads.log_temperature.clamp(-5, 5).exp())
                    .log_softmax(-1)
                    .dot(raw.new_tensor(target))
                )
            else:
                qs, obs = target
                pred = (
                    raw.clamp(1e-7, 1 - 1e-7).logit()
                    * heads.quantile_scale.clamp(-4, 4).exp()
                    + heads.quantile_bias
                ).sigmoid()
                if obs is None:
                    values.append(F.huber_loss(pred, pred.new_tensor(qs)))
                else:
                    levels = torch.arange(1, 100, device=raw.device) / 100
                    error = obs - pred
                    values.append(
                        torch.maximum(levels * error, (levels - 1) * error).mean()
                    )
        loss = torch.stack(values).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    save(model, config, dest)
