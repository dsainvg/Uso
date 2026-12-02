"""Backbone loading, routed projections and student state."""

import math

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .values import MATH, TEMP

BASE = "LiquidAI/LFM3-1.7B-Base"
REVISION = "7bca5038823c0d0f14efe06439109354a10e014c"


DIST_BINS = 256


def bin_quantiles(logits):
    """Invert the histogram CDF, assuming uniform density within each bin."""
    mass = logits.float().softmax(-1)
    cdf = mass.cumsum(-1)
    levels = torch.arange(1, 100, device=mass.device, dtype=mass.dtype) / 100
    levels = levels.expand(*mass.shape[:-1], 99).contiguous()
    bins = torch.searchsorted(cdf.contiguous(), levels).clamp_max(DIST_BINS - 1)
    left = F.pad(cdf[..., :-1], (1, 0)).gather(-1, bins)
    offset = (levels - left) / mass.gather(-1, bins).clamp_min(1e-30)
    return (bins + offset.clamp(0, 1)) / DIST_BINS


class Adapter(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.up = nn.Linear(hidden, 2 * width, bias=False)
        self.down = nn.Linear(width, hidden, bias=False)

    def forward(self, h):
        gate, value = self.up(h).chunk(2, dim=-1)
        return h + self.down(F.silu(gate) * value)


class Heads(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.string = Adapter(hidden, width)
        self.text = Adapter(hidden, width)
        self.math = self.mlp(hidden, width, len(MATH) + 1)
        self.temporal = self.mlp(hidden, width, len(TEMP) + 1)
        self.dist = self.mlp(hidden, width, DIST_BINS)
        self.gate = self.mlp(hidden, min(256, width), 2)
        self.query = nn.Linear(hidden, width, bias=False)
        self.key = nn.Linear(hidden, width, bias=False)
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.quantile_scale = nn.Parameter(torch.zeros(()))
        self.quantile_bias = nn.Parameter(torch.zeros(()))

    @staticmethod
    def mlp(hidden, width, outputs):
        return nn.Sequential(
            nn.Linear(hidden, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, outputs),
        )


class StructuredLFMModel(nn.Module):
    def __init__(self, backbone, tokenizer, width):
        super().__init__()
        self.backbone = backbone
        self.standalone_backbone = False
        self.tokenizer = tokenizer
        emb = backbone.get_input_embeddings().weight
        self.heads = Heads(emb.shape[1], width).to(
            device=emb.device, dtype=torch.float32
        )

    @property
    def device(self):
        return self.heads.query.weight.device

    @classmethod
    def load(
        cls, base=BASE, revision=REVISION, width=256, four_bit=False, device="cuda"
    ):
        options = {"revision": revision, "trust_remote_code": True}
        tokenizer = AutoTokenizer.from_pretrained(base, **options)
        dtype = (
            torch.float32
            if device == "cpu"
            else torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
        quant = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            if four_bit
            else None
        )
        if quant is not None:
            options["quantization_config"] = quant
        backbone = AutoModelForCausalLM.from_pretrained(
            base,
            dtype=dtype,
            device_map={"": device},
            **options,
        )
        return cls(backbone, tokenizer, width)

    def forward(self, ids, positions=None, cache=None, cached=False):
        base = (
            self.backbone.get_base_model()
            if hasattr(self.backbone, "get_base_model")
            else self.backbone
        )
        return base.base_model(
            input_ids=ids,
            position_ids=positions,
            past_key_values=cache,
            use_cache=cached,
            return_dict=True,
        )

    def scores(self, family, h, choices=None):
        h = h.float()
        heads = self.heads
        if family == "decision":
            embedding = self.backbone.get_input_embeddings()
            pooled = torch.stack(
                [embedding(self.ids(tokens)).float().mean(0) for tokens in choices]
            )
            return (
                heads.query(h)
                @ heads.key(pooled).T
                / (
                    math.sqrt(heads.key.out_features)
                    * heads.log_temperature.clamp(-5, 5).exp()
                )
            )
        if family == "dist":
            u = bin_quantiles(heads.dist(h))
            return torch.sigmoid(
                torch.logit(u.clamp(1e-7, 1 - 1e-7))
                * heads.quantile_scale.clamp(-4, 4).exp()
                + heads.quantile_bias
            )
        if family in ("string", "text"):
            weight = self.backbone.get_output_embeddings().weight
            if choices is not None:
                weight = weight.index_select(0, self.ids(choices))
            scores = F.linear(
                getattr(heads, family)(h).to(weight.dtype), weight
            ).float()
            if family == "text":
                if hasattr(self.tokenizer, "__len__"):
                    scores = scores[..., : len(self.tokenizer)]
                special = set(self.tokenizer.all_special_ids) - {
                    self.tokenizer.eos_token_id
                }
                scores.index_fill_(-1, self.ids(sorted(special)), -torch.inf)
            return scores
        scores = getattr(heads, family)(h)
        return (
            scores.index_select(-1, self.ids(choices))
            if choices is not None
            else scores
        )

    def ids(self, values):
        return torch.as_tensor(values, device=self.device, dtype=torch.long)

    def save_heads(self, path):
        save_file(
            {
                k: v.detach().cpu().contiguous()
                for k, v in self.heads.state_dict().items()
            },
            str(path),
        )

    def load_heads(self, path):
        state = load_file(str(path))
        if state["dist.4.bias"].numel() != DIST_BINS:
            raise ValueError(
                "Legacy distribution head: train a fresh 256-bin head checkpoint"
            )
        self.heads.load_state_dict(state)
