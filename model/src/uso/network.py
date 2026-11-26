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
        self.dist = self.mlp(hidden, width, 100)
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
            inc = F.softplus(heads.dist(h)) + 1e-5
            u = inc.cumsum(-1)[..., :-1] / inc.sum(-1, keepdim=True)
            return torch.sigmoid(
                torch.logit(u.clamp(1e-7, 1 - 1e-7))
                * heads.quantile_scale.clamp(-4, 4).exp()
                + heads.quantile_bias
            )
        if family in ("string", "text"):
            weight = self.backbone.get_output_embeddings().weight
            if choices is not None:
                weight = weight.index_select(0, self.ids(choices))
            return F.linear(getattr(heads, family)(h).to(weight.dtype), weight).float()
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
        self.heads.load_state_dict(load_file(str(path)))
