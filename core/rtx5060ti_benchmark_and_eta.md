# RTX 5060 Ti Benchmark Results and Runtime ETAs

Baseline measurements collected on a single **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)** (`16,311 MiB` total, `15,383 MiB` free at start; PyTorch `2.14.0+cu130`, `transformers==5.19.0` isolated) and compared against [rtx3060_benchmark_and_eta.md](./rtx3060_benchmark_and_eta.md) and [unified_lfm_multi_head_distillation_compute_plan.md](./unified_lfm_multi_head_distillation_compute_plan.md).

## 1. Student Training (`LFM3-1.7B-Base` 4-bit NF4 + LoRA)

Model: `LiquidAI/LFM3-1.7B-Base` (revision `7bca5038823c0d0f14efe06439109354a10e014c`) with USO multi-head architecture in 4-bit NF4 + LoRA, benchmarked on synthetic data in [training.py](../model/src/uso/training.py).

| Profile | Phase | Token Budget | 5060 Ti Speed | Peak VRAM | 5060 Ti ETA | 3060 ETA |
|---|---|---:|---:|---:|---:|---:|
| **Prototype** (`ctx=768`, `r=8`, unpacked) | Phase 1 (Frozen Backbone) | 8,192 | 5,404.33 tok/s | 1.40 GiB | 1.5 s | 20.4 s |
| **Prototype** (`ctx=768`, `r=8`, unpacked) | Phase 2 (Joint Distillation) | 32,768 | 1,521.51 tok/s | 1.58 GiB | 21.5 s | 10.4 min |
| **Prototype** (`ctx=768`, `r=8`, unpacked) | Phase 3 (Annealing) | 8,192 | 1,523.06 tok/s | 1.56 GiB | 5.4 s | 2.7 min |
| **Prototype Total** | — | **49,152** | — | **1.58 GiB** | **~28.4 s** | **~13.4 min** |
| **Full** (`ctx=4096`, `r=64`, packed) | Phase 1 (Frozen Backbone) | 300,000,000 | 7,415.21 tok/s | 1.76 GiB | 11.2 hr | 36.6 hr |
| **Full** (`ctx=4096`, `r=64`, packed) | Phase 2 (Joint Distillation) | 2,100,000,000 | 1,647.77 tok/s | 3.71 GiB | 354.0 hr (~14.75 d) | 802.5 hr (~33.44 d) |
| **Full** (`ctx=4096`, `r=64`, packed) | Phase 3 (Annealing) | 400,000,000 | 1,648.89 tok/s | 3.29 GiB | 67.4 hr (~2.81 d) | 134.2 hr (~5.59 d) |
| **Full Total** | — | **2,800,000,000** | — | **3.71 GiB** | **~432.6 hr (~18.0 days)** | **~40.6 days** |

*Note: Projected times cover training steps only and exclude model load, dataset tokenization, checkpoint writes, and the ~15-minute L-BFGS post-hoc calibration pass.*

---

## 2. Offline Teacher Generation (Plan Workload A: 500k Docs)

Benchmarked in `Transformers` BF16 at ~1,500+ input tokens:

| Teacher Model | Runtime & Precision | Measured Latency | Speedup vs 3060 (`Transformers`) | Projected Time (175k–350k docs) |
|---|---|---:|---:|---|
| `LiquidAI/d1-2B` (rev `a6bce774`) | `Transformers` BF16 (1-pass `choice`) | **0.1303 s/req** (warm avg) | **2.56×** (`0.334 s/req`) | **~6.3–12.7 hr** |
| `LiquidAI/LFM2-1.2B-Extract` (rev `e68bdd9a`) | `Transformers` BF16 (`1,546` prompt, `27` out tok) | **0.2629 s/req** (warm avg) | **11.1×** (`2.92 s/req`) | **~12.8–25.6 hr** |
| `Cloudflare/clairic-flash` (9B) | `Transformers` 4-bit NF4 | Failed (`ImportError`) | — | Requires `transformers` version matching `torch_causal_conv1d_update` (e.g. `5.17.0`) |
| `Cloudflare/clairic` (27B) | — | Not run | — | 16 GB VRAM still requires CPU offload; `llama.cpp` / `vLLM` not installed |

---

## 3. Summary

- **Prototype training** drops from **~13.4 minutes** on the RTX 3060 to **~28.4 seconds** on the RTX 5060 Ti.
- **Full 2.8B-token student training** drops from **~40.6 days** on the RTX 3060 to **~18.0 days** on the RTX 5060 Ti (~2.25× overall speedup).
- **Teacher inference** in `Transformers` BF16 is **2.56× faster** on `d1-2B` and **11.1× faster** on `LFM2-1.2B-Extract`.
