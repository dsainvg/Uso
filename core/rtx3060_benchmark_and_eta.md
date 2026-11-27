# RTX 3060 Benchmark Results and Runtime ETAs

Baseline measurements collected on a single **NVIDIA GeForce RTX 3060 (12 GB VRAM)** (`11,909 MiB` usable) to validate memory fit and project prototype and full-curriculum runtimes against [unified_lfm_multi_head_distillation_compute_plan.md](./unified_lfm_multi_head_distillation_compute_plan.md).

## 1. Student Training (`LFM3-1.7B-Base` 4-bit NF4 + LoRA)

Model: `LiquidAI/LFM3-1.7B-Base` (revision `7bca5038823c0d0f14efe06439109354a10e014c`) with USO multi-head architecture in 4-bit NF4 + LoRA, benchmarked on synthetic data in [training.py](../model/src/uso/training.py).

| Profile | Phase | Token Budget | Measured Speed | Peak VRAM | Projected Time |
|---|---|---:|---:|---:|---:|
| **Prototype** (`ctx=768`, `r=8`, unpacked) | Phase 1 (Frozen Backbone) | 8,192 | 401.34 tok/s | 1.36 GiB | 20.4 s |
| **Prototype** (`ctx=768`, `r=8`, unpacked) | Phase 2 (Joint Distillation) | 32,768 | 52.77 tok/s | 1.55 GiB | 10.4 min |
| **Prototype** (`ctx=768`, `r=8`, unpacked) | Phase 3 (Annealing) | 8,192 | 50.72 tok/s | 1.53 GiB | 2.7 min |
| **Prototype Total** | — | **49,152** | — | **1.55 GiB** | **~13.4 min** |
| **Full** (`ctx=4096`, `r=64`, packed) | Phase 1 (Frozen Backbone) | 300,000,000 | 2,275.47 tok/s | 1.72 GiB | 36.6 hr (~1.53 d) |
| **Full** (`ctx=4096`, `r=64`, packed) | Phase 2 (Joint Distillation) | 2,100,000,000 | 726.91 tok/s | 3.69 GiB | 802.5 hr (~33.44 d) |
| **Full** (`ctx=4096`, `r=64`, packed) | Phase 3 (Annealing) | 400,000,000 | 828.04 tok/s | 3.27 GiB | 134.2 hr (~5.59 d) |
| **Full Total** | — | **2,800,000,000** | — | **3.69 GiB** | **~973.3 hr (~40.6 days)** |

*Note: Projected times cover training steps only and exclude model load, dataset tokenization, checkpoint writes, and the ~15-minute L-BFGS post-hoc calibration pass.*

---

## 2. Offline Teacher Generation (Plan Workload A: 500k Docs)

Plan Workload A assumes **500,000 documents** with an average **1,500-token prompt** (and **250 output tokens** for generative teachers).

| Teacher Model | Runtime & Quantization | Measured Throughput / Latency | Plan Doc Share | Projected Time (RTX 3060) |
|---|---|---|---|---|
| `Cloudflare/clairic` (27B) | `llama.cpp` Q4_K_M (`ngl=32`, partial offload, `15.61 GiB`) | `10.81 tok/s` (`pp1500`), `0.18 tok/s` (`tg32`) | 140k | ~225 days (prefill only) to ~6.8 years (at 250 out tok) — **not viable on 12 GB** |
| `Cloudflare/clairic-flash` (9B) | Transformers INT8 | OOM at ~1,500+ tokens; `2.16–2.33 s/req` at `401–508` tokens | 180k | — |
| `Cloudflare/clairic-flash` (9B) | Transformers 4-bit NF4 (`1,766–1,873` input tokens, 1 pass) | **1.36 s/req** (`compute`), **1.45 s/req** (`forecast`); ~**1.40 s/req** avg | 180k (or 320k replacing 27B) | **~2.9 days** (180k) / **~5.2 days** (320k) |
| `LiquidAI/d1-2B` | Transformers BF16 (1-pass `choice`, rev `a6bce774`) | **0.334 s/req** (warm avg) | Split of 350k | **~16.2 hr** (175k) to **~32.5 hr** (350k) |
| `LiquidAI/LFM2-1.2B-Extract` | `llama.cpp` Q4_K_M (`ngl=99`) *(fastest)* | `4,886.22 tok/s` (`pp1500`), `137.31 tok/s` (`tg64`) | Split of 350k | **~1.1–1.4 days** (at 30–50 out tok) / **~4.3 days** (at 250 out tok) for 175k docs |
| `LiquidAI/LFM2-1.2B-Extract` | `vLLM` FP16 (`batch=8`, `1,553` prompt tok, `23–57` out tok) | **0.808 s/req** (`6.465 s` per 8-req batch; `4.41 s/req` at `batch=1`) | Split of 350k | **~1.6 days** (175k) to **~3.3 days** (350k) |
| `LiquidAI/LFM2-1.2B-Extract` | Transformers BF16 *(without `causal_conv1d` kernel)* | **2.92 s/req** (`1,546` prompt, `27` out tok) | Split of 350k | **~5.9 days** (175k) to **~11.8 days** (350k) |

---

## 3. Key Takeaways for Bigger GPU Runs

1. **RTX 3060 12 GB is sufficient for prototyping (~13.4 min training)**, but a full 500k-doc / 2.8B-token run would take **~48–51 days** continuously even when substituting `Clairic-Flash-9B` (4-bit) for `Clairic-27B`.
2. **`Clairic-27B` requires >= 32–40 GB VRAM** (e.g., A100-80G / H100-80G, or 2× 24 GB GPUs) to avoid CPU offload, which reduced `tg32` decode speed to `0.18 tok/s` on the 3060.
3. **`Clairic-Flash-9B` and `d1-2B` timings are per-pass** (`output_tokens = 0` head readouts). Multi-field documents (5–6 fields/doc in the plan) scale proportionally with the number of schema passes unless batched or grouped.
4. **For `LFM2-1.2B-Extract`**, `llama.cpp` Q4_K_M (`4,886 tok/s` prefill, `137 tok/s` decode) and `vLLM` batched inference (`0.81 s/req`) are 3.6×–5.5× faster than unoptimized Transformers without `causal_conv1d`.
