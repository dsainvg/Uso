# Remote GPU Benchmark Worklog

Summary of the remote benchmark runs, environment isolation, issues encountered, and cleanup performed across both test machines.

## 1. Machines Tested

| Host | Connection | GPU | Base Environment |
|---|---|---|---|
| `10.72.96.76` (`dell`) | SSH via jump host `10.72.95.87` | NVIDIA GeForce RTX 3060 (12 GB VRAM) | Existing `.venv` + `vLLM` + `llama.cpp` (`llama-b12576-cu128`) |
| `10.5.20.172` (`HP EliteDesk`) | Direct SSH | NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) | Conda `torch_env` (`Python 3.12.14`, `torch 2.14.0+cu130`, `transformers 5.17.0`) |

## 2. Methodology & Environment Isolation

- **No permanent host modifications:** All source archives, downloaded checkpoints, caches (`HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `UV_CACHE_DIR`), and extra Python dependencies (`deps/`) were kept inside isolated temporary directories (`/home/user/.uso-eta-xISba2WT` on `10.72.96.76` and `/home/user/.uso-bench-5060ti` on `10.5.20.172`).
- **Student training harness (`trainbench.py`):** Instrumented [training.py](../model/src/uso/training.py) to run all 3 curriculum phases on synthetic data for both `prototype` and `full` profiles using reduced token budgets (`[4096, 6144, 4096]` and `[16384, 32768, 16384]`), skipping warm-up batches when computing sustained tokens/s and peak VRAM.
- **Teacher inference harnesses:** Timed warm-up + measured passes at ~1,500+ input tokens across `LiquidAI/d1-2B`, `LiquidAI/LFM2-1.2B-Extract`, `Cloudflare/clairic-flash`, and `Cloudflare/clairic` (27B Q4_K_M on `10.72.96.76` only).
- **Disk-conscious sequencing on `10.5.20.172`:** Because `/home` had `36 GB` free, models were downloaded, benchmarked, and deleted one at a time.

## 3. Issues Encountered & Resolutions

1. **`transformers` version mismatch (`5.17.0` vs `5.19.0`):**
   - On `10.5.20.172`, `LFM3-1.7B-Base` and `d1-2B` failed under `transformers==5.17.0` with `KeyError: 'conv'` in RoPE config handling.
   - *Resolution:* Installed `transformers==5.19.0` (`--no-deps`) into the isolated `deps/` directory via `uv` and prepended it to `PYTHONPATH`.
2. **`clairic-flash` dependencies and API compatibility:**
   - On `10.72.96.76`, `clairic-flash` INT8 hit CUDA OOM at ~1,500+ input tokens; switching to 4-bit NF4 (`BitsAndBytesConfig`) succeeded.
   - On `10.5.20.172`, `clairic-flash` required `pydantic` and `jsonschema` (installed into `deps/`), and then hit `ImportError: cannot import name 'torch_causal_conv1d_update'` against `transformers==5.19.0`.
3. **`llama.cpp` CUDA backend path on `10.72.96.76`:**
   - Initial `llama-bench` invocation needed explicit runtime library paths (`ld-linux-x86-64.so.2 --library-path ...`) to load `libggml-cuda.so`.

## 4. Cleanup & Final Verified State

All temporary benchmark directories (`/home/user/.uso-eta-xISba2WT`, `/tmp/uso-gpu-1795713978738292600`, and `/home/user/.uso-bench-5060ti`) were removed and verified absent (`NO_USO_DIRS`) on both hosts:

- **`10.72.96.76` (RTX 3060):** `/home` has `67G` free (`56%` used); GPU is idle (`17 MiB` used, `0%` utilization).
- **`10.5.20.172` (RTX 5060 Ti):** `/home` has `36G` free (`73%` used), `/tmp` has `16G` free; GPU is idle (`459 MiB` used, `0%` utilization).

## 5. Output Reports

- [rtx3060_benchmark_and_eta.md](./rtx3060_benchmark_and_eta.md) — RTX 3060 measurements and ETAs.
- [rtx5060ti_benchmark_and_eta.md](./rtx5060ti_benchmark_and_eta.md) — RTX 5060 Ti measurements and comparison.
