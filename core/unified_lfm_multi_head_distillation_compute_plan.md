# Unified Structured LFM: Architecture, Multi-Teacher Distillation & Compute Plan

## 1. Executive Summary & Model Stack

This project fuses three specialized "System One" capabilities—literal & structured extraction, calibrated discrete decision-making, and probabilistic/quantile estimation—into a single edge-deployable **Liquid Foundation Model (LFM)** backbone equipped with isolated, syntax-enforcing output heads.

### Recommended Base & Teacher Models
* **Student Backbone:** **`LiquidAI/LFM3-1.7B-Base`** ($d_{\text{model}} = 2048$, hybrid short-convolution + GQA layers, native $32\text{k}$ context).
  * *Optional Multimodal Upgrade:* `LiquidAI/LFM3-VL-2B` if direct receipt/PDF image ingestion is planned later.
  * *Ultra-Light Edge Alternative:* `LiquidAI/LFM2.5-1.2B-Base` if targeting sub-$1\text{ GB}$ quantized RAM budgets.
* **Teacher 1 (Probabilistic, Temporal & Derived Math):** **`Cloudflare/clairic` (27B)** and **`Cloudflare/clairic-flash` (9B)** (Apache-2.0). Used to generate ground-truth $99$-quantile targets for `estimate`, `estimate_temporal`, `forecast`, `p_null` calibration, relative temporal resolution, and `compute` symbolic supervision.
* **Teacher 2 (Calibrated Decisions):** **`LiquidAI/d1-2B` (1.92B)** / **`LiquidAI/d1-3B` (3B)**. Used to produce soft, well-calibrated probability distributions over `boolean` and `enum` candidates.
* **Teacher 3 (Grounded Extraction & Composites):** **`LiquidAI/LFM2-1.2B-Extract`** / **`LFM2.5-VL-1.6B-Extract`**. Used for high-throughput silver supervision on `string`, `text`, `number`, `float`, `object`, and `list<T>`.

> **Licensing Note:** `Cloudflare/clairic` and `clairic-flash` use **Apache-2.0**, whereas Liquid AI's open weights (`LFM3`, `LFM2-Extract`, `d1-2B`) are governed by the **LFM Open License** (free for research and commercial deployments below Liquid AI's revenue cap; requires commercial licensing above that threshold). Keep teacher outputs segregated by provenance so training subsets remain auditable.

---

## 2. Multi-Head Architecture & Token Bridge Design

### 2.1 Core Execution Loop
Layers $0 \dots N$ of `LFM3-1.7B-Base` operate strictly in **LFM native base token space** with a single shared KV cache. At the top of Layer $N$, hidden state $h_N \in \mathbb{R}^{d_{\text{model}}}$ routes into a **type-specific adapter + custom head** selected deterministically from the target schema field type:

1. **Prompt & Schema Encoding:** Input document + target schema (plus optional `reference_date` and `[min, max]` bounds) are prefilled once into the LFM KV cache.
2. **Slot Decoding:** For each schema field, LFM emits a `<SLOT_START>` representation $h_N$.
3. **Head Routing:** A lightweight type-specific MLP adapter transforms $h_N \to z_k \in \mathbb{R}^{d_{\text{head}}}$, projecting strictly onto that head's valid token vocabulary $V_k$ (or continuous distribution space).
4. **Native Feedback Bridge:** Whenever a multi-token head emits custom token $y_t \in V_k$—or when a field finishes inside an `object` or `list<T>` where sibling/downstream fields require causal context—a deterministic `head_to_base_ids` bridge maps $y_t$ back into native LFM token ID(s) fed into Layer $0$ at step $t+1$.

### 2.2 Head Families & Parameter Budget

Grouping your $15$ specification types into **$6$ isolated syntactic adapters + $1$ global null/confidence gate** prevents gradient interference while keeping total added parameters low:

| Head Family | Spec Types Covered | Adapter Architecture | Output Space & Syntactic Enforcement | Added Params |
|---|---|---|---|---|
| **1. `Head_String`** | `string` | SwiGLU Adapter ($2048 \to 2048$) + Dynamic Gather over untied Lexical Matrix | **Strict Input-Token Masking:** Dynamically slices rows $W_{\text{str}}[\text{unique}(\text{input\_ids}) \cup V_{\text{ws/end}}]$. Out-of-context words are mathematically impossible ($0\%$ hallucination). | $\approx 12.6\text{M}$ (shares base lexical rows + $12.6\text{M}$ adapter) |
| **2. `Head_Text`** | `text` | LoRA/MLP Adapter ($2048 \to 2048$) + Base `lm_head` | Full LFM base vocabulary ($|V| \approx 65,536$) up to `<END_SLOT>` for normalized synthesis/paraphrasing. | $\approx 12.6\text{M}$ (reuses base `lm_head` + adapter) |
| **3. `Head_Math`** | `number`, `float`, `compute` | 2-Layer ResMLP ($2048 \to 1024 \to 1024$) + Custom $22$-Token Linear Head | Custom character-level math vocabulary: `0-9`, `.`, `-`, `+`, `*`, `/`, `(`, `)`, `%`, `<END>`. Sub-masks enforce integer-only (`number`), decimal (`float`), or symbolic arithmetic (`compute`, e.g., `3 * 15`), evaluated externally via safe AST. | $\approx 6.3\text{M}$ |
| **4. `Head_Temporal`** | `date`, `time`, `datetime`, `duration` | 2-Layer ResMLP ($2048 \to 1024 \to 1024$) + Custom $24$-Token ISO Head | Custom ISO-8601 & duration character vocabulary: `0-9`, `-`, `:`, `T`, `Z`, `+`, `P`, `Y`, `M`, `W`, `D`, `H`, `S`, `.`, `<END>` + lightweight FSM transition mask so malformed dates cannot decode. | $\approx 6.3\text{M}$ |
| **5. `Head_Decision`** | `boolean`, `enum` | Bilinear / Cross-Option Attention Adapter ($2048 \to 1024$) + Learned Temp $\tau$ | **Zero-token single-step head:** Scores $h_N$ against pooled embeddings of declared enum options (or `[true, false]`). Outputs calibrated probability vector via $\text{Softmax}(s / \tau)$. | $\approx 8.4\text{M}$ |
| **6. `Head_Dist`** | `estimate`, `estimate_temporal`, `forecast` | 3-Layer MLP ($2048 \to 1024 \to 1024 \to 99$) | **Zero-token quantile head:** Outputs $99$ strictly monotonic quantiles ($q_{0.01} \dots q_{0.99}$) inside `[min, max]` (linear or $\log$ scale). For `forecast(H)`, steps $H$ latent horizon tokens sequentially, invoking `Head_Dist` at each step. | $\approx 7.5\text{M}$ |
| **7. `Head_Gate`** | Global (`p_null`, `conf`) | Linear Gate ($2048 \to 256 \to 2$) | Runs at every `<SLOT_START>` before decoding to emit calibrated $p_{\text{null}}$ (triggers `null` or `[]` early exit) and epistemic confidence. | $\approx 0.5\text{M}$ |

* **Total Student Footprint:** $1.70\text{B}$ (LFM3 base) $+ 54.2\text{M}$ (all specialized adapters & heads) $\approx \mathbf{1.75\text{B}}$ **parameters** ($\approx 3.5\text{ GB}$ in BF16, $\approx 1.1\text{ GB}$ in 4-bit GGUF/AWQ).

### 2.3 Key Mathematical Stabilization Tricks
1. **Preventing Quantile Crossing in `Head_Dist`:** Never regress $99$ unconstrained floats directly (which causes $p_{10} > p_{50}$ inversions). Instead, predict $z_1 \dots z_{99}$, convert via normalized positive increments:
   $$u_k = \frac{\sum_{j=1}^{k} \text{Softplus}(z_j)}{\sum_{j=1}^{99} \text{Softplus}(z_j) + \epsilon} \in (0, 1)$$
   and map onto declared bounds `[min, max]`:
   * Linear scale: $\hat{q}_k = \text{min} + u_k (\text{max} - \text{min})$
   * Log scale: $\hat{q}_k = \exp\left(\ln(\text{min}) + u_k (\ln(\text{max}) - \ln(\text{min}))\right)$
   * `estimate_temporal`: Represent `[min, max]` internally as normalized epoch seconds (for `date`/`datetime`) or seconds-since-midnight (for `time`), predict $u_k$ identically, and format quantiles back to ISO strings post-head.
2. **Causal Context Serialization for `object` and `list<T>`:**
   * When an `object` field completes, serialize a compact native-token summary back into the KV cache before advancing to the next field:
     * Generative types (`string`, `text`, `number`, `date`): already in KV cache via token-by-token feedback; append `<END_SLOT>`.
     * `compute`: append `<EXPR> 3 * 15 = 45 <END_SLOT>` (injecting the deterministically evaluated scalar `45` lets downstream fields condition on the *computed answer*!).
     * `enum` / `boolean`: append `<CHOICE> "approved" (0.91) <END_SLOT>`.
     * `estimate`: append `<EST> p10=12.0 p50=18.5 p90=27.0 <END_SLOT>`.
   * For `list<T>`, emit `<ITEM>` slots sequentially until `Head_Gate` triggers `<END_LIST>` ($p_{\text{stop}} > 0.5$). Because sibling `<ITEM>` blocks sit sequentially in the causal KV cache, native self-attention handles deduplication, ranking, and filtering automatically.

---

## 3. Dataset Design & Offline Multi-Teacher Pipeline

Do **not** hold `Clairic-27B`, `d1-2B`, `LFM2-Extract`, and `LFM3-1.7B` in GPU memory simultaneously during training. Running **offline teacher generation** first (using `vLLM` / `SGLang` continuous batching to write Parquet + Safetensors soft-target shards) reduces total GPU hours by roughly $8\times$.

### 3.1 Target Dataset Scale
A sweet-spot distillation corpus for a $1.75\text{B}$ structured model is **$500,000$ multi-schema documents** containing an average of $5$–$6$ fields/decisions per document ($\approx 2.8\text{M}$ typed field supervision targets, $\approx \mathbf{1.4\text{B}}$ **tokens** per epoch).

| Corpus Slice | Doc Count | Primary Teachers | Verification / Filtering Rule |
|---|---|---|---|
| **1. Financial, Invoices, Contracts & Tables** (`compute`, `number`, `float`, `string`, `object`, `list<object>`) | $150\text{k}$ | `LFM2-1.2B-Extract` + `Clairic-Flash-9B` | Programmatic check: `string` tokens must be $\subseteq \text{input\_ids}$; `compute` symbolic expressions verified against ground-truth arithmetic or LLM-generated Python unit tests. |
| **2. Temporal & Logistics Logs** (`date`, `time`, `datetime`, `duration`, `estimate_temporal`) | $80\text{k}$ | `Clairic-Flash-9B` + Synthetic Python `dateutil` Generator | Half synthetic relative expressions ("net 45", "two Fridays after `reference_date`") for exact $100\%$ precision + half real emails/tickets labeled by `Clairic`. |
| **3. Calibrated Classification & Policy Triage** (`boolean`, `enum`, `list<enum>`) | $100\text{k}$ | `LiquidAI/d1-2B` | Store the **full float32 probability vector** over options (not just `argmax`), plus temperature-calibrated out-of-scope / `p_null` examples. |
| **4. Epistemic Estimation & Time-Series Context** (`estimate`, `forecast`) | $100\text{k}$ | `Cloudflare/clairic` (27B FP8) | Store all **$99$ float16 quantiles** + `[min, max]` scale metadata + `p_null`. Filter any sample where teacher interval width is degenerate. |
| **5. Complex Nested Schemas & Edge Cases** (Deep `object`, deduplicated/ranked `list<T>`, empty `[]` & `null` stress tests) | $70\text{k}$ | Ensemble (`Clairic-27B` + `d1-2B` + `LFM2-Extract`) | $25\%$ intentional missing-evidence queries to calibrate `Head_Gate` (`p_null`) and empty list `[]` precision. |

---

## 4. Training Curriculum & Multi-Task Loss Formulation

### 4.1 Critical Engineering Detail: Ragged Multi-Head Batching
In any training batch of $B$ documents, active `<SLOT>` positions belong to *different* output types. Never run Python `for` loops per sample:
1. Run **one unified backbone forward pass** over packed sequences ($L_{\text{pack}} = 4096$ with FlashAttention varlen / document masking) to obtain hidden tensor $H \in \mathbb{R}^{T_{\text{total}} \times 2048}$.
2. Use precomputed integer index tensors (`idx_str`, `idx_math`, `idx_temp`, `idx_dec`, `idx_dist`) to `torch.index_select` hidden states into $6$ dense sub-batches, run each specialized head in parallel, and sum normalized losses. This keeps GPU utilization above $50\%$ MFU.

### 4.2 Head-Specific Loss Functions
* **`Head_String` (Input-Masked Cross-Entropy):** Apply the exact prompt-token mask *before* $\text{LogSoftmax}$ during training:
  $$\mathcal{L}_{\text{str}} = -\sum_{t} \log \frac{\exp(z_{y_t})}{\sum_{v \in \text{unique}(\text{input\_ids})} \exp(z_v)}$$
  Training with the mask active prevents the adapter from wasting gradient norm suppressing $65,000$ impossible tokens.
* **`Head_Math`, `Head_Temporal`, `Head_Text`:** Standard Cross-Entropy over each head's active sub-vocabulary $V_k$.
* **`Head_Decision` (`d1` Soft-Target Distillation):** Combine KL-divergence against `d1-2B`'s probability distribution $p^{\text{teacher}}$ with Brier calibration loss:
  $$\mathcal{L}_{\text{dec}} = D_{\text{KL}}\left(p^{\text{teacher}} \,\|\, \hat{p}\right) + 0.25 \sum_{c} \left(\hat{p}_c - p^{\text{teacher}}_c\right)^2$$
* **`Head_Dist` (`Clairic` 99-Quantile Pinball + Log-Space Huber Loss):** For quantile levels $\tau_k \in \{0.01, \dots, 0.99\}$ aligned in normalized $[0, 1]$ space ($u_k$ vs $u_k^{\text{clairic}}$):
  $$\mathcal{L}_{\text{dist}} = \frac{1}{99}\sum_{k=1}^{99} \left( \rho_{\tau_k}\left(y_{\text{true}} - \hat{q}_k\right) + \lambda_{\text{kd}} \,\text{Huber}\left(u_k^{\text{clairic}}, \hat{u}_k\right) \right)$$
  where $\rho_\tau(e) = \max(\tau e, (\tau - 1)e)$ is the pinball loss (used when exact ground truth $y_{\text{true}}$ exists) and $\text{Huber}(u^{\text{clairic}}, \hat{u})$ directly matches `Clairic`'s full epistemic shape when only text evidence exists.
* **`Head_Gate` (`p_null`):** Binary Cross-Entropy / KL against teacher `p_null`.

### 4.3 Three-Phase Training Schedule ($2.0$ Total Epochs $\approx 2.8\text{B}$ Tokens)
* **Phase 1 — Frozen Backbone + Head Warmup ($0.3\text{B}$ tokens, LR $= 3 \times 10^{-4}$):** Freeze `LFM3-1.7B-Base` completely; train only the $54.2\text{M}$ head/adapter parameters so random head initializations stabilize without corrupting pretrained LFM representations.
* **Phase 2 — Joint Distillation ($2.1\text{B}$ tokens, Backbone LR $= 2 \times 10^{-5}$ Full FT or $1.5 \times 10^{-4}$ LoRA $r=64$, Head LR $= 1 \times 10^{-4}$):** Unfreeze backbone + all heads with dynamic loss-scale EMA normalization so `Head_Text` cross-entropy doesn't overpower `Head_Decision` and `Head_Dist`.
* **Phase 3 — Composite Context Annealing & Post-Hoc Calibration ($0.4\text{B}$ tokens + $15$-min L-BFGS pass):** Upweight multi-turn `object` and `list<T>` dependencies (including `compute` $\to$ downstream `estimate`/`boolean` chains), then freeze all weights and fit scalar temperature $\tau$ on `Head_Decision` and affine quantile scale factors on `Head_Dist` over a $10\text{k}$ held-out validation split to achieve $< 2\%$ Expected Calibration Error (ECE).

---

## 5. Compute Math: FLOPs & VRAM Breakdown

### 5.1 Workload A: Offline Teacher Generation ($500\text{k}$ Docs)
Assuming average prompt $= 1,500$ tokens and output $= 250$ tokens per teacher call:
1. **`Cloudflare/clairic` (27B FP8)** on $140\text{k}$ docs (`estimate`, `forecast`, complex `object`):
   * Prefill: $140\text{k} \times 1,500 = 210\text{M}$ tokens; Decode/Head slots: $\approx 25\text{M}$ tokens.
   * Requires $\ge 32\text{ GB}$ VRAM in INT4-AWQ or $\ge 40\text{ GB}$ VRAM in FP8 (`1x A100-80G` or `1x H100-80G` ideal; on `RTX 4090 24GB`, substitute `Clairic-Flash-9B` BF16/FP8 or tensor-parallel across `2x 4090`).
2. **`Cloudflare/clairic-flash` (9B FP8/BF16)** on $180\text{k}$ docs (`compute`, `temporal`, medium extraction):
   * Prefill: $270\text{M}$ tokens; Decode: $45\text{M}$ tokens ($\approx 11\text{ GB}$ VRAM in FP8, $\approx 19\text{ GB}$ in BF16).
3. **`LiquidAI/d1-2B` (1.92B BF16)** + **`LFM2-1.2B-Extract` (BF16)** on $350\text{k}$ docs:
   * Prefill: $525\text{M}$ tokens; Decode: $70\text{M}$ tokens ($\approx 4\text{ GB}$ VRAM each; extremely fast).

### 5.2 Workload B: Student Training (`LFM3-1.7B` + $54\text{M}$ Heads, $2.8\text{B}$ Tokens)
* **Full Fine-Tuning (Backbone + Heads, $1.75\text{B}$ active params):**
  $$\text{FLOPs}_{\text{Full}} \approx 6 \times N \times D = 6 \times (1.75 \times 10^9) \times (2.8 \times 10^9) \approx \mathbf{2.94 \times 10^{19}\text{ FLOPs}}$$
  * *VRAM Required (BF16 + AdamW 8-bit + Grad Checkpointing, seq len $4096$):* $\approx 22\text{ GB}$–$26\text{ GB}$ (tight on `1x 4090 24GB` at micro-batch $1$; comfortable on `RTX 5090 32GB`, `2x 4090`, `A100-80G`, or `H100-80G`).
* **High-Rank LoRA ($r=64$ on all linear/conv projections $\approx 95\text{M}$ params) + Full Custom Heads ($54\text{M}$ params):**
  * Saves backward weight-gradient matmuls on the $1.7\text{B}$ base ($\approx 4.2ND$ instead of $6ND$, plus Phase 1 forward-only backbone):
  $$\text{FLOPs}_{\text{LoRA+Heads}} \approx \mathbf{1.95 \times 10^{19}\text{ FLOPs}}$$
  * *VRAM Required (BF16 base + BF16 LoRA/Heads + Grad Checkpointing):* $\approx \mathbf{14\text{ GB}}$–$\mathbf{17\text{ GB}}$ — fits comfortably on a **single `RTX 4090 (24 GB)`** while preserving $\approx 98\%$ of Full FT accuracy on structured extraction tasks.

---

## 6. Wall-Clock Time & Cloud Cost Estimates Across GPUs

*(Assumes realistic achieved throughput with FlashAttention-2/3, sequence packing, `torch.compile`, and `vLLM`/`SGLang` FP8/BF16 batching; cloud rental pricing reflects standard late-2026 spot/on-demand rates on RunPod / Lambda / Vast / Nebius.)*

### Table A: Offline Teacher Dataset Generation ($500\text{k}$ Multi-Field Docs)

| Hardware Setup | Teacher Strategy | Est. Wall-Clock Time | Est. Cloud Rental Cost |
|---|---|---|---|
| **1x RTX 4090 (24 GB)** | `Clairic-Flash-9B` (FP8) + `Clairic-27B` (INT4 AWQ) + `d1-2B` + `LFM2-Extract` | **$46$ – $58$ hours** | $\$18$ – $\$26$ (`~$0.40/hr`) |
| **2x RTX 4090 (48 GB total)** | Tensor-Parallel `Clairic-27B` (INT4/FP8) + Data-Parallel smaller teachers | **$21$ – $27$ hours** | $\$17$ – $\$22$ (`~$0.80/hr`) |
| **1x RTX 5090 (32 GB)** | `Clairic-27B` (FP4/INT4) + `Clairic-Flash-9B` (FP8) + `d1-2B` + `LFM2-Extract` | **$26$ – $33$ hours** | $\$21$ – $\$28$ (`~$0.80/hr`) |
| **1x A100 SXM (80 GB)** | Full BF16 `Clairic-27B` + BF16 `Clairic-Flash` + `d1-2B` + `LFM2-Extract` | **$22$ – $28$ hours** | $\$30$ – $\$42$ (`~$1.40/hr`) |
| **1x H100 SXM (80 GB)** | Native **FP8** `Clairic-27B` ($>6,500$ prefill tok/s) + FP8/BF16 ensemble | **$7.5$ – $10$ hours** | $\$18$ – $\$25$ (`~$2.40/hr`) |
| **4x H100 SXM (320 GB)** | Sharded Data-Parallel FP8 across all $500\text{k}$ docs | **$2.0$ – $2.6$ hours** | $\$19$ – $\$25$ (`~$9.60/hr`) |
| **8x H100 SXM / 8x B200** | Enterprise burst generation | **$0.6$ – $1.2$ hours** | $\$18$ – $\$30$ |

> **Takeaway on Data Generation:** Renting **`1x H100 (80 GB)`** (or `4x H100` for $2.5$ hours) is actually *the same dollar cost or cheaper* ($\approx \$20$–$\$25$) than running `1x RTX 4090` for two days because Hopper's native FP8 Tensor Cores run `Clairic-27B` more than $5\times$ faster without INT4 quantization degradation on subtle `estimate` quantiles.

---

### Table B: Student Model Training (`LFM3-1.7B` + Custom Heads, $2.8\text{B}$ Tokens)

| Hardware Setup | Assumed MFU (BF16) | **LoRA ($r=64$) + Full Heads** ($1.95 \times 10^{19}$ FLOPs) | **Full Backbone + Heads FT** ($2.94 \times 10^{19}$ FLOPs) | Est. Training Cost (Full FT) |
|---|---|---|---|---|
| **1x RTX 4090 (24 GB)** | $\approx 38\%$ ($\approx 63$ TFLOP/s eff.) | **$86$ hours** ($\approx 3.6$ days) | **$130$ hours** *(micro-batch=1 + 8-bit Adam, tight VRAM)* | $\$52$ (`~$0.40/hr`) |
| **2x RTX 4090 (2x 24 GB)** | $\approx 36\%$ ($\approx 119$ TFLOP/s eff.) | **$45$ hours** ($\approx 1.9$ days) | **$69$ hours** ($\approx 2.9$ days, FSDP/ZeRO-2) | $\$55$ (`~$0.80/hr`) |
| **1x RTX 5090 (32 GB)** | $\approx 40\%$ ($\approx 84$ TFLOP/s eff.) | **$64$ hours** ($\approx 2.7$ days) | **$97$ hours** ($\approx 4.0$ days) | $\$78$ (`~$0.80/hr`) |
| **1x A100 SXM (80 GB)** | $\approx 48\%$ ($\approx 150$ TFLOP/s eff.) | **$36$ hours** ($\approx 1.5$ days) | **$54$ hours** ($\approx 2.3$ days) | $\$76$ (`~$1.40/hr`) |
| **4x A100 SXM (80 GB)** | $\approx 45\%$ ($\approx 560$ TFLOP/s eff.) | **$9.7$ hours** | **$14.6$ hours** | $\$82$ (`~$5.60/hr`) |
| **1x H100 SXM (80 GB)** | $\approx 46\%$ ($\approx 455$ TFLOP/s eff.) | **$11.9$ hours** | **$18.0$ hours** | $\$43$ (`~$2.40/hr`) |
| **4x H100 SXM (80 GB)** | $\approx 44\%$ ($\approx 1.74$ PFLOP/s eff.) | **$3.1$ hours** | **$4.7$ hours** | $\$45$ (`~$9.60/hr`) |
| **8x H100 SXM (80 GB)** | $\approx 42\%$ ($\approx 3.32$ PFLOP/s eff.) | **$1.6$ hours** | **$2.5$ hours** | $\$48$ (`~$19.20/hr`) |
| **8x B200 (192 GB)** | $\approx 42\%$ ($\approx 7.50$ PFLOP/s eff.) | **$0.7$ hours** ($43$ min) | **$1.1$ hours** ($65$ min) | $\$40$ – $\$55$ |

*(Note: Accounting for $3$–$4$ hyperparameter/ablation sweeps on a $10\%$ pilot subset plus final full run + evaluation, budget **$2.0\times$ the single-run cost** above — meaning total end-to-end GPU spend for data generation + ablations + final Full Fine-Tuning on `H100` nodes is roughly **$\$130$ – $\$180$ total**!)*

---

## 7. Week-by-Week Execution Roadmap (4-Week Solo/Small-Team Sprint)

### Week 1: Custom Head Wrapper & Inference Engine Prototype
1. Subclass `LFM3ForCausalLM` in PyTorch into `StructuredLFMModel` holding `LFM3-1.7B-Base` + the $6$ typed adapter heads + `Head_Gate`.
2. Build the static `head_to_base_ids` lookup tables for `Head_Math` ($22$ tokens) and `Head_Temporal` ($24$ tokens), plus the dynamic prompt-gather kernel for `Head_String`.
3. Write the deterministic post-execution runtime:
   * Sandboxed Python AST math evaluator for `compute` (supporting `+`, `-`, `*`, `/`, `%`, unit scaling, and `reference_date` day arithmetic).
   * Monotonic `Softplus` quantile decoder for `Head_Dist`.
   * Causal `<SLOT>` KV-cache serializer for `object` and `list<T>`.
4. **Milestone Check:** Verify forward/backward pass + multi-field `object` KV-cache feedback loop runs end-to-end on dummy weights with zero shape or tokenizer mismatches.

### Week 2: Corpus Curation & Offline Multi-Teacher Distillation
1. Assemble $500\text{k}$ source texts + randomized realistic JSON/TypeScript schemas covering all $15$ output types, nested `object` trees, and `list<T>` sibling tasks (deduplication, top-$k$ ranking, conditional filtering).
2. Spin up `vLLM` / `SGLang` workers on `1x`–`4x H100` to harvest:
   * $99$-quantile float arrays + `p_null` from `Clairic-27B` (FP8) / `Clairic-Flash-9B`.
   * Soft probability vectors from `LiquidAI/d1-2B`.
   * Grounded spans & symbolic math derivations (`compute`) verified programmatically.
3. Pack tokenized sequences + per-slot index masks + soft target tensors into memory-mapped `.safetensors` / `MDS` shards.

### Week 3: Pilot Ablations & Full 3-Phase Training
1. Run a fast **$50\text{k}$-doc ($10\%$) pilot** (~$1.8$ hours on `1x H100` or ~$13$ hours on `1x 4090` LoRA) to verify:
   * Loss balancing weights across the $6$ heads.
   * Zero quantile crossing on `estimate` / `forecast`.
   * $100\%$ input-substring compliance on `string` and $100\%$ valid AST rate on `compute`.
2. Launch the full $500\text{k}$-doc **Phase 1 $\to$ Phase 2 $\to$ Phase 3** run (Full FT on `4x H100` in ~$5$ hours, or LoRA $r=64$ + Full Heads on local `4090` over a weekend).

### Week 4: Calibration, Benchmarking & Fast Inference Export
1. Fit post-hoc temperature $\tau$ (`Head_Decision`) and affine quantile recalibration (`Head_Dist`) on a $10\text{k}$ held-out calibration set.
2. Benchmark head-to-head against standalone `Clairic-Flash-9B`, `d1-2B`, and `LFM2-1.2B-Extract`:
   * **Decision Metric:** Brier Score & Expected Calibration Error (ECE $< 0.02$).
   * **Probabilistic Metric:** Pinball Loss & $80\%$ Interval (`p10`–`p90`) empirical coverage (target: $78\%$–$82\%$ actual hit rate).
   * **Strict Extraction & Compute Metric:** Exact Match, `string` $0\%$ hallucination rate, `compute` numerical accuracy.
3. Export specialized heads alongside an FP8 / INT4 quantized LFM3 backbone with a custom C++/Triton or Python slot-router so single-query latency hits **$< 25\text{ ms}$** on GPU and **$< 120\text{ ms}$** on edge CPU/NPU.

---

## 8. Top 4 Technical Risks & Mitigations

| Risk | Why It Happens | Concrete Mitigation |
|---|---|---|
| **1. `compute` Expression Drift on Multi-Step Unit/Date Math** | Model writes `3 * 15` cleanly for simple totals, but struggles when converting `"2.5 dozen at $4 each"` or `"net 30 from 2026-11-10"`. | Allow $4$ built-in deterministic macro-tokens in `Head_Math`'s $22$–$26$ token vocab (e.g., `DAYS(`, `MIN(`, `MAX(`, `ROUND(`) mapped to base LFM text tokens when fed back into Layer $0$. |
| **2. Multi-Task Gradient Dominance** | Generative `Head_Text` produces $30$ tokens per field while `Head_Decision` produces $1$ logit vector, causing generative gradients to drown out decision calibration. | Normalize every head's loss *per field slot* (not per token), and normalize gradient norms via an exponential moving average of each head's loss scale before summing. |
| **3. Exposure Bias in `object` & `list<T>` Chains** | During teacher forcing, Field 2 always sees perfect Field 1 values; at inference, a slightly off `estimate` or `compute` in Field 1 could confuse Field 2. | In Phase 3 ($0.4\text{B}$ tokens), inject $15\%$ noisy/student-sampled Field 1 summaries into the causal KV cache so downstream fields learn robustness. |
| **4. Subword Boundary Edge Case in `Head_String`** | Input contains token `" $1,200"` (with leading space), and the user wants `"1,200"` without `"$"`. | Construct `Head_String`'s dynamic active mask as `unique(input_token_ids) U char_subtokens_of(input_text)`. Every character/sub-piece literally present inside input words becomes selectable without allowing any external words. |