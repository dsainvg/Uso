# Unified Structured Outputs

USO is a Python prototype for the structured LFM in [the compute plan](core/unified_lfm_multi_head_distillation_compute_plan.md). The library wraps a pinned LiquidAI backbone with grounded string, text, arithmetic, temporal, decision, distribution and null/confidence heads. The output contract is in [the specification](core/output_specs.md). A fresh backbone has randomly initialized task heads. Prediction examples below assume a trained USO checkpoint.

## Package and hardware

Install a CUDA-enabled PyTorch build appropriate for the host, then install the package from the repository root with `python -m pip install -e ".[student,cuda,data]"`. The package source lives in `model/src/uso/`. An ordinary wheel can be built with `python -m pip wheel --no-deps .`.

The default prototype uses a 768-token context, one document per forward pass, 256-wide heads, rank-8 LoRA and four gradient accumulation steps. `--four-bit` selects bitsandbytes NF4 backbone weights. Actual VRAM use and throughput on an RTX 3060 or 5060 Ti need measurement. The full profile uses 4,096-token packing, 1,024-wide heads and rank-64 LoRA. Its token budgets follow the three phases in the plan.

## Prototype workflow

These commands are for a later run on the selected machine. The first model-loading command retrieves the pinned backbone and its Python implementation from Hugging Face. Data preparation for the synthetic example runs locally.

```sh
uso prepare synthetic data/train.jsonl --count 128 --split train
uso prepare synthetic data/cal.jsonl --count 32 --split validation
uso prepare synthetic data/test.jsonl --count 32 --split test
uso train data/train.jsonl runs/pilot --four-bit
uso calibrate data/cal.jsonl runs/calibrated --checkpoint runs/pilot/phase-3 --four-bit
uso predict data/test.jsonl runs/student.jsonl --checkpoint runs/calibrated --four-bit
uso evaluate data/test.jsonl runs/student.jsonl
```

Training writes a checkpoint after each phase. Give each run a fresh output directory. Use `--config FILE` with a JSON object to override `context`, `width`, `rank`, `accumulate`, `pack`, `mode` or the three integer token `budgets`. Smaller contexts reject overlength examples. Use `--device cpu` and floating-point weights for CPU use. Artifact bundles contain trained heads plus the LoRA adapter or the fine-tuned backbone.

On a Linux host with multiple CUDA devices, `torchrun --standalone --nproc-per-node=4 -m uso.cli train data/shards runs/full --profile full` selects replicated data-parallel training. Each rank must fit one model replica and receive at least one document. The curriculum counts tokens across all ranks and rank zero writes the checkpoints.

## Data and offline teachers

[datasets.list](datasets.list) maps each corpus slice to its upstream source and intended split. Supply upstream files locally and record their revision with `--release`. FinQA expects the official partition JSON, CLINC150 expects `data_full.json`, TLC expects a monthly yellow taxi Parquet file and M4 expects a competition **training** series CSV. For TLC, choose disjoint chronological months for each partition. M4 preprocessing assigns whole series to partitions and draws targets from later windows. Reserve the official future CSVs for competition evaluation.

```sh
uso prepare clinc data/intents.jsonl --input data/raw/data_full.json --release UPSTREAM_COMMIT --count 2000
uso teach d1 data/intents.jsonl data/d1-intents.jsonl
uso pack data/d1-intents.jsonl data/shards --context 768
uso train data/shards runs/intent-pilot --four-bit
```

Use `uso teach extract|flash|clairic|d1` in **separate environments**. For d1 install the `d1` extra. For Clairic install its pinned release's `requirements.txt` in a dedicated Linux GPU environment and install USO there. The worker loads one teacher per invocation. Chain workers on JSONL to accumulate per-field provenance. Verified arithmetic programs supply symbolic expressions. Clairic supplies numeric answers for cross-checking. Extraction labels must agree with the source label before recording teacher agreement.

Use `uso mix recipe.json data/mixed.jsonl` to shuffle and combine source partitions. Recipe entries have the form `{"finance":{"files":["finqa.jsonl","invoices.jsonl"],"count":1000}}`. File paths are relative to the recipe. Omitting a slice count selects its planned quota. Each selected row must have a unique source and document ID. Keep original report, series and trip groups in a single split before deriving variants.

The `tabfact` adapter reads an upstream checkout and uses its table-ID partitions. The `trips` adapter groups four TLC trips into a nested example. CLINC tasks sample eight candidate intents, including the correct label for in-scope queries. Keep the upstream attribution and terms with any derived dataset.

## Library interface

```python
from uso.engine import predict
from uso.training import load

model, config = load("runs/calibrated", device="cuda", four_bit=True)
request = {
    "document": "Three cartons at 12 dollars each.",
    "schema": {"type": "compute", "instructions": "Calculate the total price."},
}
answer = predict(model, request, limit=config["context"])
```

A request contains a document, one schema and an optional ISO `reference_date`. Compose types with `{"type":"object","fields":{...}}` and `{"type":"list","items":{...}}`. Enums declare ordered `options`, distributions require `min` and `max`, and forecasts also require `horizon`. A temporal estimate declares `return_type`. Duration targets use ISO day/time notation and specify a return `unit`. Timezone-free datetime bounds use UTC.

Training JSONL adds `source`, `source_id`, `split` and a schema-shaped `target`. Supply an expression for `compute`, an ISO string for a temporal field, and either an observation or `{"quantiles":[...],"observed":...}` for a distribution. The observed value is optional when 99 ordered quantiles are available. Use JSON null for missing evidence. Soft labels live under `annotations`, keyed by compact JSON paths such as `["team"]`. Prediction returns the decoded value and per-path gate metadata.

## Benchmark and export

Use `uso baseline d1 data/held-out-intents.jsonl runs/d1.jsonl` for independent teacher predictions, then evaluate against the same held-out rows as the student. Each baseline invocation takes scalar schemas supported by that teacher. Evaluation reports metric denominators, decoding failures, decision calibration, normalized pinball loss, interval coverage and latency when present.

```sh
uso export runs/merged --checkpoint runs/calibrated
uso export runs/int4 --checkpoint runs/merged --four-bit
```

Export merges LoRA into a floating-point backbone first. The optional second pass writes a Transformers bitsandbytes INT4 bundle alongside the specialized heads. Use the same Python router to load it. The repository license covers original USO software and documentation. Model weights and external corpora retain upstream terms.


## Compact extract-and-decide prototype

The compact model scores candidate values in one pass through a frozen `LiquidAI/LFM2-350M` backbone (revision `f37d3f5c8c5484bc01dad379a595cf4c68c4e70e`). Each scalar step accepts up to 512 prompt tokens. An object visits its scalar fields in schema order. A list of objects visits evidence rows in document order. String candidates are literal spans of up to eight words or punctuation marks. Integer, decimal and ISO date candidates come from the document. Boolean and enum candidates are the declared labels. Each field also has a learned null score. The checkpoint stores the small trainable heads and the pinned backbone reference.

```sh
python -m uso.compact prepare train.jsonl --split train --count 3072
python -m uso.compact prepare test.jsonl --split test --count 240
python -m uso.compact train train.jsonl compact-checkpoint --epochs 4
python -m uso.compact predict test.jsonl compact-checkpoint predictions.jsonl
uso evaluate test.jsonl predictions.jsonl
```

Training accepts schema-shaped scalar targets in the existing JSONL request format. For classification, the probability vector is conditional on a value being present and `p_null` is reported separately.

For a validation-monitored run, pass a separate validation partition. The trainer logs mean negative log-likelihood, exact-match accuracy and per-type validation accuracy to `checkpoint/history.jsonl`. It retains the weights from the epoch with the lowest validation loss. Patience counts consecutive epochs without a validation loss improvement of 0.001. Caching frozen token features in host RAM avoids repeated backbone passes.

```sh
python -m uso.compact prepare validation.jsonl --split validation --count 1200
python -m uso.compact train train.jsonl checkpoint --validation validation.jsonl --cache-features --epochs 250 --patience 6 --max-hours 4
```

Compact training and prediction accept `--batch-size` (default 16). During prediction the model scores one ready field per active document per forward pass. Each field sees its current row, the resolved fields of that row, and the previous completed row. Source candidates come from the current evidence only. Training uses the same prompts with gold answers for earlier fields. Validation during training measures teacher-forced field accuracy. Whole-document evaluation uses predicted feedback.

For list extraction, supply ordered, nonoverlapping `row_spans` as half-open character offsets when the source includes headers, footers or multiline items. Without offsets, each nonblank line is treated as one item. Repeated items keep their positions. For example:

```json
{"document":"Pens 2\nPens 9","schema":{"type":"list","items":{"type":"object","fields":{"product":{"type":"string","instructions":"Return the product name."},"quantity":{"type":"number","instructions":"Return the quantity."}}}}}
```


### Multi-domain head training

`python -m uso.compact_mixture RAW CORPUS` prepares mixed training, validation and test JSONL files. The raw directory contains CLINC150 `clinc.json`, SQuAD v1.1 `squad-train.json` and `squad-dev.json`, plus BoolQ `boolq-train.jsonl` and `boolq-validation.jsonl`. The generator adds eight operational domains, including ordered records with repeated scalar steps. The manifest counts supervised fields. SQuAD examples must have a short passage and a representable annotated answer.

```sh
python -m uso.compact_distill CORPUS teacher.jsonl INITIAL_CHECKPOINT NEW_CHECKPOINT --batch-size 256 --hours 5
```

Each line of `teacher.jsonl` is a JSON pair containing a CLINC150 training source ID and teacher probabilities in the adapter's declared option order. The trainer uses 85% gold-label loss and 15% teacher cross-entropy for annotated examples. Multiple source mentions of one option contribute to that option's probability. Other examples use their verified or generated labels. The trainer cycles through the six types, samples across sources, and accumulates gradients if a physical batch exceeds available VRAM. It records validation loss and accuracy by type and source in `history.jsonl`, retains the lowest-validation-loss heads and evaluates that checkpoint on the test split after the timed run.
