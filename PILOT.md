# 16-position parallel extraction pilot

## Design

The December 11, 2026 pilot reused the final rank-8 LoRA student built on `LiquidAI/LFM2-350M`. For each field it used the final prompt hidden state, 16 learned position embeddings, and a separate length prediction from 0 to 16. Length zero represented `null`. The run updated the LoRA and new output head in 240 steps on 3,840 balanced training fields using gold targets. It finished training in about 103 seconds on the RTX 5060 Ti.

Raw generation takes the predicted number of position-wise token selections. The constrained experiment scores legal complete candidates using logits from the same parallel pass. The original sequential generator and the compact span scorer are distinct baselines. The timed comparison below used the compact scorer, which also makes one backbone pass per scalar field.

## Accuracy

| Evaluation | Existing compact span scorer | Raw parallel generation | Parallel plus legal candidates |
| --- | ---: | ---: | ---: |
| Held-out test | 279/363 (76.9%) | 189/363 (52.1%) | 294/363 (81.0%) |
| Validation | 281/372 | 211/372 | 310/372 |
| New manual cases | 9/22 | 6/22 | 10/22 |

On the held-out test, raw outputs were legal in 222/363 cases. Raw generation answered 0/32 non-null date and 0/26 non-null float cases correctly. Candidate selection raised those to 32/32 and 16/26. It also raised non-null integer accuracy to 31/32, versus 20/32 for the compact baseline. All scored held-out answers fit within the 16-position limit. Validation excluded two prompts that exceeded the 1,024-token context limit.

## RTX 5060 Ti speed

| Measure | Compact span scorer | Parallel plus legal candidates |
| --- | ---: | ---: |
| Batch 1 median model forward | 8.55 ms | 8.78 ms |
| Batch 1 median end to end | 9.66 ms | 15.55 ms |
| Batch 16 median model forward | 282.81 ms | 276.78 ms |
| Batch 16 end-to-end throughput | 53.39 fields/s | 34.08 fields/s |

The end-to-end parallel path includes candidate tokenization, full-vocabulary scoring, and sequence ranking. The GPU forward measurement covers the model call. Neither measurement compares the parallel decoder against the original sequential generator. The pilot therefore establishes the quality and cost of these two prototype inference paths on the same GPU.

Training completed before the first evaluator encountered an empty candidate list. The evaluator was corrected and rerun from the saved checkpoint. This pilot covered scalar fields using two splits from the prepared corpus and a small manual set. Evaluation on ordered objects, lists, long outputs, and independently sampled production data remains open.

## Artifacts

The checkpoint, logs, and `results.json` are on `kgpsh-20-172` under `~/.work/uso-answerability-field-loss/extract-backfill-dec06/parallel-prefill-dec11/`. The results above are from that run. The original autoregressive checkpoint and the next training run are recorded in [HANDOFF.md](HANDOFF.md).
