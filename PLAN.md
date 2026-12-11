# Grounded generative extraction plan

Build a model that reads a document and a schema and emits the requested answer tokens. The current experiment predicts up to 16 output positions per scalar field after one prefill. It tests whether a shared prompt representation can recover grounded values and whether the resulting decoder is accurate and fast enough for structured extraction.

## Active scope

| Type | Output contract |
| --- | --- |
| `string` | Copy a contiguous substring of the source verbatim. |
| `number` | Emit a parseable signed integer grounded in the source. |
| `float` | Emit a parseable signed decimal grounded in the source, with normalization defined by the field. |
| `date` | Emit a valid ISO calendar date. The active data uses dates available in the input. |
| `boolean` | Emit `true` or `false` according to the evidence. |
| `enum` | Emit one of the declared labels. |

Each type supports `null` for insufficient evidence. An explicit negative boolean is `false`. A boolean question can also be unanswerable. Objects and lists are a subsequent milestone. Each completed value must be available to later fields or items, and the test must show that changing this prior result changes the dependent output appropriately.

The broader [output specification](core/output_specs.md) also covers `text`, `compute`, `time`, `datetime`, `duration`, bounded 256-bin `estimate`, `estimate_temporal`, and `forecast`. Those types are outside the six-type pilot. Reference-based temporal arithmetic belongs to the corresponding temporal or compute schema.

## Parallel decoder

1. Prefill the prompt once with the document, field schema, options where relevant, and available prior results. Use the final prefill hidden state as the sole backbone representation for the answer head.
2. Combine that state with the learned embedding at each of the 16 output positions. Predict all token distributions in one head pass. No answer token is fed back to generate another token in the same field.
3. Train against gold answer tokens on supervised positions, and train the length prediction separately. The pilot uses length zero to represent `null`. Track length errors, outputs longer than the cap, and false abstentions.
4. Measure raw token generation first. Check literal source grounding, valid type syntax, parseable complete values, and enum membership. Report complete-candidate reranking as a separate decoding mode, including its latency cost. A future constrained decoder should enforce source or type legality on the emitted tokens without confusing that result with whole-candidate reranking.
5. Train on the verified release split. Exclude the held-out IDs from the training stream and log the counts of context overflow, answers longer than the cap, and other skipped rows.

## Evaluation

Use the same held-out data for comparable results. Report exact match and legality by type, separating answerable rows from null rows. Include real distractors and counterfactual pairs with reordered entities, competing values, and removed evidence. The manual sets are diagnostic and should be reported with their denominators.

Compare raw parallel generation and constrained parallel decoding to the original autoregressive engine on the same GPU, prompt set, and batch sizes. Keep the archived span scorer's results as a historical baseline. Measure synchronized GPU forward latency as well as end-to-end latency and fields per second. Record what each timer includes.

After scalar accuracy stabilizes, test dependent object fields with predicted, correct, and deliberately swapped prior answers. Check whole-object accuracy and per-field accuracy. For lists, separately test item order and previous-item context. The present parallel checkpoint has no measured multi-field capability.

See [PILOT.md](PILOT.md) for the experiment that justified the full run and [HANDOFF.md](HANDOFF.md) for its operational status.
