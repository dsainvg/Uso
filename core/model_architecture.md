# USO Structured LFM architecture

The USO student uses one causal LFM backbone and a schema-driven router. At each field, the router reads the latest backbone state, checks whether a value is present, and selects the head for that field's declared type. The router feeds results back into the same causal context so later fields and list items can condition on earlier results.

## Inference

```mermaid
flowchart TD
    Input["Document + typed schema + optional reference date"] --> Router["Schema router<br/>Append prompt and slot markers"]
    Router --> Base["LFM3 causal backbone<br/>Hidden state + inference cache"]
    Base --> Gate["Gate head<br/>p_null and confidence"]
    Gate -->|Absent| Missing["Emit null or empty list"]
    Gate -->|Present| Route{"Declared schema type"}
    Route -->|object or list| Children["Visit fields or list items in order"]
    Route -->|string or text| Lexical["Lexical adapters<br/>Shared backbone vocabulary projection"]
    Route -->|number, float, compute| Math["Math head<br/>Character logits + grammar mask"]
    Route -->|date, time, datetime, duration| Temporal["Temporal head<br/>Character logits + grammar mask"]
    Route -->|boolean or enum| Decision["Decision head<br/>Scores declared options"]
    Route -->|estimate, estimate_temporal, forecast| Dist["Distribution head<br/>256 bins to 99 quantiles per step"]
    Children --> Router
    Lexical --> Bridge["Token bridge<br/>Encode results for subsequent backbone steps"]
    Math --> Bridge
    Temporal --> Bridge
    Decision --> Bridge
    Dist --> Bridge
    Missing --> Bridge
    Bridge -->|Continue current slot or visit next slot| Router
    Bridge -->|Traversal complete| Output["Typed result + per-slot metadata"]
```

Read the loop as **schema → slot → hidden state → gate or typed head → feedback**. The router opens each slot with `<SLOT_START>`, recurses through objects and lists, and closes the slot with `<END_SLOT>`. List continuation has its own gate check at each item. The decision and distribution heads predict scores directly from hidden states. The router still encodes their results into the context for downstream slots.

| Head | Implementation |
| --- | --- |
| String | A residual SwiGLU adapter and gathered rows of the backbone vocabulary projection. Candidates advance consecutive positions in document-token and character-token streams. The stop token requires a decoded document substring. |
| Text | A separate residual SwiGLU adapter with the full backbone vocabulary projection. |
| Math and temporal | Separate MLPs with character vocabularies and per-step grammar masks. A valid `compute` expression can feed its evaluated value back to the backbone. |
| Decision | The projected hidden state scores pooled embeddings of declared options. Temperature-scaled logits become a probability vector. |
| Distribution | The head maps 256 bin probabilities to 99 ordered quantiles by interpolating the inverse CDF. The router applies declared bounds and scales, then steps through the declared horizon for forecasts. |
| Gate | Two logits give null probability and confidence. Inference uses a 0.5 null threshold. |

## Training uses the same slot protocol

```mermaid
flowchart LR
    Teachers["Offline teachers and corpus adapters"] --> Rows["Document + schema + targets<br/>Optional soft annotations"]
    Rows --> Trace["Router in teacher-forced mode<br/>Gold feedback + routed target events"]
    Trace --> Forward["Student backbone forward pass"]
    Forward --> Heads["Typed heads at event positions"]
    Heads --> Loss["Head-specific loss against routed targets"]
    Loss --> Student["Student parameter updates"]
```

The training driver records the tokens, position, head family, and target for each routed event. Inference uses a cached driver that chooses predictions from the same events. Silver extraction with `LFM2-1.2B-Extract` is an offline source of training examples. The student architecture shown above uses the LFM3 backbone configured in the repository.

## Variant and source

The checked-in loader defaults to **`LiquidAI/LFM3-1.7B-Base`**, revision `7bca5038823c0d0f14efe06439109354a10e014c`, with configurable head width defaulting to **256**. It reads the backbone hidden size from the input embedding matrix. The research plan describes larger proposed heads and parameter budgets. The diagrams describe the implementation in the linked router and head definitions.

- [Backbone and heads](../model/src/uso/network.py)
- [Shared schema router](../model/src/uso/routing.py)
- [Teacher-forced and cached inference drivers](../model/src/uso/engine.py)
- [Output type specification](output_specs.md)
- [Research architecture and distillation plan](unified_lfm_multi_head_distillation_compute_plan.md)
