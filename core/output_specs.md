# Black-Box Output Types Specification

## 1. Text & Numeric Extraction Types

| Output Type | Behavior / Distinction |
|---|---|
| **`string`** | **Strict input-grounded text.** Composed strictly from tokens present in the input (in any order)—cannot invent out-of-context words. |
| **`text`** | **General / normalized text.** Allows paraphrasing, formatting, or synthesis beyond literal input tokens. |
| **`number`** | **Discrete / integer value** read directly from the input. |
| **`float`** | **Decimal / continuous value** read from the input with declared decimal precision and optional unit normalization. |
| **`compute`** | **Derived arithmetic value.** Explicitly invokes calculation over input figures (totals, differences, unit conversions, date math) rather than literal reading. |

---

## 2. Temporal Types

* **`date`**, **`time`**, **`datetime`**: Normalized ISO calendar dates and timestamps, supporting an optional `reference_date` to resolve relative expressions (e.g., "net 30", "next Tuesday").
* **`duration`**: A length of time expressed in a declared unit (seconds, hours, days, etc.).

---

## 3. Decision Types (Classification)

* **`boolean`**: Binary decision problem (`true` / `false`) returning calibrated probabilities for both outcomes.
* **`enum`**: Multi-class decision strictly bounded to a declared option set, returning the selected choice plus the full calibrated probability distribution across all options.

---

## 4. Probabilistic & Predictive Types

* **`estimate`**: A probability distribution over a declared `[min, max]` numeric bound (linear or log scale), returning a median, an 80% confidence interval (`p10`–`p90`), and optional full quantiles when the input provides evidence but not an exact figure.
* **`estimate_temporal`**: A probability distribution over a temporal bound (`[min, max]`), returning a median, confidence intervals (e.g., `p10`–`p90`), and optional quantiles in a declared temporal return type:
  * `date` (e.g., estimated delivery date range)
  * `datetime` (e.g., estimated incident or arrival timestamp)
  * `time` (e.g., estimated time-of-day window)
* **`forecast`**: A sequence of `estimate` distributions across a declared horizon ($N$ steps ahead).

---

## 5. Composite Types

* **`list<T>`**: An ordered collection of **any** inner type (`string`, `text`, `number`, `float`, `compute`, `date`, `time`, `datetime`, `duration`, `boolean`, `enum`, `estimate`, `estimate_temporal`, `forecast`, or `object`). It inherently maintains **cross-element list context**, allowing sibling items to attend to and reference each other (enabling filtering, deduplicating, ranking, or grouping natively). Returns `[]` if no matches exist.
* **`object`**: A grouped bundle of multiple named extractions/decisions where fields **inherently share the previous context of that object**, so downstream fields within the same object automatically condition on earlier fields.