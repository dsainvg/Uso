# Black-Box Output Types Specification

## 1. Text & Numeric Extraction Types

| Output Type | Behavior / Distinction |
|---|---|
| **`string`** | **Strict input-grounded text.** Copies one contiguous substring of the document. Each next token must extend a surviving source span, and the decoded result must occur verbatim in the document. |
| **`text`** | **General / normalized text.** Allows paraphrasing, formatting, or synthesis beyond literal input tokens. |
| **`number`** | **Discrete / integer value** read directly from the input. |
| **`float`** | **Decimal / continuous value** read from the input with declared decimal precision and optional unit normalization. |
| **`compute`** | **Derived arithmetic value.** Explicitly invokes calculation over input figures (totals, differences, unit conversions, date math) rather than literal reading. |

---

The math head uses digits and an optional leading sign for `number`. The `float` grammar also permits a decimal point. The `compute` grammar adds arithmetic operators, parentheses, commas and the functions `MIN`, `MAX`, and `ROUND`. With an input `reference_date`, the outermost function may be `DAYS`, `HOURS`, `MINUTES`, or `SECONDS` with one signed integer offset. For example, `MINUTES(30)` applied to `2024-02-29T23:45:00+05:30` returns `2024-03-01T00:15:00+05:30`. A date-only reference starts at midnight for sub-day operations.

## 2. Temporal Types

* **`date`**, **`time`**, **`datetime`**: Normalized ISO calendar dates and timestamps, supporting an optional `reference_date` to resolve relative expressions (e.g., "net 30", "next Tuesday").
* A temporal schema can request deterministic relative decoding with `reference_unit`. The model emits a signed integer offset, which the router applies to the supplied ISO `reference_date` and formats as the declared type. Dates support days, times support hours/minutes/seconds, and datetimes support all four. For clocks the output wraps at midnight. Clock supervision uses the difference on the reference calendar day.
* **`duration`**: A length of time expressed in a declared unit (seconds, hours, days, etc.).

---

## 3. Decision Types (Classification)

* **`boolean`**: Binary decision problem (`true` / `false`) returning calibrated probabilities for both outcomes.
* **`enum`**: Multi-class decision strictly bounded to a declared option set, returning the selected choice plus the full calibrated probability distribution across all options.

---

## 4. Probabilistic & Predictive Types

* **`estimate`**: A 256-bin probability distribution over a declared `[min, max]` numeric bound (linear or log scale), returning a median, an 80% confidence interval (`p10`–`p90`), and optional full quantiles when the input provides evidence but not an exact figure.
* **`estimate_temporal`**: A 256-bin probability distribution over a temporal bound (`[min, max]`), returning a median, confidence intervals (e.g., `p10`–`p90`), and optional quantiles in a declared temporal return type:
  * `date` (e.g., estimated delivery date range), rounded to the nearest calendar day
  * `datetime` (e.g., estimated incident or arrival timestamp)
  * `time` (e.g., estimated time-of-day window)
* **`forecast`**: A sequence of `estimate` distributions across a declared horizon ($N$ steps ahead).

---

## 5. Composite Types

* **`list<T>`**: An ordered collection of **any** inner type (`string`, `text`, `number`, `float`, `compute`, `date`, `time`, `datetime`, `duration`, `boolean`, `enum`, `estimate`, `estimate_temporal`, `forecast`, or `object`). It inherently maintains **cross-element list context**, allowing sibling items to attend to and reference each other (enabling filtering, deduplicating, ranking, or grouping natively). Returns `[]` if no matches exist.
* **`object`**: A grouped bundle of multiple named extractions/decisions where fields **inherently share the previous context of that object**, so downstream fields within the same object automatically condition on earlier fields.

## Decoder token inventory

| Field | Eligible next tokens |
| --- | --- |
| `number` | Digits `0-9` and a leading `+` or `-`. |
| `float` | Integer alphabet plus one decimal point followed by digits. |
| `compute` | Digits, `.`, `+`, `-`, `*`, `/`, `%`, `(`, `)`, `,`, and function openers `MIN(`, `MAX(`, `ROUND(`. Reference functions add `DAYS(`, `HOURS(`, `MINUTES(`, `SECONDS(`. |
| `date` | Digits and `-` in calendar positions. |
| `time` | Digits, `:`, fractional-second `.`, and zone markers `Z`, `+`, `-`. |
| `datetime` | Date and time alphabets joined by `T`. |
| `duration` | Digits, `P`, `T`, `D`, `H`, `M`, `S`, and fractional-second `.`. |
| `string` | Document-span continuations and EOS for a literal substring. |
| `text` | Ordinary tokenizer IDs and EOS. |
| `boolean`, `enum` | One score per declared option. Boolean options are ordered `[true, false]`. |
| `estimate`, `estimate_temporal`, `forecast` | 256 bin scores per distribution. Percentiles are read from the cumulative probabilities. |
| `object`, `list<T>` | The router schedules child slots. The gate scores presence and list continuation. |

Numeric and temporal grammars enable the end token only for a complete, parseable value. A field with `reference_unit` uses the integer offset alphabet.


## Compact extract-and-decide variant

The compact prototype accepts a scalar, an ordered object of scalars, or a list of such objects. List evidence comes from caller-supplied row spans or one nonblank line per item. Independent documents share a batch. Within each document the next field sees earlier answers for the current row and the previous completed row. Supported types are `string`, `number`, `float`, `date`, `boolean`, and `enum`. Extraction scores candidate spans from the document, and decisions score the declared labels with optional document evidence. A learned null candidate handles missing fields. Strings span up to eight consecutive words or punctuation marks. Dates use literal ISO calendar dates. The input limit is 512 tokenizer tokens including the question and options. See the [compact workflow](../README.md#compact-extract-and-decide-prototype).
