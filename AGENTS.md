# Repository Guidelines

## Start Here

Read [HANDOFF.md](HANDOFF.md) for run status, [PLAN.md](PLAN.md) for the active research direction, and [PILOT.md](PILOT.md) for measured results. The current objective is grounded generative extraction with up to 16 positions predicted in one step. Raw token generation is the primary accuracy measure. Report performance after legal candidate selection separately.

## Project Structure

This workspace contains research specifications and a static field guide. In `core/`, `output_specs.md` defines the behavior of each output type. `unified_lfm_multi_head_distillation_compute_plan.md` describes the proposed model architecture, training strategy, and compute budget. When changing an output type, review its definition and the corresponding head in the plan together.

The Python library lives in `model/src/uso/`. The original autoregressive model uses `engine.py` and `routing.py`. Keep its teacher forcing and inference on the same slot protocol. Keep the parallel decoder experiment separate so its raw outputs, constraints, and measurements remain traceable. Update `datasets.list` when adding a corpus adapter.

The retired compact span-and-option scorer is retained in a local archive documented in [HANDOFF.md](HANDOFF.md). Identify the decoder and checkpoint in every report. Distinguish a full token decoder, a parallel token decoder, and a scorer that selects a whole candidate.

`booksnstuff/index.html` is the field guide. Keep source material such as model cards in `booksnstuff/sources/`. Put Clairic analysis, worked examples, and architecture diagrams in `booksnstuff/clairic/`. Cite the checkpoint or source revision when reporting model dimensions or results, and identify the model variant each figure describes.

## Local Development and Validation

The field guide opens directly in a browser. From the workspace root in PowerShell, run `Invoke-Item .\booksnstuff\index.html` to preview it. For static Python checks, use `python -m compileall -q model` and `ruff check model`. CPU contract tests live in `model/tests/`.

Run dataset processing, model evaluation, and training on the remote hosts under `~/.work`. Connect through Debian WSL and launch jobs in the background. Use `kgpsh-20-172` for the RTX 5060 Ti and `kgpsh-96-76` for the RTX 3060. Check for active GPU workloads before launching a job, and leave other users' jobs alone. Keep run logs, configuration, and checkpoints on the remote. For user-facing times, use Asia/Kolkata.

- After editing the field guide, follow the affected navigation links and inspect changed tables or diagrams at desktop and narrow browser widths.
- After renaming an asset, search for its old filename with `rg -F "old-name.svg" booksnstuff`. Open the referring Markdown preview or HTML page to verify the replacement renders.
- For changes to a worked example, recalculate the result using the stated inputs and units.

## Style and Naming

Use the existing filename patterns. Core plans use lowercase words separated by underscores. Clairic notes use hyphens, as in `clairic-numeric-example.md`. Follow the field guide's two-space indentation in nested CSS. In Markdown, wrap literal schema types such as `list<T>` in backticks and preserve their spelling across examples.

## Commits and Pull Requests

Use a short, imperative subject such as `Clarify forecast horizon units`. In the description, identify the changed specification or research claim, link its supporting evidence or related issue when available, and summarize the checks performed. Include a screenshot when a field guide layout change needs visual review.
