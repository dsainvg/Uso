#!/usr/bin/env bash
set -euo pipefail

root="${1:-$HOME/.work/uso-answerability-field-loss}"
base="$root/extract-backfill-dec06"
run="$base/parallel-prefill-full-dec11"
initial="$base/parallel-prefill-dec11/final.safetensors"
mkdir -p "$run"

export HF_HOME="$root/cache/hf"
export HF_HUB_OFFLINE=1
export TMPDIR="$root/tmp"
export PYTHONDONTWRITEBYTECODE=1

exec "$root/.venv/bin/python" -u "$run/train_parallel_prefill_pilot.py" \
    "$root" "$initial" "$run" --batch 32 --microbatch 4 --log-every 100 --save-every 200
