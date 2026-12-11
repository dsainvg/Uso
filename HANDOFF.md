# Generative extraction handoff

Read [PLAN.md](PLAN.md) and [PILOT.md](PILOT.md) first. The active experiment generates scalar answer tokens with a 16-position head after one prefill. Use raw answer accuracy as the primary metric and report legal candidate reranking independently.

## What exists

| Component | Where to look |
| --- | --- |
| Original autoregressive engine | `model/src/uso/engine.py` and `model/src/uso/routing.py`. The original CLI entry points are `uso train` and `uso predict`. |
| Original generative checkpoint | `kgpsh-96-76`, `~/.work/uso/heads-uuFmvgSp/checkpoints/phase-3/`. The three-phase LFM3-1.7B run was a small synthetic check. Evaluation on the current held-out data remains pending. |
| Active parallel training entry point | [Trainer](scripts/train_parallel_prefill_pilot.py) and [background launcher](scripts/run_parallel_prefill_full.sh). |
| 16-position pilot checkpoint and results | `kgpsh-20-172`, `~/.work/uso-answerability-field-loss/extract-backfill-dec06/parallel-prefill-dec11/`. |
| Previous compact baseline checkpoint | `kgpsh-96-76`, `~/.work/uso-answerability-field-loss/extract-backfill-dec06/student-full-dec07/checkpoints/final.safetensors`. It scored complete span and option candidates. |
| Prepared split and manifest | Both data remotes have `~/.work/uso-answerability-field-loss/prepared/` and release shards under `extract-backfill-dec06/release/`. |
| Compact source archive | Workspace-local `.archive/compact-prototype-2026-12-11.zip`. The ignored archive holds 57 verified originals, including 52 retired paths and five reference snapshots. It includes `LOCAL_DECISIONS.md`. Earlier Git commits remain available. |

The archive SHA-256 is `fa9131c486b0700d584083982b446b27445e016e06ac9a56fd81728502b845a7`. To inspect the archive from PowerShell, extract it into a separate folder so the existing tree stays intact.

```powershell
Expand-Archive -LiteralPath .\.archive\compact-prototype-2026-12-11.zip -DestinationPath .\.archive\compact-prototype-restored
```

All 13 remaining model unit tests passed after the cleanup. The original autoregressive engine remains in the active source tree.

## Full run

The full run launched on December 11 at 5:34 PM IST on the RTX 5060 Ti on `kgpsh-20-172`, with PID `1561494`. The run directory is `~/.work/uso-answerability-field-loss/extract-backfill-dec06/parallel-prefill-full-dec11/`. The first optimizer step completed with a loss of 1.61668.

At the 5:43 PM IST check, step 700 had trained 22,400 fields, and the latest saved resume checkpoint was at step 600. The run had visited 22,943 rows, including 445 held-out rows, 42 inputs over the context limit, and 56 answers over the output limit. The measured average was 49.2 training fields per second. The projected finish was about 11:06 PM IST on December 11. Check later log entries for a better estimate as the document mix changes.

The trainer initializes the rank-8 LoRA and parallel head from the saved 16-position pilot and supervises directly on the corpus answer labels. It uses one pass through 997,460 rows in 14 release shards and 4,026 recovered rows. The split manifest excludes 19,785 held-out IDs, leaving 981,701 training candidates before the 1,024-token input limit and 16-token answer limit. The effective batch is 32 with microbatches of four. The trainer saves a resumable checkpoint every 200 optimizer steps.

The trainer writes `config.json`, `train.log`, periodic `latest.pt`, `final.safetensors`, and `results.json`. A saved `latest.pt` contains the weights, optimizer, traversal cursor and RNG state. After checking that the job has stopped, run `run_parallel_prefill_full.sh` from the same run directory to resume. Check `results.json` for actual coverage, raw exact match, and the separate candidate-projection diagnostic. The full evaluator uses simplified numeric and date candidates, so projected scores should be compared with the small pilot only after accounting for that difference.

From PowerShell, read the remote log with Debian.

```powershell
wsl.exe -d Debian -- ssh -nT -o BatchMode=yes kgpsh-20-172 'tail -n 15 ~/.work/uso-answerability-field-loss/extract-backfill-dec06/parallel-prefill-full-dec11/train.log'
```

To restart a stopped job in the background, run this command in the remote shell.

```bash
cd ~/.work/uso-answerability-field-loss/extract-backfill-dec06/parallel-prefill-full-dec11
nohup bash run_parallel_prefill_full.sh >> train.log 2>&1 </dev/null &
```

## Next session

1. Read [AGENTS.md](AGENTS.md) and the plans above.
2. Inspect the background run using Debian WSL SSH. Keep data, evaluation, and training under `~/.work` on the remotes.
3. Use the saved split manifest to verify the training and held-out denominators and any skipped rows. Compare raw generation and constrained output with the small pilot.
4. Benchmark the parallel decoder against the original autoregressive checkpoint on identical requests before making a speed claim about token-by-token generation.
5. Add dependent-field evaluation with correct and swapped prior answers before trusting object or list generation.
