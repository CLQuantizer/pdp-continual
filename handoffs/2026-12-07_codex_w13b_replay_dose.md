# W13b: more replay of what is being forgotten. Is forgetting a matter of dose? (codex: implement + smoke + stage; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `handoffs/2026-12-06_codex_w13_stale_replay.md`, `results/w13/RESULTS.md`, `results/w13/SMOKE.md`, `w13_stale_replay.py`.

## Why
W13: staleness-weighted replay did not reduce forgetting (2 of 8 at ≤ −0.05; forgetting stays at 0.274 bits/symbol). Its smoke shows the replay budget is **one glance per sleep
decision**, while every waking decision learns a fresh glance and sleep is about a quarter of the life. Shifting which room gets that one glance cannot undo a 0.27-bit loss. Test the dose.

## Arms (W13's life exactly otherwise; fresh seeds 172–179; both arms on every seed)
- `replay_base`: W13's base, unchanged (1 glance per sleep decision, current selection).
- `replay_stale4`: W13's staleness-weighted selection, **4 glances per sleep decision** (drawn with replacement from the stale-weighted distribution, learned one after another with the
  same learning rule and rates). Nothing else changes.
Report the measured cost per life of each arm.

## Smoke
1. With dose 1, replay_stale4's code equals W13's replay_stale exactly (first 512 decisions of seed 172).
2. Glances replayed per sleep decision: 1 and 4, as specified.
3. Exact resume; parts ≤ 60 min by measured speed with a 1.5× margin. **If the total exceeds 300 parts, stop and report the count before staging.**
4. Keep results.json small; delete nothing.

## Kernels and outputs
As W13 (`ezzzzzx/w13b-...`, code dataset `ezzzzzx/pdp-code-w13b`, results in `results/w13b/`), with the scoring table at the top: per seed, stale4 − base on mean forgetting, T_open,
old-room late excess, prequential bits per symbol; counts; night-sleep shares; cost per life.

## Pre-registered bars (orchestrator; do not change), seeds 172–179
0. Precondition: replay_base mean old-room forgetting ≥ 0.10 bits/symbol.
1. stale4 − base on mean forgetting ≤ −0.05 on ≥ 6 of 8.
2. stale4 − base on T_open ≤ −0.05 on ≥ 6 of 8.
3. stale4 − base on prequential bits per symbol ≤ +0.02 (mean).
Kill rule: if bar 1 fails, replay of stored glances at four times the dose does not protect old rooms in this cortex, and the fix has to be in how the shared features learn, not in sleep.

## Rules
About 90 minutes. Files you may create: `w13b_dose.py` (import from `w13_stale_replay.py`; do not edit it), `kaggle/w13b/**`, `results/w13b/**`. No network. Never print secrets. Do not commit.
Report the part count and the exact launch command.

## Amendment (orchestrator, 7 Dec, after the part-count stop): profile first
stale4 costs 55 parts per life against 15 for base: 3.7× for three extra replay glances per sleep decision, in a life where sleep is about a quarter of decisions. That ratio suggests
per-replay overhead (rescoring the store, rebuilding state, Python loops), as in W12's keyed arm. Profile 128 decisions of each arm on seed 172, report the cause in ≤ 5 lines, and remove
avoidable overhead **without changing what is computed** (show the first 256 decisions reproduce bits, choices and replays exactly). Then run the remaining smoke checks, and stage if the total
is ≤ 300 parts. If after the fix the total is still above 300, use **seeds 172–177 (6 seeds)** with bars rescaled to ≥ 5 of 6 for bars 1 and 2 (decided now, before any scored run), and
stage if that is ≤ 300; otherwise stop and report.
