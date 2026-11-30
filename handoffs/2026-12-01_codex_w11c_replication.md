# W11c: replicate W11b on 12 fresh seeds (codex: stage only; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `handoffs/2026-11-30_codex_w11b_norm_mixer.md`, `results/w11b/RESULTS.md`, `w11b_norm.py`, `kaggle/w11b/`, `kaggle/w11/`.

## Why (pre-registered by the orchestrator, 1 Dec, before any new run)
W11b: the normalized deep cortex beat the one-layer cortex on T_open on 6 of 6 seeds in sign (mean −0.094), but only 4 of 6 reached −0.05 (bar 5). It saw its stream better on 6 of 6
(−0.354). Replicate with the **same code and constants** on fresh seeds **144–155** (12 seeds), running **both** `bank_1` (W11's) and `deep_4_norm` (W11b's) on each seed.

## Do
Stage private CPU kernels as W11/W11b do (`ezzzzzx/w11c-<cortex-with-hyphens>-s<seed>-p<k>`, code dataset `ezzzzzx/pdp-code-w11c`, parts by measured walls ≤ 60 min, exact resume,
the float-roundoff tolerance from the W11 fix). Copy or parametrize the W11/W11b dispatchers so only seeds and ids change; a summarizer writes `results/w11c/RESULTS.md` +
`results.json` with the scoring table at the top (per seed deep_4_norm − bank_1 on T_open and prequential bits, counts against the bars; night-sleep shares).
Smoke: one part of each cortex on seed 144 runs locally to its first checkpoint and its resume is exact; layout and isolated-import checks as before.

## Pre-registered bars (orchestrator; do not change), seeds 144–155
1. deep_4_norm − bank_1 on T_open ≤ −0.05 on ≥ 8 of 12.
2. deep_4_norm − bank_1 on prequential bits per symbol ≤ −0.10 on ≥ 8 of 12.
3. deep_4_norm night_sleep_share ≥ 0.55 (mean).

## Rules
About 60 minutes. Files you may create: `kaggle/w11c/**`, `results/w11c/**` (and a thin `w11c_rep.py` only if parametrizing needs it; do not edit `w11_deep_cortex.py` or `w11b_norm.py`).
No network. Never print secrets. Do not commit. Report the exact launch command.
