# W14b: consolidate the features, keep the readouts plastic (codex: implement + smoke + stage; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `handoffs/2026-12-08_codex_w14_metaplastic.md`, `results/w14/RESULTS.md`, `results/w14/SMOKE.md`, `w14_metaplastic.py`.

## Why
W14: metaplasticity on every parameter halved forgetting (6 of 6; base 0.257 bits/symbol) and improved T_open (5 of 6, mean −0.097) and newborn exams, but cost the life 0.136 bits/symbol of
prediction (bar ≤ +0.02). Stability won and plasticity lost. Hypothesis: forgetting lives in the **shared features** (W12: a keyed readout alone did not stop it), while fast adaptation
to the room in front of the agent lives in the **readouts and the mixer**. Consolidate only the first, and the life may keep both.

## Arms (W14 exactly otherwise; fresh seeds 186–191; both arms on every seed)
- `meta_base`: W14's base.
- `si_features`: W14's synaptic-intelligence scaling applied **only** to the recurrent bank parameters and input maps of every layer (everything that produces a layer's features);
  readouts (P1, P2, V, W and the like) and the mixer use the unscaled update. State the exact parameter split in SMOKE.md.

## Smoke
1. With the scale forced to 1, si_features equals meta_base exactly (512 decisions, seed 186).
2. Readout and mixer parameters see scale exactly 1 at every step; feature parameters see scale ≤ 1 with median ≥ 0.3 (print per layer).
3. Exact resume; parts ≤ 60 min with a 1.5× margin; **at most 250 parts** (if over, stop and report); keep results.json small.

## Kernels and outputs
As W14 (`ezzzzzx/w14b-...`, code dataset `ezzzzzx/pdp-code-w14b`, `results/w14b/`), scoring table at the top: per seed, si_features − base on mean forgetting, T_open, old-room late excess,
prequential bits per symbol, newborn exams; counts against the bars.

## Pre-registered bars (orchestrator; do not change), seeds 186–191
0. Precondition: base mean old-room forgetting ≥ 0.10.
1. si_features − base on mean forgetting ≤ −0.05 on ≥ 5 of 6.
2. si_features − base on T_open ≤ −0.05 on ≥ 5 of 6.
3. si_features − base on prequential bits per symbol ≤ +0.02 (mean).

## Rules
About 90 minutes. Files you may create: `w14b_si_features.py` (import from `w14_metaplastic.py`; do not edit it), `kaggle/w14b/**`, `results/w14b/**`. No network. Never print secrets. Do not commit.
Report the part count and the exact launch command.
