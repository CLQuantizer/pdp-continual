# W14: synapses that remember what they learned. Does local metaplasticity stop forgetting between visits? (codex: implement + smoke + stage; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `results/w12/RESULTS.md`, `results/w13/RESULTS.md`, `results/w13b/RESULTS.md`, `w12_room_keyed.py` (forgetting log), `w11b_norm.py` (deep_4_norm), and how its layers
are optimised (Adam on each layer's own loss; the trace rule).

## Why
Forgetting between visits is real and stable: 0.266 (W12), 0.274 (W13), 0.302 (W13b) bits/symbol. A room-keyed readout (W12), staleness-weighted replay (W13) and four times the replay (W13b:
−0.07 on forgetting, but +0.058 on living) did not stop it. The kill rule of W13b says the fix belongs in how the shared features learn. In brains, synapses that carried a lot of learning
become harder to change (metaplasticity; cascade synapses, Benna & Fusi 2016; synaptic intelligence, Zenke, Poole & Ganguli 2017). That is local: each parameter needs only its own
history.

## Arms (W12's `deep_norm` life exactly: W6 + nights, prog_age_s, pressure_retina sleep, L = 4,096, W13's replay at its original dose of one glance, the 256-symbol forgetting probes)
- `meta_base`: deep_norm unchanged.
- `meta_si`: every parameter θ_i of every layer and of the mixer keeps an importance Ω_i, updated after each optimiser step by Ω_i ← Ω_i + |g_i · Δθ_i| (g the gradient that step,
  Δθ the applied update; the path integral of synaptic intelligence, without a quadratic penalty). Each step's update for θ_i is **scaled by 1 / (1 + Ω_i / Ω̄)**, where Ω̄ is the mean Ω over
  that parameter tensor (so the scale is unit-free and the average parameter stays plastic). Ω starts at 0 (so the arm starts identical to base). No other change: same optimiser,
  same rates, same replay, same losses.
Fresh seeds **180–187**, both arms on every seed.

## Smoke
1. With the scale forced to 1, meta_si equals meta_base exactly (first 512 decisions of seed 180).
2. Over 512 decisions, print the distribution of the scale per layer (min, median, max): it must be ≤ 1 and not collapse to 0 for most parameters (median ≥ 0.3).
3. The scale is computed only from each parameter's own history (no cross-parameter terms other than the per-tensor mean).
4. Exact resume; parts ≤ 60 min by measured speed with a 1.5× margin; **if the total exceeds 250 parts, use seeds 180–185 with bars 1–2 at ≥ 5 of 6 (decided now)**; keep results.json small.

## Kernels and outputs
As W13 (`ezzzzzx/w14-...`, code dataset `ezzzzzx/pdp-code-w14`, results in `results/w14/`), with the scoring table at the top: per seed, si − base on mean forgetting, T_open, old-room late
excess over floor, prequential bits per symbol, newborn-room exams; counts; night-sleep shares; scale medians per layer at the end of life.

## Pre-registered bars (orchestrator; do not change)
0. Precondition: meta_base mean old-room forgetting ≥ 0.10 bits/symbol.
1. si − base on mean forgetting ≤ −0.05 on ≥ 6 of 8.
2. si − base on T_open ≤ −0.05 on ≥ 6 of 8.
3. si − base on prequential bits per symbol ≤ +0.02 (mean).
Report only: newborn-room exams (metaplasticity may slow learning of new rooms; record it).

## Rules
About 2 hours. Files you may create: `w14_metaplastic.py` (import from earlier files; do not edit them), `kaggle/w14/**`, `results/w14/**`. No network. Never print secrets. Do not commit.
Report the part count and the exact launch command.
