# W15: a slow cortex that keeps the world and fast room-keyed adapters for the room in front of it (codex: implement + smoke + stage; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `results/w12/RESULTS.md`, `results/w14/RESULTS.md`, `results/w14b/RESULTS.md`, `w12_room_keyed.py` (room-keyed low-rank readout adapters), `w14_metaplastic.py` (SI step scaling).

## Why
- W14, metaplasticity on every parameter: forgetting down (6 of 6), T_open better (5 of 6), but the life is harder to predict (+0.136 bits/symbol).
- W14b, metaplasticity on features only: life fine (+0.011), but T_open better on 0 of 6.
- W12, room-keyed adapters without metaplasticity: little effect on forgetting.
So protecting the shared weights is what keeps the world; protection costs plasticity for the current room. Complementary learning systems answer this with two systems: a slow one that
consolidates, and a fast one that learns the present without overwriting the past. Room-keyed adapters are a fast system that cannot interfere across rooms by construction (each learns
only in its own room). W15 combines them.

## Arms (W14's world and life exactly; fresh seeds 192–197; both arms on every seed)
- `meta_base`: W14's base (no SI, no adapters).
- `slow_fast`: W14's SI scaling on **every shared parameter** (as W14's meta_si), plus W12's room-keyed rank-8 readout adapters on every layer, **unscaled** (no SI on the adapters), learning
  only in their own room and in replay of their room's glances, reset when their room dies, starting at zero (so the arm starts identical to W14's meta_si).

## Smoke
1. With adapters frozen at zero, slow_fast equals W14's meta_si exactly (512 decisions, seed 192); with SI scale forced to 1 and adapters frozen at zero, it equals meta_base exactly.
2. Adapters see scale 1 at every step; shared parameters see W14's scale (median ≥ 0.3 per layer); an adapter changes only in its own room or in replay of its room.
3. Exact resume; parts ≤ 60 min with a 1.5× margin; **at most 250 parts** (stop and report if over); keep results.json small.

## Kernels and outputs
As W14 (`ezzzzzx/w15-...`, code dataset `ezzzzzx/pdp-code-w15`, `results/w15/`), scoring table at the top: per seed, slow_fast − base on mean forgetting, T_open, old-room late excess,
prequential bits per symbol, newborn exams; counts against the bars.

## Pre-registered bars (orchestrator; do not change), seeds 192–197
0. Precondition: base mean old-room forgetting ≥ 0.10.
1. slow_fast − base on mean forgetting ≤ −0.05 on ≥ 5 of 6.
2. slow_fast − base on T_open ≤ −0.05 on ≥ 5 of 6.
3. slow_fast − base on prequential bits per symbol ≤ +0.02 (mean).

## Rules
About 90 minutes. Files you may create: `w15_slow_fast.py` (import from `w12_room_keyed.py`, `w14_metaplastic.py`; do not edit them), `kaggle/w15/**`, `results/w15/**`. No network. Never print
secrets. Do not commit. Report the part count and the exact launch command.
