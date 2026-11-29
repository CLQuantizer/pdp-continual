# W11b: the deep cortex with a normalized mixture (codex: implement + smoke + stage; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `handoffs/2026-11-25_codex_w11_deep_cortex.md` (with its amendment), `results/w11/RESULTS.md`, `results/w11/diagnosis.md`, `w11_deep_cortex.py`, `kaggle/w11/`.

## Why
W11: deep_4 predicted its own stream better (−0.266 bits/symbol, 6 of 6) but scored worse on T_open (+0.140). Your diagnosis: the GeoMixer's learned weights sum to well below 1,
so the mixture is under-confident; at decision 1,024 the mixture scored 1.954 on exams against 1.667 for layer 1 alone, and normalizing the weights gave 1.446 (better than
bank_1's 1.484). The weight sum is a learned temperature, tuned to the glance stream, and wrong on exams.

## Change: one new cortex, `deep_4_norm`
As `deep_4` (Own, Wait with init [1, 0, 0, 0], See), except that the mixture is **normalized**: p ∝ exp(Σ_k w_k z_k / Σ_k w_k), with w_k clamped at ≥ 0 after each mixer
step (if all are 0, use [1, 0, 0, 0]). The mixer still learns its weights on the same loss; only the scale is removed. Everything else, world and sleep included, exactly as W11.
Seeds 132–137 (the W11 seeds; bank_1's scored W11 lives are reused, not rerun). Kernel parts from measured walls this time (W11 parts ran about 11× faster than estimated):
aim for ≤ 60 minutes per part by measured speed, with the exact checkpoint resume W11 has.

## Smoke
1. With all weights equal to [1, 0, 0, 0], deep_4_norm equals deep_4 exactly (first 256 decisions of seed 132).
2. The normalized mixture's probabilities sum to 1 and the weights stay ≥ 0 over 512 decisions.
3. Split-resume exactness as W11. Measured wall for one part.

## Kernels and outputs
Private CPU kernels `ezzzzzx/w11b-deep-4-norm-s<seed>-p<k>` (code dataset `ezzzzzx/pdp-code-w11b`), resumable dispatcher (≤ 5 at once, account ≤ 5; token from `.env` by the
dispatcher itself; the float-roundoff tolerance from the W11 fix included), summarizer writing `results/w11b/RESULTS.md` + `results.json`. **At the top:** per seed,
deep_4_norm − bank_1 on T_open and on prequential bits, deep_4_norm − deep_4 on T_open, counts against the bars; night-sleep shares; mixer weights over the life.

## Pre-registered bars (orchestrator; do not change), seeds 132–137
1. **A deeper cortex lives better:** deep_4_norm − bank_1 on T_open ≤ −0.05 on ≥ 5 of 6.
2. **And still sees better:** deep_4_norm − bank_1 on prequential bits per symbol ≤ −0.10 on ≥ 5 of 6.
3. **Sleep still works:** deep_4_norm night_sleep_share ≥ 0.55 (mean).

## Rules
About 90 minutes. Files you may create: `w11b_norm.py` (import from `w11_deep_cortex.py`; do not edit it), `kaggle/w11b/**`, `results/w11b/**`. Do not touch other code, `docs/`,
`.env`. No network. Never print secrets. Do not commit. Report the exact launch command.
