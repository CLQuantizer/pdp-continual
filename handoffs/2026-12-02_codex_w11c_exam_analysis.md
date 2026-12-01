# W11c analysis: where does the deep cortex's exam advantage go? (codex; analysis of existing outputs only; no new lives; report ≤ 10 lines plus a table)

Read `/root/pdp/CLAUDE.md`, `results/w11c/RESULTS.md`, `results/w11b/RESULTS.md`, `results/w11/diagnosis.md`, and the fetched per-life outputs under `results/w11c/` and `results/w11b/`.

Facts: across 18 seeds (W11b 132–137, W11c 144–155), the normalized deep cortex beats the one-layer cortex on prequential bits per symbol on 18 of 18 (about −0.35 to −0.45), but on
T_open (clean exams of every live room at checkpoints) only by −0.037 on the mean in W11c (6 of 12 at ≤ −0.05; 9 of 12 better in sign).

Using only what the outputs already contain (per-checkpoint exam scores, per-room exam bits if logged, visit and birth logs, mixer weights), answer:
1. Does the deep cortex's exam gap depend on the checkpoint (early vs late in life)?
2. If per-room exam bits are logged: does it depend on how long ago the room was last visited, or on whether the room was born recently? If they are not logged, say so and
   say exactly which field would need logging.
3. Is the per-seed exam gap correlated with anything in the life (sleep share, night share, number of births, mixer weights on upper layers)?
Write the table to `results/w11c/analysis.md` and the answer in ≤ 10 lines in your final message. Files you may create: `w11c_analysis.py`, `results/w11c/analysis.md`,
`results/w11c/analysis.json`. No new lives, no network, no edits to other code or `docs/`. Never print secrets. Do not commit.
