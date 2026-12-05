# W13: sleep replays what is being forgotten. Does staleness-weighted replay stop forgetting between visits? (codex: implement + smoke + stage; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `results/w12/RESULTS.md`, `w12_room_keyed.py` (the forgetting log), `w11b_norm.py`, `w10_open_sleep.py`, and the replay/store code the life uses in sleep (follow the
imports from `w10_open_sleep.py`: how a sleep decision chooses which stored glances to replay).

## Why
W12: the deep cortex loses **0.266 bits/symbol** of what it knew about an old room between one visit and the next (precondition met). A room-keyed readout removed only a little of it
(bars failed): the interference is in the shared features, not only the readout. Brains answer interference with replay in sleep (complementary learning systems). Our sleep replays
stored glances, chosen by what mattered (the current rule); it does not ask which rooms are being forgotten. W13 asks it to.

## Arms (W12's `deep_norm` life exactly: W6 + nights, prog_age_s, pressure_retina sleep, L = 4,096, the forgetting log with 256-symbol probes)
- `replay_base`: W12's deep_norm, unchanged.
- `replay_stale`: identical except the choice of glances to replay in a sleep decision. Each stored glance from room slot c gets weight w_c ∝ (1 + s_c) where s_c = decisions since
  the agent last left room c (0 for the current room and the corridor), normalised over the store; draw the replay batch (same size, same number of replay steps) from that
  distribution with the life's own rng stream for replay. Glances from dead rooms keep their weight until the store drops them, as now. Nothing else changes: same store, same
  replay budget, same learning rule.
Fresh seeds **164–171**, both arms on every seed.

## Smoke
1. With s_c forced to 0 for all rooms, replay_stale equals replay_base exactly (first 512 decisions of seed 164).
2. Print, for seed 164's first three sleeps, the share of replayed glances per room against each room's staleness: stale rooms must get more.
3. The replay budget (glances replayed per sleep decision) is identical in both arms.
4. Exact resume; parts ≤ 60 min by measured speed with a 1.5× margin; keep results.json small (no per-glance arrays); delete nothing.

## Kernels and outputs
Private CPU kernels `ezzzzzx/w13-<arm-with-hyphens>-s<seed>-p<k>` (code dataset `ezzzzzx/pdp-code-w13`), resumable dispatcher (≤ 5 at once; token from `.env` by itself; the W11 float
tolerance), summarizer to `results/w13/RESULTS.md` + small `results.json`. **At the top:** per seed, stale − base on mean old-room forgetting, on T_open, on old-room late excess over
floor, and prequential bits; counts against the bars; night-sleep shares.

## Pre-registered bars (orchestrator; do not change), seeds 164–171
0. **Precondition:** replay_base mean old-room forgetting ≥ 0.10 bits/symbol.
1. **Replaying what is being forgotten reduces forgetting:** stale − base on mean forgetting ≤ −0.05 on ≥ 6 of 8.
2. **And the machine knows the world better:** stale − base on T_open ≤ −0.05 on ≥ 6 of 8.
3. **At no cost to living:** stale − base on prequential bits per symbol ≤ +0.02 (mean).

## Rules
About 2 hours. Files you may create: `w13_stale_replay.py` (import from earlier files; do not edit them), `kaggle/w13/**`, `results/w13/**`. No network. Never print secrets. Do not commit.
Report the part count and the exact launch command.
