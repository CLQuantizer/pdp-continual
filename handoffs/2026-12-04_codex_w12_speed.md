# W12: why is the keyed arm 3.4× slower? (codex; diagnose + fix; no network; report the cause in ≤ 5 lines)

Read `/root/pdp/CLAUDE.md`, `handoffs/2026-12-04_codex_w12_room_keyed.md` (with its amendment), `w12_room_keyed.py`, `kaggle/w12/`, `results/w12/SMOKE.md`.

The re-staged plan needs 16 parts per `deep_norm` life and 55 per `deep_norm_keyed` life. A rank-8 readout adapter per room slot on each of 4 layers should add a few percent of compute,
not 240%. Profile 128 decisions of each arm on seed 156 (cProfile or timers around learn, rescoring, replay, exams, adapter code), report where the extra time goes, and fix it
**without changing what the arm computes** (only the active room's adapter needs to run on a glance; frozen or inactive slots need no forward or backward pass; replay of room c
glances uses slot c only; avoid per-step Python loops over all 19 slots; avoid rebuilding optimisers). Then show: (1) the fixed keyed arm reproduces the unfixed one's bits and
choices exactly over the first 256 decisions of seed 156; (2) measured cost per decision, keyed ÷ baseline, target ≤ 1.3; (3) re-stage the parts and report the new part counts and
the launch command. Files you may edit: `w12_room_keyed.py`, `kaggle/w12/**`, `results/w12/**` (keep results small). Do not edit other code or `docs/`. No network. Never print secrets.
Do not commit.
