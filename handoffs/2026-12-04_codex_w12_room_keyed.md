# W12: is the cortex forgetting rooms between visits, and does a room-keyed readout stop it? (codex: implement + smoke + stage; the orchestrator launches)

Read `/root/pdp/CLAUDE.md`, `results/w11/headroom.md`, `results/w11c/analysis.md`, `w11b_norm.py`, `w11_deep_cortex.py`, `w10_open_sleep.py`, `w6_world.py`, `m7_w3.py` (`BankCortex`, its channel embedding).

## Why
Late in life, on rooms alive for ≥ 512 decisions, both cortices sit 0.64 (one layer) and 0.68 (deep) bits/symbol above the exam floor (the rule's entropy). There is a lot left to
know, and depth does not get it. The likely cause is interference: 18 rooms share one set of weights, and learning room B overwrites what was learned in room A. The agent knows
which room it is in (its own action took it there), so keying part of the cortex on the room is legal efference, as the channel embedding already is.

## Measure (both arms): forgetting between visits
For every room visit, log the room's exam bits (the same clean exam T_open uses, run on that room only, without learning) **at the end of the visit** and **just before the next visit
to it**. Forgetting = before-next minus end-of-last, in bits/symbol. Also log the number of other-room decisions in between. (Extra exams cost compute; run them only for rooms alive
≥ 512 decisions, and at most once per visit.)

## Arms (W11b's world and life exactly: W6 + nights, prog_age_s, pressure_retina sleep, L = 4,096)
- `deep_norm`: W11b's `deep_4_norm`, unchanged.
- `deep_norm_keyed`: the same, plus a **room-keyed low-rank readout adapter** on every layer: for room slot c (the room's index, 0–17; the corridor gets its own slot), layer k's logits
  gain A_{k,c} B_{k,c} h_k, with rank 8, B initialised N(0, 0.02²), A at zero (so it starts as deep_norm). The adapter of slot c learns from the layer's own loss **only while in room c**
  (and in replay of glances from room c). When a room dies and a new one is born in its slot, that slot's adapter is reset to zero. Everything else is shared and learns as before.
Fresh seeds **156–167**, both arms on every seed.

## Smoke
1. With the adapters frozen at zero, deep_norm_keyed equals deep_norm exactly (first 512 decisions of seed 156).
2. An adapter's parameters change only during decisions in its room or replay of its room's glances (checksum over 512 decisions).
3. A slot reset on birth zeroes that adapter exactly.
4. The forgetting log is finite and the extra exams do not change the life (the life with logging equals the life without it, bit for bit).
5. Wall per part; parts ≤ 60 min by measured speed; exact resume.

## Kernels and outputs
Private CPU kernels `ezzzzzx/w12-<arm-with-hyphens>-s<seed>-p<k>` (code dataset `ezzzzzx/pdp-code-w12`), resumable dispatcher (≤ 5 at once; token from `.env` by itself; the float-roundoff
tolerance from W11), summarizer to `results/w12/RESULTS.md` + `results.json` (keep results.json small: per-checkpoint and per-visit summaries only, no per-glance arrays). **At the top:** per seed,
keyed − deep_norm on T_open, on old-room late excess over floor (use `w11_headroom.py`'s floors), and on mean forgetting; counts against the bars; night-sleep shares; prequential bits.

## Pre-registered bars (orchestrator; do not change), seeds 156–167
0. **Precondition (forgetting exists):** in deep_norm, mean forgetting on old rooms ≥ 0.10 bits/symbol. If not, the bars are void and interference is not the bottleneck.
1. **Keying stops forgetting:** keyed − deep_norm on mean old-room forgetting ≤ −0.05 on ≥ 8 of 12.
2. **And the machine knows the world better:** keyed − deep_norm on T_open ≤ −0.05 on ≥ 8 of 12.
Report only: prequential bits, night sleep, newborn-room exams.

## Rules
About 2 hours. Files you may create: `w12_room_keyed.py` (import from the files above; do not edit them), `kaggle/w12/**`, `results/w12/**`. No network. Never print secrets. Do not commit.
Report the exact launch command.

## Amendment (orchestrator, 4 Dec, before any scored run): cut the cost
The staged plan is 948 parts (35–44 per life), over a week of Kaggle time, mostly from the 2,048-symbol exam at every visit. Changes:
- The **forgetting exams use the first 256 symbols** of the room's exam (not 2,048), still on old rooms only, at most once per visit and once before the next visit. T_open checkpoints stay exactly as W11b.
- **Seeds 156–163** (8 seeds), both arms on each.
- Part bounds from measured walls with a **1.5× margin** (not 2×), still ≤ 60 minutes per part.
- Bars rescaled now, before any scored life: precondition unchanged (forgetting ≥ 0.10 bits/symbol on old rooms in deep_norm); (1) keyed forgets ≥ 0.05 less on ≥ 6 of 8; (2) keyed − deep_norm
  on T_open ≤ −0.05 on ≥ 6 of 8.
Codex: re-stage with these changes (smoke checks 1–4 as before on short runs only; do not redo the 2.65-hour smoke), keep results.json small, and report the new part count and the exact launch command.
