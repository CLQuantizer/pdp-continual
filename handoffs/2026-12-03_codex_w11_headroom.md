# W11 headroom: is there anything left to know late in life? (codex; analysis of existing outputs plus a cheap floor computation; no new lives; report ≤ 8 lines plus a table)

Read `/root/pdp/CLAUDE.md`, `results/w11c/analysis.md`, `results/w11c/RESULTS.md`, `w6_world.py` (room kinds and their rules), `w10_open_sleep.py` (T_open exams).

Fact: across W11b/W11c the deep cortex's exam advantage is −0.223 on newborn rooms and −0.004 on older ones, and fades from −0.116 early in life to +0.004 late.
Question: is that because both cortices have reached what can be known about old rooms (no headroom), or because the deep cortex stops improving?

Do:
1. For every room kind in W6, compute the exam's **floor**: the expected bits per symbol of an oracle that knows the room's true generating rule exactly (the rule's entropy rate,
   on exactly the exam's symbols and length; for noise rooms, log2 of the alphabet). Use the world's own definitions; no learning.
2. From the existing per-room, per-checkpoint exam bits (18 seeds × 2 cortices: W11b 132–137, W11c 144–155, plus W11's bank_1 where it is the reference), compute for old rooms
   (alive ≥ 512 decisions) at the last three checkpoints: each cortex's excess over the floor (bits above floor), mean and per seed.
3. Report: the excess over floor for old rooms late in life, for each cortex; and the same for newborn rooms. If both cortices are within 0.05 bits of the floor on old rooms
   late in life, say "no headroom".
Write `results/w11/headroom.md` and `headroom.json`. Files you may create: `w11_headroom.py`, those two outputs. No new lives, no network, no edits to other code or `docs/`. Never
print secrets. Do not commit.
