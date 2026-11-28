# W11 diagnosis: why does the deep cortex predict the stream better but score worse on the exams? (codex; VPS CPU; report in ≤ 10 lines plus a table)

Read `/root/pdp/CLAUDE.md`, `handoffs/2026-11-25_codex_w11_deep_cortex.md` (with its amendment), `results/w11/RESULTS.md`, `w11_deep_cortex.py`, `w10_open_sleep.py` (how T_open checkpoints are
taken), and the fetched outputs in `results/w11/`.

## The puzzle (6 seeds, 132–137)
deep_4 − bank_1 on the life's prequential bits per symbol: −0.266 (all 6 seeds better). On T_open (the clean exam score at checkpoints, the pre-registered primary): +0.140 (5 of 6
worse). The deep cortex is better at what it sees and worse at the exams.

## Do (one process, `torch.set_num_threads(2)`, seed 132, deep_4 and bank_1, the same life as the scored run)
Re-run the life locally (it must reproduce the scored T_open and preq to 1e-9; if a full life is too slow, run the first 2,048 decisions and compare against the scored checkpoints
inside that range). At every T_open checkpoint, additionally record, without changing anything the life does:
1. Exam bits of the deep_4 mixture, of **each layer alone**, and of layer 1 alone; and bank_1's exam bits.
2. The mixer weights at that moment.
3. Exam bits split by room: rooms visited in the last 256 decisions vs rooms not visited for longer (stale), and newborn rooms vs old ones.
4. The exam's starting state: does the exam start each room from a reset recurrent state or from the life's running state, for every layer? Same for bank_1.
Then answer in ≤ 10 lines: which of these explains the gap (e.g. upper layers or the mixer tuned to the room just visited and wrong for stale rooms; exams starting from a state
the upper layers never see in life; forgetting), with the numbers that show it. Write the table to `results/w11/diagnosis.md`.

Files you may create: `w11_diagnose.py` (import from `w11_deep_cortex.py`; do not edit it), `results/w11/diagnosis.md`, `results/w11/diagnosis.json`. Do not touch other code, `docs/`, `.env`.
No network. Never print secrets. Do not commit. Budget: about 2 hours of wall time.
