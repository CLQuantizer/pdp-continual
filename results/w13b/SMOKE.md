W13b timing gate: STOPPED; life smoke not run.

Required total: 8 × (15 + 55) = **560 parts**, cap 300.

| Arm | Parts/life | Max decisions/part | Bound seconds, 1.5× |
|---|---:|---:|---:|
| replay_base | 15 | 274 | 3497.209807 |
| replay_stale4 | 55 | 75 | 3584.227761 |

| Operation | Measured seconds |
|---|---:|
| learn_s | 2.374478 |
| one_s | 0.313256 |
| room_s | 0.576264 |
| full_store_s | 5.175503 |
| checkpoint_s | 18.168819 |
| visit_exam_s | 1.252320 |

Syntax parsed successfully. Not run: seed 172 first-512 exact dose-one comparison, replay counts in a life, exact resume, offline dispatcher tests. These are not claimed to pass.

The initial timing attempt failed its 64-part bound assertion without persisting raw measurements. The second attempt saved raw timings and searched up to 4096 parts, yielding the count above. Both logs remain.

Implementation: w13b_dose.py imports W13; the inherited W12 sleep operation is saved before patching and repeated sequentially. W13 and earlier files are unchanged. stage() refuses counts over 300 before writing a code dataset or kernels.

Launch command: none; staging stopped under the user’s explicit cap.
