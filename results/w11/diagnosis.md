- Partial: two-thread bank replay fails 1e-9 (2048 exam error +0.044966 bits/symbol; preq error 731.232 bits; changed wake/replay sequence); deep rerun stopped for runtime before its first 128-decision marker.
- Table uses scored bank/mix/weights; heads and counterfactuals use original saved 1024/2048 states (forward drift ≤1.66e-9); — means unavailable.
- Mixer calibration dominates the bad 1024 checkpoint: mix 1.954034, L1 1.667305; normalizing fixed weights (sum 0.472687) gives 1.446116 versus bank 1.483605.
- Mix−L1 is +0.500687 on recent rooms, −0.141188 on stale rooms: no stale-specific upper-layer penalty there. At 2048, mixing helps L1 (0.975798 versus 1.029205).
- All exam layers/bank start with h=0, prev=−1; wake carries state; replay zeros h but uses stored prev. Running h worsens deep +0.008078/+0.008036; the 1024 mix−L1 penalty persists after 256 symbols (+0.281948).
- Identical probes on 10 surviving, revisited rooms improve −1.169759 mixture bits/symbol from 1024→2048 (0/10 worsen; L1 1/10): no net mixture forgetting on these probes.
- Supported: episodic mixer underconfidence on clean exams. Adaptation to the noisy life is a plausible cause, not experimentally isolated.
- Scored prefix T_open is deep 1.543106 versus bank 1.636379 (−0.093274), so this prefix does not exhibit the full-life reversal; exact replay/full layer coverage remain unmet, and no six-seed cause is established.
- Groups: recent = slot observed in the last 256 decisions; newborn = born since previous checkpoint; recent/stale memberships can differ by arm.

| Decision | Rooms | n bank/deep | Bank | Deep mix | L1 alone | L2 alone | L3 alone | L4 alone | Unit-sum mix | Running-h mix | Raw mixer weights L1–L4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | all | 15/15 | 2.357808 | 1.488683 | — | — | — | — | — | — | 0.488303, 0.101965, 0.140950, 0.155737 |
| 512 | recent | 10/10 | 2.071278 | 1.324263 | — | — | — | — | — | — | — |
| 512 | stale | 5/5 | 2.930869 | 1.817524 | — | — | — | — | — | — | — |
| 512 | newborn | 4/4 | 3.872818 | 1.250041 | — | — | — | — | — | — | — |
| 512 | old | 11/11 | 1.806896 | 1.575462 | — | — | — | — | — | — | — |
| 1024 | all | 15/15 | 1.483605 | 1.954034 | 1.667305 | 1.959953 | 1.876398 | 1.797067 | 1.446116 | 1.962112 | 0.291929, 0.035707, 0.052369, 0.092682 |
| 1024 | recent | 11/10 | 1.267600 | 1.576620 | 1.075933 | 1.439940 | 1.431104 | 1.312944 | 0.947186 | 1.585507 | — |
| 1024 | stale | 4/5 | 2.077621 | 2.708861 | 2.850049 | 2.999979 | 2.766988 | 2.765312 | 2.443977 | 2.715321 | — |
| 1024 | newborn | 4/4 | 2.220077 | 2.203529 | 2.179486 | 2.135609 | 2.156807 | 1.899834 | 1.778237 | 2.210047 | — |
| 1024 | old | 11/11 | 1.215797 | 1.863308 | 1.481057 | 1.896078 | 1.774432 | 1.759697 | 1.325345 | 1.871954 | — |
| 1536 | all | 14/14 | 1.616381 | 1.753908 | — | — | — | — | — | — | 0.283446, 0.066090, 0.099850, 0.126527 |
| 1536 | recent | 10/8 | 1.669805 | 2.409275 | — | — | — | — | — | — | — |
| 1536 | stale | 4/6 | 1.482820 | 0.880086 | — | — | — | — | — | — | — |
| 1536 | newborn | 3/3 | 3.536829 | 3.157194 | — | — | — | — | — | — | — |
| 1536 | old | 11/11 | 1.092622 | 1.371194 | — | — | — | — | — | — | — |
| 2048 | all | 14/14 | 1.087722 | 0.975798 | 1.029205 | 1.410210 | 1.405725 | 1.370367 | 0.970060 | 0.983833 | 0.348780, 0.114964, 0.155514, 0.197654 |
| 2048 | recent | 8/9 | 1.042221 | 0.813707 | 0.816525 | 1.168738 | 1.144480 | 1.161056 | 0.794928 | 0.821963 | — |
| 2048 | stale | 6/5 | 1.148390 | 1.267561 | 1.412029 | 1.844860 | 1.875965 | 1.747125 | 1.285297 | 1.275200 | — |
| 2048 | newborn | 1/1 | 0.276768 | 0.421523 | 0.382127 | 0.879468 | 0.871687 | 1.095810 | 0.308405 | 0.432971 | — |
| 2048 | old | 13/13 | 1.150103 | 1.018434 | 1.078980 | 1.451037 | 1.446805 | 1.391486 | 1.020956 | 1.026207 | — |
