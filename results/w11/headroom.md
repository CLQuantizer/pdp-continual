Old rooms retain headroom: bank_1 0.642745, deep_4_norm 0.679667 bits/symbol above the oracle (0.05 criterion: not met).
18 seeds, saved W11b/W11c arms (W11 bank reference); late = 3072/3584/4096; old age ≥512 decisions; newborn = born since preceding checkpoint.
Means: rooms within checkpoint, checkpoints within seed, then seeds; per-seed columns below are late excess bits/symbol.
Oracle = true seeded rule + preceding clean source prefix, never future RNG; floor is H(next 2048 clean symbols | rule, prefix)/2048 at the exact exam position.
Floors: C1/C7=0; M7/M37=0.226404; E30/E110=0.043995 (+0.014449 for an unseen initial row); N=log₂41=5.357552; Z=0 (N/Z excluded from T_open).
G uses exact character-grammar filtering and finite-horizon entropy DP (depth-4 branch collapse, shared word prefixes); exam floors 0.505532–0.705232; entropy rates also in JSON.
Old-room excess falls early→late: bank 1.001→0.643, deep 0.971→0.680; floor saturation is ruled out, but a learning stall is not established (changing rooms/histories).
No new lives or learning; JSON includes all room floors/excesses, checkpoint and per-seed aggregates, source paths and assumptions.

| Seed/statistic | Old bank_1 | Old deep_4_norm | Newborn bank_1 | Newborn deep_4_norm |
|---|---:|---:|---:|---:|
| 132 | 0.609285 | 0.609615 | 0.898165 | 0.941243 |
| 133 | 1.006169 | 1.213535 | 2.032554 | 1.885138 |
| 134 | 0.724231 | 0.776460 | 2.011059 | 2.262565 |
| 135 | 0.666498 | 0.708624 | 1.201327 | 1.309251 |
| 136 | 0.579144 | 0.512109 | 0.352229 | 0.394637 |
| 137 | 0.455933 | 0.471238 | 1.174936 | 1.093616 |
| 144 | 1.085525 | 0.901042 | 1.732871 | 1.556806 |
| 145 | 0.754972 | 0.829879 | 1.663303 | 1.532624 |
| 146 | 0.641214 | 0.777998 | 2.624168 | 2.222604 |
| 147 | 0.532268 | 0.403627 | 1.541774 | 1.439845 |
| 148 | 0.763815 | 0.743946 | 1.737010 | 1.897385 |
| 149 | 0.629587 | 0.695338 | 2.535106 | 2.595554 |
| 150 | 0.557302 | 0.556395 | 2.593062 | 2.350562 |
| 151 | 0.561749 | 0.934779 | 2.718487 | 3.235558 |
| 152 | 0.492617 | 0.486471 | 2.578829 | 2.266468 |
| 153 | 0.694466 | 0.629651 | 2.410467 | 2.246682 |
| 154 | 0.484951 | 0.502518 | 1.386184 | 1.230432 |
| 155 | 0.329690 | 0.480785 | 0.863263 | 0.777081 |
| Mean excess | 0.642745 | 0.679667 | 1.780822 | 1.735447 |
| Mean exam bits | 0.809322 | 0.846235 | 1.947766 | 1.902373 |
| Mean floor | 0.166576 | 0.166568 | 0.166944 | 0.166926 |
| Room-checkpoints | 615 | 615 | 180 | 180 |
| Checkpoint 3072 excess | 0.656608 | 0.703617 | 2.001364 | 1.912677 |
| Checkpoint 3584 excess | 0.636310 | 0.701674 | 1.580672 | 1.645813 |
| Checkpoint 4096 excess | 0.635317 | 0.633711 | 1.760430 | 1.647852 |
