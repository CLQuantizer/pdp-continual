| Check | Measured result |
|---|---|
| W11b reference vs deep_norm, seed 156, first 512 decisions | Exact shared parameters, Adam, RNGs, traces, actions, sleeps and logs |
| Frozen-zero keyed vs deep_norm, first 512 decisions | 512 glances; maximum bits difference 0 |
| Adapter locality | 385 awake + 127 replay updates; 0 unrelated changes; physical-slot mapping and birth boundaries checked |
| Birth reset | 4 natural births; all 19 slots separately checked: A=0, B=initial, Adam state empty, effective readout exactly zero |
| Logging on/off, both arms, decisions 512–640 | Exact physical state, predictions, actions, stores, optimizers and RNGs |
| Resume, both arms, split 571 → 640 | Exact physical state and all pending exam buffers; initial B buffers checked |
| Before-next hook on isolated saved copies, both arms | Finite; no learning; exact across the two resume paths |
| Offline regressions | 6 passed, all Kaggle operations mocked |
| Staged entrypoints / code hashes | 948 / 33 checked |

| Arm | Parts per life | Decisions per part, at most | Bound seconds | Bound minutes |
|---|---:|---:|---:|---:|
| deep_norm | 35 | 118 | 3470.204328 | 57.836739 |
| deep_norm_keyed | 44 | 94 | 3571.761128 | 59.529352 |

Bounds use measured learning, room/store rescoring, 2048-symbol visit exams and all-room checkpoints, a twofold margin and 30 seconds startup. Kernels use one CPU worker; dispatcher cap is 5.

| First 512-decision run | Measured wall seconds |
|---|---:|
| w11b | 2803.222951 |
| baseline512 | 2795.197325 |
| frozen512 | 3449.019093 |
| keyed512 | 3542.166065 |

Successful smoke elapsed time: 9553.0 seconds (2.654 hours), including continuation pauses; this exceeded the approximate two-hour target. Timing basis is recorded in smoke.json.

The real short-window baseline log has 5 old-room visits and 0 completed return pairs; keyed has 6 visits and 1 completed pair. Unreturned visits retain null before-next fields. The finite before-next-hook tests use isolated copies and are never inserted into real logs or the registered forgetting statistic.

The 512-decision phase was followed by a bounded continuation. Its first attempt had a wall-field bookkeeping error, fixed by reading completed phase receipts. Experiment source bytes stayed identical throughout. Executed continuation source is saved as smoke-finish-source.py and hash-bound in smoke.json. The canonical runner also passed its fresh-output initial gate against the four genuine hash-bound caches.

Forgetting probes use the same fixed clean 2048-symbol room continuation at both endpoints, reset recurrent state, no learning; its generation follows T_open’s native-then-newborn order. Other-room decisions count awake room stays; gap_decisions also includes travel and sleep. Visits are awake stay segments closed by sleep, travel, eight-stay plan end, death or life end.

Scored lives launched: 0 of 24. Registered bars and seeds 156–167 are unchanged. No commit.

Launch from the repository root:

```sh
setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &
```
