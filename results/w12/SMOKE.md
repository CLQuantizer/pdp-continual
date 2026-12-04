W12 speed audit, seed 156; no scored lives launched.

Cause: scoring repeated room discovery, masks and Python/module dispatch on every symbol and layer. The conservative part bound amplified the mixed-room store and exam costs. Routing now happens once per batch; single-room probes use their slot directly; mixed-room work runs in TorchScript with unchanged per-room GEMM shapes. Frozen-zero adapters are skipped; optimizers persist.

| 128-decision profile (two local workers) | Baseline seconds | Unfixed keyed seconds |
|---|---:|---:|
| Wall | 864.221 | 950.100 |
| Learning | 629.862 | 612.517 |
| Scoring | 224.251 | 309.332 |
| Forgetting exams | 0.000 | 0.000 |

Both prefixes have 128 glances, zero replay and zero forgetting/T_open exams. The keyed profile made 67,584 unique calls (12.708 s), spent 30.555 s in the routing closure itself and 25.372 s in adapter forward calls (nested cumulative times are not additive). The birth-triggered store rescore took 4.387 s. Late/full-store, replay and exam costs are covered by the separate operation measurements.

| Serial unprofiled first 128 decisions | Seconds/decision | CPU seconds |
|---|---:|---:|
| deep_norm | 4.009326 | 349.495 |
| deep_norm_keyed | 2.818829 | 322.653 |

Keyed/baseline wall cost: 0.703068; CPU cost: 0.923197; target ≤1.3. Host load varied between the serial runs; these measurements do not establish an inherent speedup.

First 256 decisions: every glance bit hash, bit sum, room choice, input and sleep decision equals the hash-bound unfixed reference. Fresh first-128 state comparison includes all learner/adapter parameters, optimizer state, stores and RNGs. The archived learning/controller AST matches the unfixed source. Fresh frozen-zero, replay locality, all-slot reset and split-resume checks passed. Checkpoint paths for this audit are under /tmp; originals are preserved.

| Operation timing, seconds | Baseline | Fixed keyed | Ratio |
|---|---:|---:|---:|
| Learn 64 symbols | 2.285609 | 2.432403 | 1.064225 |
| Score one glance | 0.302235 | 0.393679 | 1.302561 |
| Score one room reservoir | 0.847310 | 0.717048 | 0.846264 |
| Rescore full store | 4.983961 | 5.167164 | 1.036759 |
| T_open (2048 symbols) | 20.207061 | 34.349024 | 1.699853 |
| Forgetting probe (256 symbols) | 1.421019 | 1.517443 | 1.067855 |
| Conservative per-decision cost | 7.308506 | 7.639935 | 1.045348 |

Conservative per-decision ratio: 1.045348. Replay costs one learn plus one full-store rescore. Original stage full-store timings were 4.890/20.213 s and T_open 29.538/142.752 s (baseline/keyed). The old mixed-channel room fixture was pessimistic, but full-store cost dominated the old maximum.

| Arm | Parts/life | Max decisions/part | Bound minutes (1.5×) |
|---|---:|---:|---:|
| deep_norm | 15 | 274 | 57.115598 |
| deep_norm_keyed | 16 | 256 | 56.499956 |

248 private CPU parts total; 16 lives, seeds 156–163. Forgetting exams remain 256 symbols; T_open remains 2048 symbols. All bounds include 30 seconds startup. The room fixture uses a single channel; mixed-room store/exam bounds remain conservative.

Launch from /root/pdp; dispatcher loads .env itself:

```sh
setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &
```

Raw profile, cost and source evidence: speed-*.json, smoke.json, pre-speed-source.py. No network, no commit.

Offline verification: six regressions passed; 248 folders and 33 source hashes checked. results.json is 1,646 bytes; scored lives = 0.
