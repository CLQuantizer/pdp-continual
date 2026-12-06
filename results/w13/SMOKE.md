Seed 164; L=4096; first 512 decisions measured. Scored lives: 0/16.

| Check | Measurement |
|---|---|
| zero_staleness_exact | {"all_parameters_optimizer_stores_rng_traces": true, "check": "zero_staleness_exact", "decisions": 512, "seed": 164} |
| W12_baseline_exact | {"check": "W12_baseline_exact", "decisions": 512, "seed": 164} |
| same_budget_rule | {"base": {"glances": 80, "nonempty": 80, "sleep_decisions": 80, "symbols": 5120}, "check": "same_budget_rule", "glances_per_nonempty_sleep": 1, "stale": {"glances": 80, "nonempty": 80, "sleep_decisions": 80, "symbols": 5120}, "symbols_per_glance": 64} |
| isolated_probe_hooks_and_pending_serialization | {"actual_visit_rows": 0, "arm": "replay_base", "before_next_finite": true, "check": "isolated_probe_hooks_and_pending_serialization", "forgetting_bps": 0.0, "no_learning_or_rng_effect": true, "symbols": 256, "synthetic_visit": true} |
| exact_resume | {"actual_visit_rows": 0, "arm": "replay_base", "check": "exact_resume", "departure_clocks": true, "end": 544, "pending_exam_buffers": 0, "split": 531, "start": 512} |
| isolated_probe_hooks_and_pending_serialization | {"actual_visit_rows": 0, "arm": "replay_stale", "before_next_finite": true, "check": "isolated_probe_hooks_and_pending_serialization", "forgetting_bps": 0.0, "no_learning_or_rng_effect": true, "symbols": 256, "synthetic_visit": true} |
| exact_resume | {"actual_visit_rows": 0, "arm": "replay_stale", "check": "exact_resume", "departure_clocks": true, "end": 544, "pending_exam_buffers": 0, "split": 531, "start": 512} |

| Prefix | Seed | Decisions | Wall seconds |
|---|---:|---:|---:|
| base | 164 | 512 | 2759.091005 |
| zero | 164 | 512 | 2704.419876 |
| stale | 164 | 512 | 2583.528474 |
| reference | 164 | 512 | 2582.221701 |

Controlled selection: 6000 draws; stale expected share 0.833333; realized 0.834833; uniform 0.333333.

Audit-only treatment flags and room-share reports are excluded from all-zero learner equivalence. Weights, gradients, optimizer state, RNGs, live traces, store contents, actions, losses and probe buffers are compared exactly. The baseline is also compared directly to W12 deep_norm on seed 164.

| Arm | Parts/life | Max decisions/part | Bound minutes, 1.5× |
|---|---:|---:|---:|
| replay_base | 14 | 293 | 58.055619 |
| replay_stale | 14 | 293 | 58.055619 |

224 private CPU parts total; seeds 164–171, both arms. Bounds include 30 seconds startup, full-store rescoring, 256-symbol forgetting probes and 2048-symbol T_open exams.

| Measured operation, seconds | replay_base | replay_stale |
|---|---:|---:|
| learn_s | 2.519423 | 2.519423 |
| one_s | 0.290280 | 0.290280 |
| room_s | 0.581696 | 0.581696 |
| full_store_s | 4.499490 | 4.499490 |
| checkpoint_s | 18.055205 | 18.055205 |
| visit_exam_s | 1.215081 | 1.215081 |
| per_decision_s | 7.054065 | 7.054065 |
| part_extra_exam_bound | 164.000000 | 164.000000 |

First three sleep decisions; one draw each. Uniform share is the base distribution; weighted share is the stale target, displayed for both arms. Realized share is the observed arm draw. Per-glance odds increase exactly with 1+s; room totals also depend on stored counts.

| Arm | Decision | Slot | Staleness | Stored | Uniform share | Weighted share | Realized share |
|---|---:|---:|---:|---:|---:|---:|---:|
| replay_base | 32 | 0 | 23 | 4 | 0.266667 | 0.487310 | 0.000000 |
| replay_base | 32 | 1 | 14 | 5 | 0.333333 | 0.380711 | 1.000000 |
| replay_base | 32 | 2 | 5 | 4 | 0.266667 | 0.121827 | 0.000000 |
| replay_base | 32 | 3 | 0 | 2 | 0.133333 | 0.010152 | 0.000000 |
| replay_base | 33 | 0 | 24 | 4 | 0.266667 | 0.476190 | 0.000000 |
| replay_base | 33 | 1 | 15 | 5 | 0.333333 | 0.380952 | 0.000000 |
| replay_base | 33 | 2 | 6 | 4 | 0.266667 | 0.133333 | 0.000000 |
| replay_base | 33 | 3 | 0 | 2 | 0.133333 | 0.009524 | 1.000000 |
| replay_base | 34 | 0 | 25 | 4 | 0.266667 | 0.466368 | 0.000000 |
| replay_base | 34 | 1 | 16 | 5 | 0.333333 | 0.381166 | 0.000000 |
| replay_base | 34 | 2 | 7 | 4 | 0.266667 | 0.143498 | 1.000000 |
| replay_base | 34 | 3 | 0 | 2 | 0.133333 | 0.008969 | 0.000000 |
| replay_stale | 32 | 0 | 23 | 4 | 0.266667 | 0.487310 | 0.000000 |
| replay_stale | 32 | 1 | 14 | 5 | 0.333333 | 0.380711 | 1.000000 |
| replay_stale | 32 | 2 | 5 | 4 | 0.266667 | 0.121827 | 0.000000 |
| replay_stale | 32 | 3 | 0 | 2 | 0.133333 | 0.010152 | 0.000000 |
| replay_stale | 33 | 0 | 24 | 4 | 0.266667 | 0.476190 | 1.000000 |
| replay_stale | 33 | 1 | 15 | 5 | 0.333333 | 0.380952 | 0.000000 |
| replay_stale | 33 | 2 | 6 | 4 | 0.266667 | 0.133333 | 0.000000 |
| replay_stale | 33 | 3 | 0 | 2 | 0.133333 | 0.009524 | 0.000000 |
| replay_stale | 34 | 0 | 25 | 4 | 0.266667 | 0.466368 | 0.000000 |
| replay_stale | 34 | 1 | 16 | 5 | 0.333333 | 0.381166 | 0.000000 |
| replay_stale | 34 | 2 | 7 | 4 | 0.266667 | 0.143498 | 1.000000 |
| replay_stale | 34 | 3 | 0 | 2 | 0.133333 | 0.008969 | 0.000000 |

First three eight-decision sleep chunks; independent reconstruction matches every replay channel, replay RNG, store replacement RNG, coin RNG and final reservoir IDs through decision 512.

| Arm | Sleep start | Slot | Staleness first..last | Stored | Uniform share | Weighted share | Replayed | Realized share |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| replay_base | 32 | 0 | 23..30 | 4 | 0.266667 | 0.455870 | 2 | 0.250000 |
| replay_base | 32 | 1 | 14..21 | 5 | 0.333333 | 0.381394 | 2 | 0.250000 |
| replay_base | 32 | 2 | 5..12 | 4 | 0.266667 | 0.154360 | 3 | 0.375000 |
| replay_base | 32 | 3 | 0..0 | 2 | 0.133333 | 0.008375 | 1 | 0.125000 |
| replay_base | 40 | 0 | 31..38 | 4 | 0.266667 | 0.410577 | 2 | 0.250000 |
| replay_base | 40 | 1 | 22..29 | 5 | 0.333333 | 0.382379 | 3 | 0.375000 |
| replay_base | 40 | 2 | 13..20 | 4 | 0.266667 | 0.201229 | 1 | 0.125000 |
| replay_base | 40 | 3 | 0..0 | 2 | 0.133333 | 0.005815 | 2 | 0.250000 |
| replay_base | 304 | 0 | 0..0 | 5 | 0.047619 | 0.000906 | 0 | 0.000000 |
| replay_base | 304 | 1 | 4..11 | 9 | 0.085714 | 0.013702 | 0 | 0.000000 |
| replay_base | 304 | 2 | 5..12 | 7 | 0.066667 | 0.011925 | 0 | 0.000000 |
| replay_base | 304 | 3 | 6..13 | 10 | 0.095238 | 0.018848 | 1 | 0.125000 |
| replay_base | 304 | 4 | 7..14 | 6 | 0.057143 | 0.012396 | 0 | 0.000000 |
| replay_base | 304 | 5 | 8..15 | 11 | 0.104762 | 0.024718 | 1 | 0.125000 |
| replay_base | 304 | 6 | 9..16 | 6 | 0.057143 | 0.014569 | 1 | 0.125000 |
| replay_base | 304 | 7 | 10..17 | 5 | 0.047619 | 0.013047 | 1 | 0.125000 |
| replay_base | 304 | 8 | 11..18 | 8 | 0.076190 | 0.022324 | 0 | 0.000000 |
| replay_base | 304 | 9 | 20..27 | 7 | 0.066667 | 0.030946 | 0 | 0.000000 |
| replay_base | 304 | 10 | 189..196 | 3 | 0.028571 | 0.105102 | 2 | 0.250000 |
| replay_base | 304 | 11 | 180..187 | 3 | 0.028571 | 0.100211 | 0 | 0.000000 |
| replay_base | 304 | 12 | 171..178 | 3 | 0.028571 | 0.095320 | 0 | 0.000000 |
| replay_base | 304 | 13 | 162..169 | 3 | 0.028571 | 0.090429 | 0 | 0.000000 |
| replay_base | 304 | 14 | 153..160 | 5 | 0.047619 | 0.142564 | 1 | 0.125000 |
| replay_base | 304 | 15 | 116..123 | 6 | 0.057143 | 0.130863 | 0 | 0.000000 |
| replay_base | 304 | 16 | 115..122 | 3 | 0.028571 | 0.064888 | 0 | 0.000000 |
| replay_base | 304 | 17 | 114..121 | 5 | 0.047619 | 0.107241 | 1 | 0.125000 |
| replay_stale | 32 | 0 | 23..30 | 4 | 0.266667 | 0.455870 | 2 | 0.250000 |
| replay_stale | 32 | 1 | 14..21 | 5 | 0.333333 | 0.381394 | 5 | 0.625000 |
| replay_stale | 32 | 2 | 5..12 | 4 | 0.266667 | 0.154360 | 1 | 0.125000 |
| replay_stale | 32 | 3 | 0..0 | 2 | 0.133333 | 0.008375 | 0 | 0.000000 |
| replay_stale | 40 | 0 | 31..38 | 4 | 0.266667 | 0.410577 | 3 | 0.375000 |
| replay_stale | 40 | 1 | 22..29 | 5 | 0.333333 | 0.382379 | 3 | 0.375000 |
| replay_stale | 40 | 2 | 13..20 | 4 | 0.266667 | 0.201229 | 2 | 0.250000 |
| replay_stale | 40 | 3 | 0..0 | 2 | 0.133333 | 0.005815 | 0 | 0.000000 |
| replay_stale | 304 | 0 | 0..0 | 5 | 0.047619 | 0.000916 | 0 | 0.000000 |
| replay_stale | 304 | 1 | 4..11 | 9 | 0.085714 | 0.013849 | 0 | 0.000000 |
| replay_stale | 304 | 2 | 5..12 | 7 | 0.066667 | 0.012053 | 0 | 0.000000 |
| replay_stale | 304 | 3 | 6..13 | 10 | 0.095238 | 0.019050 | 0 | 0.000000 |
| replay_stale | 304 | 4 | 7..14 | 6 | 0.057143 | 0.012529 | 0 | 0.000000 |
| replay_stale | 304 | 5 | 8..15 | 11 | 0.104762 | 0.024983 | 1 | 0.125000 |
| replay_stale | 304 | 6 | 9..16 | 6 | 0.057143 | 0.014726 | 0 | 0.000000 |
| replay_stale | 304 | 7 | 10..17 | 5 | 0.047619 | 0.013187 | 0 | 0.000000 |
| replay_stale | 304 | 8 | 11..18 | 11 | 0.104762 | 0.031026 | 0 | 0.000000 |
| replay_stale | 304 | 9 | 12..19 | 4 | 0.038095 | 0.012014 | 0 | 0.000000 |
| replay_stale | 304 | 10 | 189..196 | 3 | 0.028571 | 0.106239 | 2 | 0.250000 |
| replay_stale | 304 | 11 | 180..187 | 3 | 0.028571 | 0.101295 | 1 | 0.125000 |
| replay_stale | 304 | 12 | 171..178 | 3 | 0.028571 | 0.096351 | 0 | 0.000000 |
| replay_stale | 304 | 13 | 162..169 | 3 | 0.028571 | 0.091407 | 0 | 0.000000 |
| replay_stale | 304 | 14 | 153..160 | 5 | 0.047619 | 0.144106 | 2 | 0.250000 |
| replay_stale | 304 | 15 | 116..123 | 6 | 0.057143 | 0.132278 | 2 | 0.250000 |
| replay_stale | 304 | 16 | 115..122 | 3 | 0.028571 | 0.065590 | 0 | 0.000000 |
| replay_stale | 304 | 17 | 114..121 | 5 | 0.047619 | 0.108401 | 0 | 0.000000 |

Smoke-only correction: no eligible natural old-room visit had closed by decision 544. The 256-symbol end/before-next hooks and pending-probe serialization were exercised on isolated copies, with no learning or RNG effect. Actual resume states were compared separately; no synthetic visit enters a scored life.
All seven original checkpoints and receipts are preserved under pre-probe-smoke/. Only smoke() changed in the complete module AST; every other source hash and every saved experiment state remained exact. Headers were rebound to the corrected smoke version. The machine, sampler, learning rule, loop and bars were unchanged. Proof: smoke-adoption.json.

Launch from /root/pdp (dispatcher loads .env itself):

```sh
setsid .venv/bin/python -u kaggle/w13/dispatch.py >> results/w13/dispatch.log 2>&1 < /dev/null &
```

After launch, the dispatcher assembles RESULTS.md and small results.json automatically. Reassembly:

```sh
.venv/bin/python kaggle/w13/dispatch.py --assemble-only
```

No network calls, scored runs, deletions of existing artifacts or commits were performed by this worker. Offline scheduler calls are mocked.
