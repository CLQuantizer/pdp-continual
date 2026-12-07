Seed 172. All checks below passed. Scored lives: 0/12.

[Five-line profile diagnosis](PROFILE.md). Raw profiles, original W13b source, old reports and the inherited-source/AST audit are retained in profile-first/.

The first 128 and 256 natural decisions contained no sleep. The independently computed base and stale4 256-decision states match exactly after unused treatment fields are normalized. The two dose-one W13 comparison paths fork this verified common wake-only prefix, then run independently to decision 512; prefix-reuse-*.json records provenance. No scored life uses prefix conversion.

| Check | Measurement |
|---|---|
| optimization_exact | `{"check": "optimization_exact", "decisions": 256, "left": "base", "prefix_sha256": "7086ca328ed20b98df9dd147555fa31f77568696e6bf7892b31adce7e1f3e95a", "replays": 0, "right": "base-reference", "seed": 172, "symbols_bits_choices_replays_parameters_optimizer_stores_rng_traces": true}` |
| optimization_exact | `{"check": "optimization_exact", "decisions": 256, "left": "stale4", "prefix_sha256": "7086ca328ed20b98df9dd147555fa31f77568696e6bf7892b31adce7e1f3e95a", "replays": 0, "right": "original-stale4", "seed": 172, "symbols_bits_choices_replays_parameters_optimizer_stores_rng_traces": true}` |
| W13_exact | `{"check": "W13_exact", "decisions": 512, "prefix": "dose1", "seed": 172}` |
| W13_exact | `{"check": "W13_exact", "decisions": 512, "prefix": "base", "seed": 172}` |
| dose | `{"arm": "replay_base", "budget": {"glances": 111, "nonempty": 111, "sleep_decisions": 111, "symbols": 7104}, "check": "dose", "dose": 1}` |
| isolated_probe_hooks_and_pending_serialization | `{"actual_visit_rows": 0, "arm": "replay_base", "before_next_finite": true, "check": "isolated_probe_hooks_and_pending_serialization", "forgetting_bps": 0.0, "no_learning_or_rng_effect": true, "symbols": 256, "synthetic_visit": true}` |
| exact_resume | `{"arm": "replay_base", "check": "exact_resume", "end": 544, "split": 531, "start": 512}` |
| dose | `{"arm": "replay_stale4", "budget": {"glances": 444, "nonempty": 111, "sleep_decisions": 111, "symbols": 28416}, "check": "dose", "dose": 4}` |
| isolated_probe_hooks_and_pending_serialization | `{"actual_visit_rows": 0, "arm": "replay_stale4", "before_next_finite": true, "check": "isolated_probe_hooks_and_pending_serialization", "forgetting_bps": 0.0, "no_learning_or_rng_effect": true, "symbols": 256, "synthetic_visit": true}` |
| exact_resume | `{"arm": "replay_stale4", "check": "exact_resume", "end": 544, "split": 531, "start": 512}` |

| Isolated checkpoint-copy transition | Dose | Original rescores | Optimized rescores | Exact IDs, symbols, bits, state and RNG |
|---|---:|---:|---:|---|
| replay_base versus original W13b | 1 | 1 | 1 | True |
| replay_stale4 versus original W13b | 4 | 4 | 1 | True |
| replay_stale4 versus W13 replay_stale | 1 | 1 | 1 | True |

The isolated transitions use copies of the decision-256 checkpoint and never enter a life. They exercise nonempty replay with actual selected glance IDs and ordered symbol/bit hashes, covering the changed path even though the natural 256-decision prefix had no sleep. Only timing counters are excluded from state comparisons; gradients, optimizer state, live traces, stores, controller state and RNGs are compared exactly.

| Arm | Parts/life | Max decisions/part | Bound minutes, 1.5× |
|---|---:|---:|---:|
| replay_base | 15 | 274 | 57.871549 |
| replay_stale4 | 28 | 147 | 59.964868 |

Eight seeds require 344 parts, above 300. The amendment selects seeds 172–177: **258 private CPU parts**, with bars 1 and 2 requiring ≥ 5 of 6. Precondition ≥0.10 and mean prequential delta ≤+0.02 are unchanged. Selection preceded all scored runs.

Bounds use measured single-thread operations, full exam-store capacity, 30 seconds startup, checkpoint exams, 256-symbol forgetting probes and birth-rescore allowance. Each sleep keeps all sequential learning steps and one final inherited full-store rescore. These are planning bounds, not measured full-life costs.

Dispatcher layout/hash/privacy checks and all six offline regression tests passed (account cap, resume/recovery, float tolerance, corrupt metrics, dose-four accounting, registered bars, cost sums and small reports). Pending results.json is 1833 bytes, with no per-glance arrays. All scheduler calls in the regression tests were mocked; no kernels were launched.

Measured cost per life remains NA until scored parts finish; assembly sums each life’s part wall_s receipts. Every original artifact and all checkpoints are retained. W13 and all inherited sources match their original hashes. No existing artifacts were deleted. No network calls, scored runs or commits were performed. Local profiling and verification exceeded the rough 90-minute budget.

Orchestrator launch from the repository root; dispatcher loads .env itself:

```sh
setsid .venv/bin/python -u kaggle/w13b/dispatch.py >> results/w13b/dispatch.log 2>&1 < /dev/null &
```
