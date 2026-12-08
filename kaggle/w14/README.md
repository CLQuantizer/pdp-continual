W14 tests local accumulated synaptic importance in the unchanged W12 deep_norm
life. It serves compression principles 2 and 4. Both arms use uniform replay at
one stored 64-symbol glance per nonempty sleep decision, the original W13 base
dose. The four layers still learn from their own clipped trace gradients; the
normalized mixer still learns from its own mixture loss.

For each tensor, scale = 1/(1 + old_omega / mean(old_omega)), or exactly one
when its mean is zero. Adam's moments and step clock are unchanged. Scale the
optimizer's proposed parameter displacement, then accumulate
omega += abs(clipped_gradient * actual_applied_displacement). The mixer's
proposal includes its inherited nonnegative projection. No quadratic penalty,
new learning rate, importance decay, birth reset or loss change is introduced.
Every trainable parameter, including channel embeddings and mixer raw weights,
has history. Tensor means never cross tensor boundaries. Float32 importance
and the force-one setting persist in pickle checkpoints and optimizer state_dict.

`plan.json` records the measured conservative bound: 1.5 times the slowest of
three measurements per operation, plus startup, full-store scoring, checkpoints,
visit probes and birth scoring allowances. Every part is at most 3,600 seconds
under that bound. Eight seeds 180–187 use bars 6/8 unless their total exceeds
250 parts, in which case the registered fallback is seeds 180–185 and bars 5/6.
Scope is selected from timing before scored lives, never from scores.

Offline verification and staging:

```sh
.venv/bin/python -u w14_metaplastic.py --smoke --stage > results/w14/smoke.log 2>&1
.venv/bin/python kaggle/w14/optimizer_audit.py
.venv/bin/python kaggle/w14/dispatch.py --check-only
.venv/bin/python kaggle/w14/dispatch.py --offline-test
```

The orchestrator launches from `/root/pdp`; the dispatcher reads `.env` itself:

```sh
setsid .venv/bin/python -u kaggle/w14/dispatch.py >> results/w14/dispatch.log 2>&1 < /dev/null &
```

Private CPU dataset `ezzzzzx/pdp-code-w14`; private kernels
`ezzzzzx/w14-<arm-with-hyphens>-s<seed>-p<part>`. GPU, TPU and internet are off.
At most five account kernels run at once, including external jobs. Each part
loads its exact predecessor checkpoint; one retry is allowed. Validated fetched
outputs resume without repush. No artifacts are pruned. Code hashes bind smoke,
staged sources and result receipts. No network is used while preparing W14.

Assembly runs automatically, or use:

```sh
.venv/bin/python kaggle/w14/dispatch.py --assemble-only
```

RESULTS.md begins with paired per-seed si minus base values, including forgetting,
T_open, old-room late excess over exact oracle floors, prequential bits/symbol,
and newborn exams. Counts, night-sleep shares and end-of-life layer/mixer scale
medians follow. Small results.json keeps scalar metrics and part receipts;
per-glance arrays stay in raw outputs. Missing lives remain NA. Precondition
base forgetting >=0.10; bars forgetting and T_open <=-0.05 on the registered
count, mean prequential delta <=+0.02. Newborn exams are report-only. No worker
verdict is assigned.
