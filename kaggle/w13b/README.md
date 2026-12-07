W13b tests four sequential stale-weighted replay glances against one uniform
replay glance per sleep decision. It imports W13 and keeps its world, learning
rates, stores, controller, probes and scoring. Principles 2 and 4 apply.

The 7 Dec profile-first amendment permits eliminating intermediate exam-store
rescoring within the same sleep decision. Those scores are overwritten before
any consumer; the final rescore retains the exact inherited batching and order.
Every replay draw and learning step remains in its original order.

`plan.json` records the seed set selected by the measured 1.5× timing bound:
eight seeds 172–179 and bars 6/8 if the total is ≤300; otherwise six seeds
172–177 and bars 5/6 if that total is ≤300. No scored run chooses this scope.
The precondition remains base forgetting ≥0.10, and mean prequential delta
remains ≤+0.02 bits/symbol. If bar 1 fails, replay of stored glances at four times the dose does not protect old rooms in this cortex, and the fix has to be in how the shared features learn, not in sleep.

Offline smoke and stage:

```sh
.venv/bin/python -u w13b_dose.py --smoke --stage > results/w13b/smoke-profile-first.log 2>&1
.venv/bin/python kaggle/w13b/isolated_sleep.py > results/w13b/isolated-sleep.log 2>&1
.venv/bin/python kaggle/w13b/dispatch.py --check-only
.venv/bin/python kaggle/w13b/dispatch.py --offline-test
```

The orchestrator launches from the repo root (dispatcher reads `.env` itself):

```sh
setsid .venv/bin/python -u kaggle/w13b/dispatch.py >> results/w13b/dispatch.log 2>&1 < /dev/null &
```

Private CPU dataset `ezzzzzx/pdp-code-w13b`; private kernels
`ezzzzzx/w13b-<arm-with-hyphens>-s<seed>-p<part>`. GPU, TPU and internet are off.
At most five account kernels run at once; exact predecessor checkpoints feed
each life. One retry per part; validated fetched outputs resume without repush.
No artifacts are pruned. Source hashes bind smoke, code dataset and receipts.

Assembly is automatic, or:

```sh
.venv/bin/python kaggle/w13b/dispatch.py --assemble-only
```

RESULTS.md starts with per-seed paired deltas, bar counts, night-sleep shares
and measured per-life CPU wall seconds (sum of that life's part receipts).
Full-life cost is NA before all parts are measured. Small results.json contains
scalar metrics and part receipts, never per-glance arrays. Full raw outputs
and checkpoints remain available. No worker verdict is assigned.

The first 256-decision base/original-stale4/optimized-stale4 prefixes are computed
independently. If all contain no sleep and their complete states match, the two
dose-one W13 comparisons fork that verified common prefix at decision 256,
changing only the unused treatment/reporting fields, class and checkpoint header.
They then run independently to 512. Prefix provenance is saved explicitly.
The isolated checkpoint-copy check exercises actual one/four-glance transitions
and selected glance IDs even when the natural prefix has no sleep. Dispatcher
preflight requires its passing receipt as well as the natural smoke receipt.
