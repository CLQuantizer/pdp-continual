W13 stages both replay arms on seeds 164–171. The life imports W12's `deep_norm`
loop unchanged; only `Reservoir.draw` during `sleep_decision` is replaced.
Principles 2 and 4: improve the compressor by choosing which history to replay.

A room departure completes at decision boundary t+1. At decision u the slot's
staleness is u minus that boundary, with current room/corridor forced to zero.
The slot clock survives births, as do the inherited per-channel replay reservoirs.
A stored glance has weight 1+s; normalization is over all glances, so store room
counts still matter. Sampling uses `life.sleep_rng`. All-zero ages use the original
integer draw, preserving the original stream exactly. Each nonempty sleep
replays one 64-symbol glance, followed by the inherited exam-store rescore.

From the repository root, offline smoke and staging:

```sh
.venv/bin/python -u w13_stale_replay.py --smoke --stage > results/w13/smoke.log 2>&1
.venv/bin/python kaggle/w13/check_selection.py
.venv/bin/python kaggle/w13/dispatch.py --check-only
.venv/bin/python kaggle/w13/dispatch.py --offline-test
```

The orchestrator launches (the dispatcher reads `.env` itself):

```sh
setsid .venv/bin/python -u kaggle/w13/dispatch.py >> results/w13/dispatch.log 2>&1 < /dev/null &
```

Private CPU dataset: `ezzzzzx/pdp-code-w13`. All kernels have GPU/TPU/internet off,
use one learner worker and have exact predecessor checkpoint dependencies. The
scheduler accounts for other active kernels, caps concurrency at five, and
recovers validated fetched outputs before retrying. One retry is permitted.
No checkpoints or earlier outputs are pruned. Source hashes bind smoke, code
copies, dispatcher state and every part output; changing staged code is rejected.

Final assembly (also automatic after dispatch):

```sh
.venv/bin/python kaggle/w13/dispatch.py --assemble-only
```

`results/w13/RESULTS.md` begins with paired deltas, preregistered bar quantities
and night-sleep shares. `results.json` has scalar per-life metrics and part timing
receipts; per-glance logs, visit arrays, inputs and room checkpoints remain only
in raw kernel outputs. Pending reports show NA and zero measured counts; no
scored lives are simulated or imputed. No worker verdict is assigned.

Measured timings, the 1.5× part bounds, exactness checks and the first three sleep
decisions' per-room realized/expected shares are in `results/w13/smoke.json` and
`SMOKE.md`. The first three decisions each draw one glance; realized shares are
therefore 0 or 1. Weighted per-glance probabilities, rather than the order of three
random draws, determine the staleness effect. `selection-smoke.json` records the
6,000-draw controlled check through the actual sleep selection hook.

Audit fields: `uniform_share` is the base distribution and `weighted_share` is the
stale target distribution (shown for both arms for comparison). `realized_share`
is the draw actually made by that arm. A room with more stored glances can have
more total replay mass than a staler room; per-glance odds are exactly
`(1+s_old)/(1+s_recent)`.

Preregistered scoring, seeds 164–171 (unchanged):

| Quantity | Bar |
|---|---|
| Base mean old-room forgetting | ≥ 0.10 bits/symbol |
| Stale − base mean forgetting | ≤ −0.05 on ≥ 6/8 seeds |
| Stale − base T_open | ≤ −0.05 on ≥ 6/8 seeds |
| Stale − base prequential bits/symbol | ≤ +0.02, mean over eight seeds |

Forgetting is W12's equal-weight mean over completed old-room visit pairs,
using the same 256-symbol continuation at both endpoints. T_open averages rooms
within each checkpoint, then the eight checkpoints. Old late excess uses age
≥512 at decisions 3072/3584/4096 and W11's oracle at the exact recorded position.
Night shares use night sleep decisions divided by all sleep decisions.

Additional offline audits (after smoke checkpoints exist):

```sh
.venv/bin/python kaggle/w13/check_zero.py
.venv/bin/python kaggle/w13/check_audit.py
.venv/bin/python kaggle/w13/audit_sleeps.py > results/w13/sleep-chunks.log 2>&1
.venv/bin/python kaggle/w13/finish.py
```

`audit_sleeps.py` also prints the first three eight-decision chunks, not only the
first three single decisions. It independently reconstructs all replacement
coins and replay draws, checks reservoir IDs and all relevant RNGs, and reports
actual versus expected room shares. `check_audit.py` checks that reconstruction
against the real sleep hook with synthetic stores and room transitions.
