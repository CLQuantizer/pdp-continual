| Check | Seed | Decisions | Exact |
|---|---|---|---|
| Forced scale 1 versus base | 186 | 512 | True |
| Base resume, split 531 | 186 | 512–544 | True |
| Feature SI resume, split 531 | 186 | 512–544 | True |

Exact comparison covers parameters and gradients, Adam moments/clocks, optimizer mask and importance (on resume), live hidden states and eligibility traces, stores, actions, bit totals and Torch/NumPy RNG. Wall clocks are excluded. Isolated old-room 256-symbol probe hooks and pending-exam serialization also match exactly.

| Layer | Group | Min scale at 512 | Median scale at 512 | Max scale at 512 | Parameters |
|---|---|---|---|---|---|
| layer_1 | features | 0.153430 | 0.511167 | 0.957386 | 18816 |
| layer_1 | readouts | 1.000000 | 1.000000 | 1.000000 | 89152 |
| layer_2 | features | 0.064822 | 0.555133 | 0.947593 | 313728 |
| layer_2 | readouts | 1.000000 | 1.000000 | 1.000000 | 89152 |
| layer_3 | features | 0.069355 | 0.556987 | 0.925491 | 313728 |
| layer_3 | readouts | 1.000000 | 1.000000 | 1.000000 | 89152 |
| layer_4 | features | 0.087006 | 0.558177 | 0.925046 | 313728 |
| layer_4 | readouts | 1.000000 | 1.000000 | 1.000000 | 89152 |
| mixer | mixer | 1.000000 | 1.000000 | 1.000000 | 4 |

| Layer | Optimizer steps audited | Minimum feature scale | Minimum feature median over steps | Maximum feature scale | Readout/mixer scale |
|---|---|---|---|---|---|
| layer_1 | 512 | 0.017997 | 0.510958 | 1.000000 | 1 |
| layer_2 | 512 | 0.010698 | 0.551130 | 1.000000 | 1 |
| layer_3 | 512 | 0.011560 | 0.552291 | 1.000000 | 1 |
| layer_4 | 512 | 0.006377 | 0.554845 | 1.000000 | 1 |
| mixer | 512 | NA | NA | NA | 1 |

Exact parameter split, in each of all four layers:

- SI features: `model.nu`, `model.theta`, `model.B_re`, `model.B_im`, `model.embedding.weight`, `channel_emb`.
- Unscaled readouts: `model.W.weight`, `model.P1.weight`, `model.P2.weight`, `model.V.weight`.
- Unscaled mixer: `mixer.raw`, updated by inherited `NonnegativeAdam`, including its projection.

B_re/B_im include all upper-layer input columns (symbol/channel plus detached lower features). P1/P2 stay plastic as requested, although their product also enters the detached See features. A whitelist assertion rejects any unclassified trainable tensor.

On every optimizer step in the 512-decision SI smoke, readouts equal the captured ordinary Adam proposals bit for bit; readout importance stays zero. The unchanged inherited mixer step is audited at every call. Each feature scale is computed from that tensor’s old importance and its own tensor mean. Per-step feature medians are checked ≥0.3 and all scales ≤1. Initial all-zero importance gives exactly one. No changes to losses, clipping, rates, moments, replay dose, world or controller.

| Quantity | Measured |
|---|---|
| Seeds | 186–191, both arms |
| Required count, bars 1–2 | 5 of 6 |
| Parts per base life | 22 |
| Parts per SI feature life | 17 |
| Total staged parts | 234 |
| Part cap | 250 |
| Maximum part bound, seconds | 3557.740825 |
| Speed margin | 1.5 |
| Verified code files | 36 |
| Offline dispatcher/scoring tests | 6 |
| Scored lives launched | 0 |

Timing: slowest of three measurements per operation, including full-store scoring, checkpoints and visit/birth probe allowances; 30 seconds startup plus 1.5× measured work. Full measurements in `timing.json`; each bound ≤3600 seconds. The measured plan fixes all six seeds before scoring. No fallback or bar changes.

Optimizer regression: independent SI formula, exact readout proposals and Adam moments, pickle and state_dict restore in both force modes. Dispatcher regressions: account concurrency and resumption, already-fetched outputs, numeric validators, missing-data bars and compact reports, visit contexts and predecessor checkpoint routing. Staging checks every generated entry point and source hash.

Launch from `/root/pdp` (orchestrator only; dispatcher loads `.env` itself):

```sh
setsid .venv/bin/python -u kaggle/w14b/dispatch.py >> results/w14b/dispatch.log 2>&1 < /dev/null &
```

No network used during preparation. No scored lives launched. No commit.
