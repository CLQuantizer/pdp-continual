W14b serves compression principles 2 and 4. It imports W14 and keeps its life,
world, uniform single-glance sleep replay, own losses, traces, clipping, Adam
moments, rates, exams and controller. Seeds are fixed at 186–191 for both arms.

SI scales only each layer's nu, theta, B_re, B_im, embedding.weight and
channel_emb. W.weight, P1.weight, P2.weight and V.weight use ordinary Adam's
proposed displacement unchanged. The normalized mixer's raw weight tensor
uses the inherited NonnegativeAdam unchanged. P1/P2 remain unscaled even though
their products also enter detached See inputs, as specified for readouts.

For each feature tensor: use old omega and its own tensor mean for
scale = 1/(1 + omega/mean(omega)), exactly one at zero; scale the Adam
proposal displacement; then omega += abs(clipped_gradient * applied_delta).
No tensor mean crosses parameter boundaries. Readout omega slots stay zero.
The mask, importance and force-one setting survive pickle and state_dict.

Prepare offline (CPU smoke only; scored lives run on Kaggle):

```sh
.venv/bin/python -u w14b_si_features.py --smoke --stage > results/w14b/smoke.log 2>&1
.venv/bin/python kaggle/w14b/optimizer_audit.py
.venv/bin/python kaggle/w14b/staging_audit.py
.venv/bin/python kaggle/w14b/dispatch.py --check-only
.venv/bin/python kaggle/w14b/dispatch.py --offline-test
.venv/bin/python kaggle/w14b/summarize.py --pending
```

Timing uses the slowest of three measurements for each inherited operation,
including full-store scoring, 2048-symbol exams, 256-symbol visit probes, plus
startup and a 1.5× margin. Each part's bound must be ≤3600 seconds. If the six
fixed seeds need more than 250 parts, preparation stops; there is no fallback.

The orchestrator launches from /root/pdp. The dispatcher reads .env itself:

```sh
setsid .venv/bin/python -u kaggle/w14b/dispatch.py >> results/w14b/dispatch.log 2>&1 < /dev/null &
```

Private code dataset: ezzzzzx/pdp-code-w14b. Private CPU kernels:
ezzzzzx/w14b-<arm-with-hyphens>-s<seed>-p<part>; GPU, TPU and internet disabled.
Account-wide concurrency ≤5, one retry per kernel, exact predecessor checkpoints,
validated local outputs reconciled before re-push. No network during preparation.

Assembly runs automatically, or:

```sh
.venv/bin/python kaggle/w14b/dispatch.py --assemble-only
```

RESULTS.md begins with per-seed si_features minus base: forgetting, T_open,
old-room late excess, prequential bits/symbol and newborn exams, followed by
counts against the fixed bars. Missing measurements remain NA. Base mean
forgetting ≥0.10 is the precondition; forgetting and T_open deltas ≤−0.05 on
≥5/6 each; mean prequential delta ≤+0.02. No verdict is assigned.
Small results.json excludes per-glance and per-decision arrays, retaining
scalar metrics, deltas, bars, scale medians and part receipts.
