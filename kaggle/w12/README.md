W12 staging — 4 Dec cost amendment

Seeds 156–163, both arms: 16 lives. Forgetting probes score the first 256
symbols of the existing 2048-symbol room exam, on old rooms only. Native-room
RNG generation order is preserved by generating the original continuation
before slicing. T_open checkpoints remain exactly as W11b.

Precondition: deep_norm mean old-room forgetting ≥ 0.10 bits/symbol.
Bars: keyed − deep_norm forgetting ≤ −0.05 on ≥6 of 8; T_open ≤ −0.05
on ≥6 of 8. Night sleep, prequential bits and newborn exams are report-only.

Launch from /root/pdp (the orchestrator launches; dispatcher loads .env itself):

    setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &

Private CPU kernels, internet disabled, code dataset ezzzzzx/pdp-code-w12.
Dispatcher cap: five account-wide active kernels. Exact checkpoint chains,
source hashes, persisted state, one retry, and W11 roundoff tolerance retained.

Offline checks (no credentials loaded or network used):

    .venv/bin/python kaggle/w12/dispatch.py --check-only
    .venv/bin/python kaggle/w12/dispatch.py --offline-test

Short amendment smoke, timing and restaging:

    .venv/bin/python -u kaggle/w12/amend_cost.py
    .venv/bin/python -u kaggle/w12/amend_visits.py

This preserves pre-amendment-smoke.json and pre-amendment-source.py as the
original hash-bound 512-decision evidence. AST checks confirm learning and
controller code are identical. Fresh 8-decision runs check frozen equality
and adapter locality; all 19 slots are reset; logging on/off and exact resume
use 8-decision continuations from saved smoke state. Test-only migrated copies
are named amend-*.pkl; original checkpoints retain their original hashes and
are never used by scored kernels. Isolated endpoint checks verify the exact
256-symbol prefix, finite forgetting, and no physical-state change. The additional seven-decision natural-visit check starts at decision 571
and observes the real closure at 577 with logging on/off. Synthetic
visits are never inserted into scored logs. The 2.65-hour smoke is not repeated.

Part bounds use fresh measured walls, a 1.5× margin and 30 seconds startup,
with each part bounded at 60 minutes. Obsolete kernel folders are removed.
The exact part counts and measurements are in results/w12/smoke.json.

Pending report and final assembly:

    .venv/bin/python kaggle/w12/summarize.py --pending
    .venv/bin/python kaggle/w12/dispatch.py --assemble-only

results.json retains checkpoint/room and visit summaries, aggregates and
per-part wall times; no per-glance arrays. Raw outputs remain separate.
