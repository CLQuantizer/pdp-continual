W12 staging — 4 Dec speed fix

Seeds 156–163, both arms: 16 lives. Forgetting probes keep the first 256
symbols of the original 2048-symbol continuation, on old rooms only.
T_open checkpoints, observations, learning, replay and controller stay unchanged.
Precondition: baseline old-room forgetting ≥0.10 bits/symbol. Bars: keyed minus
baseline forgetting ≤−0.05 on ≥6/8; T_open ≤−0.05 on ≥6/8.

The keyed readout routes scoring batches once per call. Single-room probes
call only that slot. Mixed-room scoring uses a TorchScript loop with the
original room-specific matrix shapes and operation order, preserving bits.
Frozen-zero adapters bypass the readout. Per-slot Adam objects persist.

The 128-decision profiles and serial cost measurements are in
results/w12/speed-*.json; current bounds and checks are in smoke.json and
SMOKE.md. The unfixed source is retained in pre-speed-source.py. The original
512-decision evidence remains hash-bound to pre-amendment-source.py and its
receipt. Checkpoints from the new audit live under /tmp, not results/.
The historical amend_cost.py runner predates the speed fix; use the speed
runners below for this implementation.

Offline reproduction, from /root/pdp, one heavy process at a time for timing:

    .venv/bin/python -u kaggle/w12/speed_check.py baseline-profile --arm deep_norm --profile
    .venv/bin/python -u kaggle/w12/speed_check.py original-128 --original --profile
    .venv/bin/python -u kaggle/w12/speed_check.py fixed-128
    .venv/bin/python -u kaggle/w12/speed_check.py fixed-256 --end 256 --resume /tmp/w12-speed-fixed-128.pkl
    .venv/bin/python -u kaggle/w12/speed_check.py baseline-wall --arm deep_norm
    .venv/bin/python -u kaggle/w12/speed_check.py fixed-wall
    .venv/bin/python -u kaggle/w12/speed_finish.py
    .venv/bin/python kaggle/w12/dispatch.py --check-only
    .venv/bin/python kaggle/w12/dispatch.py --offline-test

The room timing fixture contains one room's R glances. Full-store and T_open
benchmarks retain their conservative mixed-room batches. Bounds include a
1.5× margin and 30 seconds startup, with each part capped at 60 minutes.
Re-staging removes obsolete kernel folders and refreshes all 33 source hashes.
No scored lives are launched by these checks.

Launch (the orchestrator launches; dispatcher loads .env itself):

    setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &

Private CPU kernels, internet disabled, code dataset ezzzzzx/pdp-code-w12.
Dispatcher cap remains five account-wide active kernels. Exact checkpoint
chains, one retry, and W11 roundoff tolerance are retained. Final assembly:

    .venv/bin/python kaggle/w12/dispatch.py --assemble-only
