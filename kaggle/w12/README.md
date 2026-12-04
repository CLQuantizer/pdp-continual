W12 staging and launch

Run from /root/pdp. No network was used to implement or smoke-test this staging.
The orchestrator launches the scored lives; the dispatcher reads .env itself.

    setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &

The dispatcher creates/versions the private ezzzzzx/pdp-code-w12 dataset, keeps
account-wide active CPU kernels at or below five, persists submission state,
checks local fetched outputs before any retry, follows each part's exact pickle
dependency, and assembles the report after all 24 lives finish. It allows one
retry per failed kernel. It refuses to mix code hashes across resumes.

Offline checks (no token is loaded and no network call is made):

    .venv/bin/python kaggle/w12/dispatch.py --check-only
    .venv/bin/python kaggle/w12/dispatch.py --offline-test
    .venv/bin/python kaggle/w12/check_baseline.py
    .venv/bin/python kaggle/w12/check_adapters.py
    .venv/bin/python kaggle/w12/check_initial_gate.py
    .venv/bin/python kaggle/w12/check_resume.py

Rebuild staging after a code change by rerunning the smoke:

    .venv/bin/python kaggle/w12/smoke_finish.py

Reassemble fetched results, preserving W11 prequential roundoff tolerance:

    .venv/bin/python kaggle/w12/dispatch.py --assemble-only

Show a pending table before all kernels finish:

    .venv/bin/python kaggle/w12/summarize.py --pending

The primary comparisons and registered counts appear first in RESULTS.md.
results.json contains only checkpoint/room and visit summaries plus aggregate
metrics and per-part wall times. Raw fetched kernel JSON and exact pickle
checkpoints remain separate. No verdict is assigned by this worker.

Adapter storage: 4 layers × 19 slots × 8 × (512 + 41) = 336,224
trainable float32 values (1,344,896 bytes). Per-slot Adam has two moment arrays
of the same total size. Reset bases retain 311,296 additional float32 values.
The shared cortex and the two glance reservoirs keep their original sizes.
These storage counts are descriptive; the registered scoring bars are unchanged.

The canonical smoke runner creates or reuses four hash-bound seed-156 checkpoints
at decision 512. `smoke_finish.py` continues the logging and exact-resume checks
through decision 576 (or 640 if no completed old-room visit pair is available),
with a split at decision 571, then measures part bounds and stages kernels:

    .venv/bin/python kaggle/w12/smoke_finish.py

The experiment source is unchanged between phases. The continuation runner and
its hash, measured interval, and wall times are recorded in smoke.json. Completed 512 checkpoints are reused only when
source hashes, arguments, and checkpoint SHA-256 match their receipts.

A visit with no next return has null before-next fields. The executed short
logging comparison leaves these records censored. It also invokes the pending
before-next hook on isolated copies of the saved state, verifies finite bits and
no physical-state change, and compares this hook after both resume paths. These
synthetic hook calls are smoke probes only and are never added to real visit
logs or used for the registered forgetting statistic. smoke.json reports the
natural pair count and the isolated-copy check separately.
