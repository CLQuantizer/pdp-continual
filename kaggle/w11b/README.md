# W11b runner handoff

From `/root/pdp`, launch the staged dispatcher (the orchestrator does this):

```bash
setsid .venv/bin/python kaggle/w11b/dispatch.py > results/w11b/dispatch.log 2>&1 < /dev/null &
```

Rerun that command to resume; a nonblocking lock prevents two W11b dispatchers. The dispatcher loads `.env` itself, never prints credentials, creates or versions the private code dataset `ezzzzzx/pdp-code-w11b`, and submits private CPU kernels `ezzzzzx/w11b-deep-4-norm-s<seed>-p<k>`, with internet disabled. It occupies at most five slots and checks all account jobs, including other local dispatchers, immediately before every push against the account limit of five. Ready jobs are ordered by part then seed, so all six lives advance across the five slots. Each part gets one retry; uncertain submissions are reconciled before retrying. Each kernel uses one worker and one numerical-library thread.

Six new lives, seeds 132–137, each have eight exact checkpoint parts at decisions 512, 1024, …, 4096: 48 kernels. The plan comes from measured W11 walls, not its old estimates. The slowest measured W11 part rate across all six deep lives is scaled to 512 decisions and given a 50% margin; the bound is 2593.316 seconds (43.222 minutes), below the 60-minute target. This is a measured-speed estimate; actual Kaggle W11b part walls are recorded on fetch. The local first part measured 1769.422 seconds (29.490 minutes), recorded in `results/w11b/smoke.json`; it includes the probability/weight observer, eyelid integrity checks and checkpoint reload. Production kernels omit those smoke assertions.

The full W11 life loop is imported without edits. Checkpoints preserve the world, all generators, banks, Adam moments, raw mixer weights, eligibility traces, wake state, stores, pending room visit and sleep, controller, accumulated prequential bits, exam records and mixer history. Each later kernel attaches the completed predecessor. No resume boundary resets a glance, world birth, sleep visit or exam schedule.

The only new cortex is `deep_4_norm`. Each layer still learns its own detached loss with the same banks, See features and learning constants. Its mixer learns raw weights with W11's Adam lr .003 on the normalized mixture loss. Every use of the mixture reads `raw / raw.sum()`, including wake, replay, progress, snapshots and clean exams; gradients include the normalization denominator. After each Adam mixer step, raw weights are clamped to zero or above; an all-zero vector becomes `[1,0,0,0]`. The normalization also safely handles a supplied zero vector. Initial weights remain `[1,0,0,0]`. No temperature parameter is introduced. Reports retain raw weights and decision means, with effective endpoint weights shown separately.

W11's bank_1 and deep_4 scored final artifacts are reused, never submitted. The summarizer validates them against W11's original code hashes and scoring invariants and records each artifact's SHA256 in `results.json`. Both standalone assembly and dispatcher assembly accept only W11's float summation tolerance (`rel_tol=1e-14`, `abs_tol=1e-9`) for prequential totals and require the original ratio exactly. Fetched artifacts and reported totals are preserved.

Offline checks (no credentials or network):

```bash
.venv/bin/python kaggle/w11b/dispatch.py --check-only
.venv/bin/python kaggle/w11b/dispatch.py --offline-test
```

Smoke regeneration (single worker, prefixes only; stages after success):

```bash
.venv/bin/python kaggle/w11b/smoke.py > results/w11b/smoke.log 2>&1
```

The smoke holds both mixers at `[1,0,0,0]` for seed 132's first 256 true-life decisions, requiring identical glance bits, parameters, choices and sleep. A learned 512-decision first part checks every wake/replay update for nonnegative finite weights and normalized probabilities, checks eyelid isolation and prequential totals, and measures its wall. It then repeats the prefix split at decision 253 and requires exact saved values and next wake/replay updates. Pickle-byte hashes and elapsed clocks are excluded from cross-serialization value equality, as in W11; each eyelid's own before/after hashes must still match.

Assembly is automatic after dispatch completes. To assemble manually:

```bash
.venv/bin/python kaggle/w11b/dispatch.py --assemble-only
```

An incomplete numeric table, with missing new lives shown as NA/null:

```bash
.venv/bin/python kaggle/w11b/summarize.py --pending
```

Outputs: `results/w11b/RESULTS.md` and `results/w11b/results.json`. At the top are per-seed deep_4_norm minus bank_1 on T_open and prequential bits/symbol, deep_4_norm minus deep_4 on T_open, fixed-bar counts, and night sleep shares. Raw mixer weights across life and per-part walls follow. A pending report contains reused reference scores but no inferred W11b score.

Fixed pre-registered bars, seeds 132–137: deep_4_norm minus bank_1 T_open <= -.05 on at least 5/6; prequential bits/symbol <= -.10 on at least 5/6; mean deep_4_norm night_sleep_share >= .55. Filters support inspection; subsets do not receive new registered bars. Workers report numbers only; verdicts and launch belong to the orchestrator.
