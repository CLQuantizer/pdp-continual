# W11c staging handoff

The orchestrator launches this from `/root/pdp`:

```bash
setsid .venv/bin/python kaggle/w11c/dispatch.py > results/w11c/dispatch.log 2>&1 < /dev/null &
```

Rerun the same command to resume. Codex stages and smoke-tests offline; it does not launch Kaggle jobs. The dispatcher reads `.env` itself without printing credentials. It creates or versions private code dataset `ezzzzzx/pdp-code-w11c`, submits private CPU kernels `ezzzzzx/w11c-<cortex-with-hyphens>-s<seed>-p<k>`, fetches outputs and assembles the numeric tables. Internet, GPU and TPU are disabled in every kernel. Each kernel uses one worker and one numerical-library thread. A nonblocking lock prevents duplicate W11c dispatchers. Both W11c and the entire account are capped at five active kernels; other experiments count toward the account cap immediately before every push. Each job gets one retry. Fetched outputs are reconciled before submitting anything, including outputs whose prior state was failed.

The selection is seeds **144–155**, with **both `bank_1` and `deep_4_norm` rerun on every seed**: 24 lives. There are 120 kernel parts: two 2,048-decision parts per bank life and eight 512-decision parts per normalized life. These are the existing W11/W11b split plans. The wall plan uses the slowest observed per-decision rates from fetched W11 bank parts and fetched W11b normalized parts, with a 50% margin. The bounds are 589.487 seconds (9.825 minutes) for bank_1 and 2,490.524 seconds (41.509 minutes) for deep_4_norm, both below 3,600 seconds. Source provenance and measured local seed-144 part walls are recorded in `results/w11c/smoke.json`. The measured local seed-144 first parts took 789.227 seconds (bank_1) and 2,346.388 seconds (deep_4_norm), using production settings. These are estimates from measured walls, not guarantees for fresh seeds. Actual fetched walls are retained per part and life.

`w11c_rep.py` imports W11's bank life and W11b's normalized life. It adapts only seed selection, artifact identities, common source hashes and staging. Every underlying source file is copied byte-for-byte from the existing W11b source set and checked against its staged SHA256. No experiment constants, policy, losses, mixer, sleep rule, world, scoring or exam schedule change. This replication serves compression principles 2 (improve the compressor) and 4 (act for compression progress). No old scored lives are reused.

A later part attaches its exact predecessor through `kernel_sources` and restores the serialized world, all generators, banks, Adam moments, mixer weights, eligibility traces, wake state, stores, pending room visit/sleep, controller, accumulated bits, exams and mixer history. Source hashes and life configuration must match. Both standalone and dispatcher assembly allow only W11's prequential sum roundoff (`rel_tol=1e-14`, `abs_tol=1e-9`) and require the original bits/symbol ratio exactly. The dispatcher validates a temporary normalized view when necessary; fetched files and reported measurements remain unchanged.

Offline checks, without credentials or network:

```bash
.venv/bin/python kaggle/w11c/dispatch.py --check-only
.venv/bin/python kaggle/w11c/dispatch.py --offline-test
.venv/bin/python kaggle/w11c/check_isolated.py
```

The regression suite checks genuine bank and normalized final-output fixtures, tolerated summation roundoff, rejected corruption, both slot caps, dependency ordering, restart without duplicate submission, recovery of fetched outputs, fixed scoring counts and missing pairs. Historical fixtures are used only in temporary test directories, never as W11c scores.

Smoke regeneration (at most two local processes, prefixes only):

```bash
.venv/bin/python kaggle/w11c/smoke.py --cortex bank_1 > results/w11c/smoke-bank_1.log 2>&1
.venv/bin/python kaggle/w11c/smoke.py --cortex deep_4_norm > results/w11c/smoke-deep_4_norm.log 2>&1
.venv/bin/python kaggle/w11c/smoke.py --finish
```

Each seed-144 cortex runs its actual first production part, including the unchanged first exam at decision 512. It repeats that prefix split at decision 253 and compares all serialized values exactly, excluding only diagnostic elapsed clocks. The next wake and replay bits and resulting cortex values must also match exactly. The seed-144 bank split follows a sleep visit and preserves its pending plan; the normalized split also restores all saved values exactly. Interrupted smoke prefixes can be reused only after source hashes, seed/cortex/life configuration and stop decision match. No full 4,096-decision scored life runs locally. Local first-part rows and resume evidence are smoke artifacts and are never included in scored summaries.

Assembly runs automatically after dispatch. Manual complete assembly and an incomplete numeric report are available with:

```bash
.venv/bin/python kaggle/w11c/dispatch.py --assemble-only
.venv/bin/python kaggle/w11c/summarize.py --pending
```

The summarizer writes `results/w11c/RESULTS.md` and `results/w11c/results.json`. The top tables contain each seed's deep_4_norm minus bank_1 on T_open and prequential bits/symbol, fixed-bar counts, and night sleep shares with their mean and threshold. Missing lives and unpaired comparisons remain NA/null; pending counts report only completed pairs. Mixer histories, exam scores and part walls follow. Filters support inspection; subsets do not receive new registered bars.

Pre-registered by the orchestrator on 1 Dec 2026, before new runs, seeds 144–155 (do not change):

1. `deep_4_norm − bank_1` T_open <= −0.05 on at least **8 of 12** seeds.
2. `deep_4_norm − bank_1` prequential bits/symbol <= −0.10 on at least **8 of 12** seeds.
3. Mean `deep_4_norm` night_sleep_share >= **0.55**.

Workers report numeric quantities; review and verdict belong to the orchestrator. No network access, Kaggle launch, source changes to W11/W11b, or commit is part of this staging job.
